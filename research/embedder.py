"""Phase 3 — one deterministic embedding backend for research.

Why this exists
---------------
Production has two embedding paths with three incompatible contracts:

===================  ==========================  ==============================
                     ``app/lib/arc_face_trt.py``  ``app/lib/arc_face_onnx.py``
===================  ==========================  ==============================
return type          ``np.ndarray``               ``cupy.ndarray``
normalised inside    no                           yes
shape when ``N==1``  ``(1, 512)``                 ``(512,)``  (squeezed)
===================  ==========================  ==============================

Mixing them makes measurements non-comparable. This wrapper provides a single
contract for research, backed by ONNX Runtime, with **no CuPy or TensorRT
dependency**, so the pilot runs on any machine.

Preprocessing is byte-for-byte the same as production
``app/utils/face_detector.py::_preprocess_arcface``::

    x = x.astype(float32); x = x / 127.5 - 1.0; x = transpose(x, (0, 3, 1, 2))

Contract
--------
``embed()`` always returns ``float32``, shape ``(N, 512)``, L2-normalised
exactly once, all values finite. ``N == 0`` returns ``(0, 512)``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["ResearchFaceEmbedder", "EmbedderInfo", "EmbedderError"]

_EXPECTED_HW = (112, 112)
_EXPECTED_DIM = 512


class EmbedderError(RuntimeError):
    """Raised for unrecoverable embedder configuration or contract violations."""


@dataclass(frozen=True)
class EmbedderInfo:
    """Everything needed to reproduce or audit this embedder instance."""

    model_path: str
    model_sha256: str
    input_name: str
    output_name: str
    declared_input_shape: tuple[Any, ...]
    declared_output_shape: tuple[Any, ...]
    requested_providers: tuple[str, ...]
    active_providers: tuple[str, ...]
    onnxruntime_version: str
    embedding_dim: int
    preprocessing: str = "x/127.5 - 1.0, NHWC->NCHW (matches production _preprocess_arcface)"
    normalization: str = "L2, applied exactly once, in this wrapper"

    def as_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["declared_input_shape"] = list(self.declared_input_shape)
        d["declared_output_shape"] = list(self.declared_output_shape)
        d["requested_providers"] = list(self.requested_providers)
        d["active_providers"] = list(self.active_providers)
        return d


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class ResearchFaceEmbedder:
    """Deterministic ONNX Runtime face embedder with a single, stable contract.

    Parameters
    ----------
    model_path:
        Path to the recognition ONNX file, e.g. ``models/buffalo_l/w600k_r50.onnx``.
    providers:
        ONNX Runtime execution providers, most-preferred first. Defaults to
        ``["CPUExecutionProvider"]`` — CPU is the default **deliberately**,
        because it is deterministic and available everywhere. Pass
        ``["CUDAExecutionProvider", "CPUExecutionProvider"]`` for GPU.

    Raises
    ------
    EmbedderError
        If the file is missing, the graph does not expose a single input and
        output, or the output dimension is not 512.
    """

    def __init__(self, model_path: str, providers: list[str] | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise EmbedderError(
                "onnxruntime is required by ResearchFaceEmbedder. Install onnxruntime "
                "(CPU) or onnxruntime-gpu (CUDA)."
            ) from exc

        path = Path(model_path)
        if not path.is_file():
            raise EmbedderError(f"Recognition model not found: {path}")

        requested = tuple(providers) if providers else ("CPUExecutionProvider",)
        available = tuple(ort.get_available_providers())
        usable = [p for p in requested if p in available]
        if not usable:
            raise EmbedderError(
                f"None of the requested providers {list(requested)} are available. "
                f"Available: {list(available)}."
            )
        if len(usable) != len(requested):
            logger.warning(
                "[EMBEDDER] dropping unavailable providers: %s",
                [p for p in requested if p not in available],
            )

        # Deterministic session options.
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1

        self._sess = ort.InferenceSession(str(path), sess_options=so, providers=usable)

        ins, outs = self._sess.get_inputs(), self._sess.get_outputs()
        if len(ins) != 1 or len(outs) != 1:
            raise EmbedderError(
                f"Expected exactly one input and one output; got {len(ins)} input(s) "
                f"and {len(outs)} output(s). This file is probably not a recognition model."
            )
        self._in, self._out = ins[0], outs[0]

        declared_dim = self._out.shape[-1] if self._out.shape else None
        if isinstance(declared_dim, int) and declared_dim != _EXPECTED_DIM:
            raise EmbedderError(
                f"Model output dimension is {declared_dim}, expected {_EXPECTED_DIM}."
            )

        self.info = EmbedderInfo(
            model_path=str(path),
            model_sha256=_sha256(path),
            input_name=self._in.name,
            output_name=self._out.name,
            declared_input_shape=tuple(self._in.shape),
            declared_output_shape=tuple(self._out.shape),
            requested_providers=requested,
            active_providers=tuple(self._sess.get_providers()),
            onnxruntime_version=ort.__version__,
            embedding_dim=_EXPECTED_DIM,
        )
        logger.info(
            "[EMBEDDER] model=%s sha256=%s providers=%s",
            path.name,
            self.info.model_sha256[:16],
            list(self.info.active_providers),
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _preprocess(aligned_faces: np.ndarray) -> np.ndarray:
        """NHWC uint8/float -> NCHW float32 in [-1, 1]. Mirrors production."""
        x = np.asarray(aligned_faces)
        if x.ndim == 3:
            x = x[np.newaxis, ...]
        if x.ndim != 4:
            raise EmbedderError(f"Expected (N,112,112,3) or (112,112,3); got shape {x.shape}.")
        if x.shape[1:3] != _EXPECTED_HW or x.shape[3] != 3:
            raise EmbedderError(
                f"Expected (N,112,112,3); got {x.shape}. Align faces to 112x112 BGR first."
            )
        if not np.isfinite(np.asarray(x, dtype=np.float64)).all():
            raise EmbedderError("Input contains non-finite values (NaN or Inf).")
        x = x.astype(np.float32)
        x = x / 127.5 - 1.0
        return np.ascontiguousarray(np.transpose(x, (0, 3, 1, 2)))

    def embed(self, aligned_faces: np.ndarray) -> np.ndarray:
        """Embed a batch of aligned faces.

        Parameters
        ----------
        aligned_faces:
            ``uint8`` or float array of shape ``(N, 112, 112, 3)`` in BGR channel
            order (as produced by OpenCV and by production alignment). A single
            ``(112, 112, 3)`` image is accepted and treated as ``N == 1``.

        Returns
        -------
        np.ndarray
            Shape ``(N, 512)``, dtype ``float32``, each row L2-normalised to unit
            length exactly once, all values finite. ``N == 0`` yields ``(0, 512)``.

        Raises
        ------
        EmbedderError
            On shape violation, non-finite input, or non-finite model output.
        """
        arr = np.asarray(aligned_faces)
        if arr.size == 0:
            return np.zeros((0, _EXPECTED_DIM), dtype=np.float32)

        batch = self._preprocess(arr)
        raw = self._sess.run([self._out.name], {self._in.name: batch})[0]
        raw = np.asarray(raw, dtype=np.float32)

        if raw.ndim == 1:  # defensive: some exports squeeze N==1
            raw = raw[np.newaxis, :]
        if raw.shape != (batch.shape[0], _EXPECTED_DIM):
            raise EmbedderError(
                f"Unexpected model output shape {raw.shape}; "
                f"expected {(batch.shape[0], _EXPECTED_DIM)}."
            )
        if not np.isfinite(raw).all():
            raise EmbedderError("Model produced non-finite embedding values.")

        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise EmbedderError("Model produced a zero-norm embedding; cannot normalise.")
        out = (raw / norms).astype(np.float32)

        # Contract assertions — cheap, and they catch silent regressions.
        assert out.shape == (batch.shape[0], _EXPECTED_DIM)
        assert out.dtype == np.float32
        assert np.isfinite(out).all()
        return out

    def raw_norms(self, aligned_faces: np.ndarray) -> np.ndarray:
        """Return pre-normalisation L2 norms — useful for characterising quality.

        The production 'ghost face' filter at
        ``app/utils/face_detector.py:333`` rejects faces whose raw norm is below
        10.0. That threshold has no documented derivation; this method exists so
        it can be characterised empirically instead of assumed.
        """
        arr = np.asarray(aligned_faces)
        if arr.size == 0:
            return np.zeros((0,), dtype=np.float32)
        batch = self._preprocess(arr)
        raw = np.asarray(
            self._sess.run([self._out.name], {self._in.name: batch})[0], dtype=np.float32
        )
        if raw.ndim == 1:
            raw = raw[np.newaxis, :]
        return np.linalg.norm(raw, axis=1).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity for **already L2-normalised** embeddings.

    Higher means more similar. Range ``[-1, 1]``.
    Direction convention: ``accept if similarity >= threshold``.
    """
    a = np.atleast_2d(np.asarray(a, dtype=np.float32))
    b = np.atleast_2d(np.asarray(b, dtype=np.float32))
    if a.shape != b.shape:
        raise EmbedderError(f"Shape mismatch: {a.shape} vs {b.shape}")
    return np.sum(a * b, axis=1).astype(np.float32)
