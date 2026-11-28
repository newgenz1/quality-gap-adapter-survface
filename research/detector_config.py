"""Phase 2 — explicit, testable detector resolution.

Problem this solves
-------------------
The effective configuration requests detector ``scrfd_34g`` (set in ``.env``),
but ``models/buffalo_l/`` contains only ``det_10g.onnx``. Production previously
swallowed this with a bare ``except:`` and reconstructed ``FaceAnalysis``
*without* ``det_name``, silently loading a different detector.

Design
------
Pure functions, no imports from ``app/``, no side effects, fully unit-testable.
``app/utils/face_detector.py`` calls :func:`resolve_detector` and logs the result.

Policy
------
* Never substitute a detector silently.
* ``strict=False`` (production default): log the substitution loudly, keep running.
* ``strict=True``  (research / CI):     raise :class:`DetectorConfigError`.

CORRECTION — empirically verified 2026-07-27 against insightface 0.7.3
----------------------------------------------------------------------
An earlier audit claimed that the bare ``except:`` in
``app/utils/face_detector.py`` caused a *different detector* to be loaded.
**That claim was wrong in its mechanism.** Verified facts:

1. ``FaceAnalysis.__init__`` in insightface 0.7.3 has the signature
   ``(self, name='buffalo_l', root='~/.insightface', allowed_modules=None, **kwargs)``.
   **There is no ``det_name`` parameter.** The value passed by production is
   swallowed by ``**kwargs`` and forwarded to ``model_zoo.get_model(name, **kwargs)``,
   where it has no effect on model selection.
2. Detector selection is by *file discovery*: ``FaceAnalysis`` globs ``*.onnx``
   in the pack directory and keys models by ``model.taskname``. The file whose
   taskname is ``'detection'`` becomes ``self.det_model``.
3. Constructing ``FaceAnalysis`` **with and without** ``det_name='scrfd_34g'``
   was measured to produce an identical result::

       taskname   = detection
       model file = det_10g.onnx
       class      = RetinaFace

   Therefore the configured value ``scrfd_34g`` has always been **inert**, and
   the resolved detector has always been ``det_10g.onnx``.

The real defect in the bare ``except:`` fallback is different and still valid:
the fallback branch omits ``providers=self.providers``, so an exception during
construction would silently drop the CUDA execution provider and fall back to
CPU without any log line.

Consequence for research
------------------------
Validating the *configuration string* is not sufficient, because that string is
inert. :func:`verify_resolved_detector` checks the **actually loaded artifact**
after construction, which is the only check that can fail meaningfully.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DetectorConfigError",
    "DetectorResolution",
    "list_detector_files",
    "resolve_detector",
    "format_resolution_log",
    "verify_resolved_detector",
]


class DetectorConfigError(RuntimeError):
    """Raised when a requested detector cannot be resolved and strict mode is on."""


# Files in an InsightFace model pack that are NOT face detectors.
_NON_DETECTOR_STEMS = frozenset({"w600k_r50", "genderage", "2d106det", "1k3d68"})

# Substrings that mark a file as a detector in InsightFace-style packs.
_DETECTOR_HINTS = ("det_", "scrfd", "retinaface")


@dataclass(frozen=True)
class DetectorResolution:
    """Outcome of resolving a requested detector against files on disk."""

    requested: str
    """Detector name asked for by configuration (may be empty)."""

    resolved: str | None
    """Detector file stem that will actually be used, or ``None`` if unresolved."""

    resolved_path: Path | None
    """Absolute path of the detector file that will be used."""

    available: tuple[str, ...]
    """All detector file stems found in the model directory."""

    exact_match: bool
    """True when ``resolved`` is exactly what was requested."""

    reason: str
    """Human-readable explanation, suitable for logging and for error messages."""

    @property
    def is_substitution(self) -> bool:
        """True when a detector will be used that is *not* the one requested."""
        return self.resolved is not None and not self.exact_match


def list_detector_files(models_dir: Path) -> list[Path]:
    """Return detector-looking model files in *models_dir*, sorted by name.

    A file counts as a detector if its stem contains a known detector hint and
    is not a known non-detector component of the pack.
    """
    if not models_dir.is_dir():
        return []
    out: list[Path] = []
    for p in sorted(models_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() != ".onnx":
            continue
        stem = p.stem.lower()
        if stem in _NON_DETECTOR_STEMS:
            continue
        if any(hint in stem for hint in _DETECTOR_HINTS):
            out.append(p)
    return out


def resolve_detector(
    requested: str | None,
    models_dir: Path | str,
    *,
    strict: bool = False,
) -> DetectorResolution:
    """Resolve *requested* detector name against files present in *models_dir*.

    Parameters
    ----------
    requested:
        Detector name from configuration, e.g. ``"scrfd_34g"``. May be ``None``
        or empty, meaning "let the backend pick its default".
    models_dir:
        Directory holding the model pack, e.g. ``models/buffalo_l``.
    strict:
        When ``True``, raise :class:`DetectorConfigError` if the requested
        detector is not present. When ``False``, return a resolution that
        records the substitution so the caller can log it.

    Raises
    ------
    DetectorConfigError
        Only when ``strict=True`` and the request cannot be satisfied exactly,
        or when no detector file exists at all (raised regardless of *strict*,
        because there is nothing to fall back to).
    """
    models_dir = Path(models_dir)
    files = list_detector_files(models_dir)
    available = tuple(p.stem for p in files)
    req = (requested or "").strip()

    if not files:
        raise DetectorConfigError(
            f"No detector model file found in {models_dir}. "
            f"Expected an ONNX file whose name contains one of {_DETECTOR_HINTS}. "
            f"Download the model pack or correct the model directory."
        )

    # 1. exact stem match
    for p in files:
        if req and p.stem.lower() == req.lower():
            return DetectorResolution(
                requested=req,
                resolved=p.stem,
                resolved_path=p,
                available=available,
                exact_match=True,
                reason="exact match between requested detector and file on disk",
            )

    # 2. no request -> single available file is unambiguous
    if not req:
        if len(files) == 1:
            return DetectorResolution(
                requested="",
                resolved=files[0].stem,
                resolved_path=files[0],
                available=available,
                exact_match=True,
                reason="no detector requested; exactly one detector file present",
            )
        raise DetectorConfigError(
            f"No detector requested and {len(files)} detector files are present "
            f"({', '.join(available)}). Set the detector explicitly to remove ambiguity."
        )

    # 3. requested but absent
    detail = (
        f"Requested detector {req!r} was not found in {models_dir}. "
        f"Detector files present: {', '.join(available) or '(none)'}."
    )
    if strict:
        raise DetectorConfigError(
            detail
            + " Fix by (a) setting INSIGHTFACE_DETECTOR_BACKEND to one of the names above, "
            "or (b) installing the requested detector file into the model directory. "
            "Strict detector checking is enabled (STRICT_DETECTOR_CHECK=True)."
        )

    if len(files) == 1:
        return DetectorResolution(
            requested=req,
            resolved=files[0].stem,
            resolved_path=files[0],
            available=available,
            exact_match=False,
            reason=detail + " Falling back to the only detector file present.",
        )

    return DetectorResolution(
        requested=req,
        resolved=None,
        resolved_path=None,
        available=available,
        exact_match=False,
        reason=detail
        + " Multiple detector files present; refusing to guess. "
        "Set the detector explicitly.",
    )


def verify_resolved_detector(
    face_analysis_app: object,
    expected_filename: str,
    *,
    strict: bool = True,
) -> dict[str, object]:
    """Verify which detector a constructed ``FaceAnalysis`` **actually** loaded.

    This is the check that matters. Because ``det_name`` is inert in insightface
    0.7.3 (see module docstring), validating the configuration string proves
    nothing; only inspecting the constructed object does.

    Parameters
    ----------
    face_analysis_app:
        A prepared ``insightface.app.FaceAnalysis`` instance.
    expected_filename:
        Basename the detection model must have, e.g. ``"det_10g.onnx"``.
    strict:
        When ``True`` (research default), a mismatch raises
        :class:`DetectorConfigError`. When ``False``, the mismatch is reported in
        the returned dict for the caller to log.

    Returns
    -------
    dict
        Facts about the loaded detector, suitable for a run manifest.

    Raises
    ------
    DetectorConfigError
        If no detection model is present, or if it does not match
        *expected_filename* while ``strict`` is ``True``.
    """
    from pathlib import Path as _P

    det_model = getattr(face_analysis_app, "det_model", None)
    if det_model is None:
        raise DetectorConfigError(
            "FaceAnalysis has no det_model; detection module was not loaded."
        )

    model_file = getattr(det_model, "model_file", None)
    actual = _P(str(model_file)).name if model_file else "(unknown)"
    matches = actual == expected_filename

    facts: dict[str, object] = {
        "expected_detector_file": expected_filename,
        "actual_detector_file": actual,
        "matches": matches,
        "detector_class": type(det_model).__name__,
        "detector_taskname": getattr(det_model, "taskname", "(unknown)"),
        "detector_input_shape": list(getattr(det_model, "input_shape", []) or []),
        "note": (
            "insightface selects the detector by file discovery and taskname, "
            "not by any configuration string; this reflects the loaded artifact."
        ),
    }

    if not matches and strict:
        raise DetectorConfigError(
            f"Detector substitution detected. Expected {expected_filename!r} but "
            f"FaceAnalysis loaded {actual!r} (class {facts['detector_class']}). "
            "Research runs must not proceed with an unexpected detector. "
            "Fix the model pack directory, or update the expected detector filename "
            "in the research configuration if the change is intentional."
        )
    return facts


def format_resolution_log(
    res: DetectorResolution,
    *,
    providers: list[str] | tuple[str, ...] | None = None,
) -> str:
    """Render a single-line, greppable audit record of the resolution."""
    return (
        "[DETECTOR_RESOLUTION] "
        f"requested={res.requested or '(unset)'} "
        f"resolved={res.resolved or '(unresolved)'} "
        f"exact_match={res.exact_match} "
        f"substitution={res.is_substitution} "
        f"path={res.resolved_path or '(none)'} "
        f"available={list(res.available)} "
        f"providers={list(providers) if providers else '(unspecified)'} "
        f"reason={res.reason}"
    )
