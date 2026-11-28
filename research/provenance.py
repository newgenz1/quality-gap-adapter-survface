"""Phase 1 — model provenance and environment recording.

Records everything needed to reproduce (or audit) a research run:
model file identity, ONNX graph contract, runtime versions, host and git state.

This module is **read-only** with respect to models and production code.
It imports nothing from ``app/``.

Usage
-----
    python -m research.provenance                       # writes research/outputs/model_manifest.json
    python -m research.provenance --models-dir models/buffalo_l --out custom.json

Design rules
------------
* Every recorded field is either measured directly or marked ``UNVERIFIED``.
* Nothing about architecture / training loss / training data is asserted,
  because none of it is present in an ONNX inference graph.
* Optional dependencies (``onnx``, ``torch``) degrade gracefully.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any

UNVERIFIED = "UNVERIFIED"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = REPO_ROOT / "models" / "buffalo_l"
DEFAULT_OUT = REPO_ROOT / "research" / "outputs" / "model_manifest.json"

# Filename -> what the name *suggests*. Suggestions are NEVER promoted to facts.
FILENAME_SUGGESTIONS: dict[str, dict[str, str]] = {
    "w600k_r50.onnx": {
        "suggested_architecture": "ResNet-50 (from substring 'r50')",
        "suggested_training_data": "WebFace600K (from substring 'w600k')",
        "suggested_loss": "not derivable from filename or from an inference graph",
    },
    "det_10g.onnx": {
        "suggested_architecture": "SCRFD 10G (from substring 'det_10g')",
        "suggested_training_data": UNVERIFIED,
        "suggested_loss": UNVERIFIED,
    },
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _run(cmd: list[str]) -> str:
    try:
        out = subprocess.run(
            cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=10, check=False
        )
        return out.stdout.strip() or UNVERIFIED
    except (OSError, subprocess.SubprocessError):
        return UNVERIFIED


def git_state() -> dict[str, str]:
    commit = _run(["git", "rev-parse", "HEAD"])
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    dirty = _run(["git", "status", "--porcelain"])
    return {
        "commit": commit,
        "branch": branch,
        "working_tree_clean": "false" if dirty and dirty != UNVERIFIED else "true",
        "modified_file_count": str(len([l for l in dirty.splitlines() if l.strip()]))
        if dirty and dirty != UNVERIFIED
        else UNVERIFIED,
    }


def runtime_state() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or UNVERIFIED,
    }
    try:
        import numpy as np

        info["numpy_version"] = np.__version__
    except ImportError:
        info["numpy_version"] = UNVERIFIED

    try:
        import onnxruntime as ort

        info["onnxruntime_version"] = ort.__version__
        info["onnxruntime_available_providers"] = list(ort.get_available_providers())
        info["onnxruntime_device"] = ort.get_device()
    except ImportError:
        info["onnxruntime_version"] = UNVERIFIED
        info["onnxruntime_available_providers"] = UNVERIFIED
        info["onnxruntime_device"] = UNVERIFIED

    try:
        import onnx

        info["onnx_version"] = onnx.__version__
    except ImportError:
        info["onnx_version"] = f"{UNVERIFIED} (onnx package not installed)"

    # CUDA / GPU — best effort, never fatal
    nvsmi = _run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
    )
    info["nvidia_smi"] = nvsmi
    info["cuda_toolkit_nvcc"] = _run(["nvcc", "--version"]).splitlines()[-1] if _run(
        ["nvcc", "--version"]
    ) != UNVERIFIED else UNVERIFIED
    return info


# --------------------------------------------------------------------------- #
# ONNX inspection
# --------------------------------------------------------------------------- #
@dataclass
class OnnxContract:
    """What the model file itself proves about its interface."""

    inputs: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    opset: dict[str, int] | str = UNVERIFIED
    ir_version: int | str = UNVERIFIED
    producer_name: str = UNVERIFIED
    producer_version: str = UNVERIFIED
    metadata_props: dict[str, str] | str = UNVERIFIED
    doc_string: str = ""


def inspect_onnx(path: Path) -> OnnxContract:
    c = OnnxContract()

    # I/O signature via onnxruntime (always available if we can run the model at all)
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        c.inputs = [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()]
        c.outputs = [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()]
    except Exception as exc:  # noqa: BLE001 - provenance must never crash the run
        c.inputs = [{"error": f"{type(exc).__name__}: {exc}"}]

    # Graph-level metadata via onnx (optional dependency)
    try:
        import onnx

        model = onnx.load(str(path), load_external_data=False)
        c.opset = {imp.domain or "ai.onnx": imp.version for imp in model.opset_import}
        c.ir_version = model.ir_version
        c.producer_name = model.producer_name or UNVERIFIED
        c.producer_version = model.producer_version or UNVERIFIED
        c.metadata_props = {p.key: p.value for p in model.metadata_props}
        c.doc_string = model.doc_string or ""
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        c.metadata_props = f"{UNVERIFIED} ({type(exc).__name__}: {exc})"
    return c


def measure_normalization(path: Path, seed: int = 0) -> dict[str, Any]:
    """Empirically determine whether the model L2-normalizes its own output.

    Uses random input only. This measures the *graph's* behaviour, not accuracy.
    """
    try:
        import numpy as np
        import onnxruntime as ort

        # Graph optimisation disabled: this probe only characterises the I/O
        # contract, and ENABLE_ALL costs tens of seconds on the larger models.
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.intra_op_num_threads = 1
        so.log_severity_level = 3  # suppress benign dynamic-shape warnings
        sess = ort.InferenceSession(
            str(path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        inp = sess.get_inputs()[0]
        shape = [d if isinstance(d, int) else 2 for d in inp.shape]
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(shape).astype(np.float32)
        y = sess.run([sess.get_outputs()[0].name], {inp.name: x})[0]
        norms = np.linalg.norm(y.reshape(y.shape[0], -1), axis=1)
        y2 = sess.run([sess.get_outputs()[0].name], {inp.name: x})[0]
        return {
            "probe_input_shape": list(x.shape),
            "output_shape": list(y.shape),
            "output_l2_norms": [round(float(v), 6) for v in norms],
            "model_l2_normalizes_output": bool(np.allclose(norms, 1.0, atol=1e-3)),
            "all_finite": bool(np.isfinite(y).all()),
            "deterministic_repeat": bool(np.array_equal(y, y2)),
            "probe_seed": seed,
            "note": "random-input probe; characterises the graph contract only",
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------- #
# licence discovery
# --------------------------------------------------------------------------- #
LICENSE_GLOBS = ("LICENSE*", "LICENCE*", "NOTICE*", "COPYING*", "*.license")


# Directories never searched for licence files: huge and irrelevant.
_LICENSE_SEARCH_EXCLUDE = {"venv", ".git", "known_faces", "logs", "temp", "data", "__pycache__"}
_LICENSE_SEARCH_MAX_DEPTH = 3


def discover_licenses() -> dict[str, Any]:
    """Find licence/notice files, pruning large irrelevant trees during traversal.

    A naive ``rglob`` over the repository root walks ``venv/`` (~100k files) and
    ``known_faces/``, which takes minutes on a network filesystem.
    """
    import fnmatch
    import os

    found: list[str] = []
    root_str = str(REPO_ROOT)
    for dirpath, dirnames, filenames in os.walk(root_str):
        rel = Path(dirpath).relative_to(REPO_ROOT)
        depth = 0 if rel == Path(".") else len(rel.parts)
        # prune in place so os.walk never descends into excluded trees
        dirnames[:] = [
            d for d in dirnames
            if d not in _LICENSE_SEARCH_EXCLUDE and depth < _LICENSE_SEARCH_MAX_DEPTH
        ]
        for fn in filenames:
            if any(fnmatch.fnmatch(fn, pat) for pat in LICENSE_GLOBS):
                found.append(str((Path(dirpath) / fn).relative_to(REPO_ROOT)))
    return {
        "license_files_in_repository": sorted(found),
        "source_code_license": UNVERIFIED if not found else "see files listed above",
        "pretrained_model_weights_license": f"{UNVERIFIED} — official upstream documentation required",
        "training_dataset_restrictions": f"{UNVERIFIED} — official upstream documentation required",
        "warning": (
            "The application source licence does NOT govern the pretrained weights. "
            "Weight licence and training-data restrictions must be confirmed from official "
            "upstream documentation before any thesis publication or redistribution."
        ),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build_manifest(models_dir: Path) -> dict[str, Any]:
    models: dict[str, Any] = {}
    if models_dir.is_dir():
        for p in sorted(models_dir.iterdir()):
            if not p.is_file():
                continue
            entry: dict[str, Any] = {
                "path_relative_to_repo": str(p.relative_to(REPO_ROOT)),
                "filename": p.name,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            if p.suffix == ".onnx":
                entry["onnx_contract"] = asdict(inspect_onnx(p))
                entry["empirical_probe"] = measure_normalization(p)
            else:
                entry["onnx_contract"] = (
                    f"{UNVERIFIED} — not an ONNX file; contents not introspectable here"
                )
            entry["filename_suggestions_NOT_FACTS"] = FILENAME_SUGGESTIONS.get(
                p.name,
                {"note": "no filename-based suggestion recorded for this file"},
            )
            entry["verified_from_file"] = (
                "size, sha256, and (for .onnx) input/output names, shapes, dtypes, "
                "opset, producer, metadata_props, doc_string"
            )
            entry["NOT_verifiable_from_file"] = (
                "network architecture, training loss function, training dataset, "
                "licence terms"
            )
            models[p.name] = entry
    else:
        models["error"] = f"models dir not found: {models_dir}"

    return {
        "manifest_schema_version": 1,
        "generated_by": "research/provenance.py",
        "models_dir": str(models_dir.relative_to(REPO_ROOT))
        if models_dir.is_relative_to(REPO_ROOT)
        else str(models_dir),
        "git": git_state(),
        "runtime": runtime_state(),
        "licensing": discover_licenses(),
        "models": models,
        "disclaimer": (
            "Fields named 'suggested_*' are derived from filenames only and are NOT facts. "
            "An ONNX inference graph does not encode the training loss; any claim that this "
            "model was trained with a specific loss must come from official upstream "
            "documentation, not from this manifest."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record model provenance and environment.")
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--print", action="store_true", help="also print manifest to stdout")
    args = ap.parse_args(argv)

    manifest = build_manifest(args.models_dir.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[provenance] wrote {args.out}")
    if args.print:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
