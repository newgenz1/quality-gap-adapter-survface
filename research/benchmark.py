"""Supplementary computational-performance benchmark.

**Engineering result only.** This module measures wall-clock cost. It does not
touch the thesis methodology: pair generation, degradation semantics, detector
logic, similarity calculation and the production pipeline are all unchanged and
are *called*, never modified.

It computes no threshold, no FMR, no FNMR, no quality bins.

Modes
-----
======  ==========================================================
mode_1  CPU OpenCV preprocessing        + ONNX Runtime CPU
mode_2  OpenCV CUDA preprocessing       + ONNX Runtime CPU
mode_3  OpenCV CUDA preprocessing       + ONNX Runtime CUDA
======  ==========================================================

Unavailable modes are skipped and reported with the exact detection evidence.
Results from different backends are never mixed.

Measured stages (per probe/reference image, per round)
-----------------------------------------------------
``decode`` ``h2d`` ``degrade`` ``detect`` ``align`` ``quality`` ``embed``
``similarity`` ``d2h`` ``end_to_end``

``h2d``/``d2h`` are the host<->device transfers introduced by CUDA preprocessing.
In ``mode_1`` they are structurally zero and reported as ``0.0``.

Model/session initialisation is timed **separately** and never enters per-image
latency.

GPU degradation caveat
----------------------
``research/degrade.py`` is frozen and CPU-only. For CUDA modes this module uses
``cv2.cuda.resize`` with the *same* interpolation flags and the *same*
down-then-up sequence. That is a re-implementation for benchmarking, so
similarity scores are compared numerically against ``mode_1`` and the maximum
absolute difference is reported.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import statistics as st
import subprocess
import sys
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.degrade import CLEAN, LOW_RESOLUTION, DegradationSpec, apply_degradation  # noqa: E402
from research.align import align_face  # noqa: E402
from research.embedder import ResearchFaceEmbedder, cosine_similarity  # noqa: E402
from research.quality import measure_quality  # noqa: E402

logger = logging.getLogger("research.benchmark")
OUT_DIR = REPO_ROOT / "research" / "outputs"

STAGES = ("decode", "h2d", "degrade", "detect", "align", "quality",
          "embed", "similarity", "d2h", "end_to_end")

MODE_1 = "mode_1_cpu_opencv__ort_cpu"
MODE_2 = "mode_2_cuda_opencv__ort_cpu"
MODE_3 = "mode_3_cuda_opencv__ort_cuda"


class BenchmarkError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #
def _sh(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return (r.stdout or r.stderr).strip() or "UNVERIFIED"
    except Exception:
        return "UNVERIFIED"


def probe_cuda_device(index: int) -> dict[str, Any]:
    """Probe one CUDA device, **each attribute independently**.

    A previous version wrapped every ``DeviceInfo`` call in one ``try``, so a
    single unavailable accessor (bindings differ between OpenCV builds -- some
    expose ``majorVersion()`` as a method, others as a property) discarded the
    whole record, including ``is_compatible``. Mode detection then reported
    "OpenCV CUDA unavailable" on a machine with a working GPU.
    """
    import cv2

    rec: dict[str, Any] = {"index": index}
    try:
        di = cv2.cuda.DeviceInfo(index)
    except Exception as exc:  # noqa: BLE001
        rec["device_info_error"] = f"{type(exc).__name__}: {exc}"
        return rec

    def attr(name: str, cast=lambda v: v):
        """Read one accessor, tolerating both method and property bindings."""
        try:
            v = getattr(di, name)
            v = v() if callable(v) else v
            return cast(v)
        except Exception as exc:  # noqa: BLE001
            rec[f"{name}_error"] = f"{type(exc).__name__}: {exc}"
            return None

    rec["name"] = attr("name", str)
    rec["is_compatible"] = attr("isCompatible", bool)
    major, minor = attr("majorVersion", int), attr("minorVersion", int)
    rec["compute_capability"] = f"{major}.{minor}" if None not in (major, minor) else None
    rec["total_memory_bytes"] = attr("totalMemory", int)
    rec["multi_processor_count"] = attr("multiProcessorCount", int)
    return rec


def cuda_functional_check() -> dict[str, Any]:
    """Actually exercise the OpenCV CUDA path: upload -> resize -> download.

    This is the authoritative availability signal. Metadata accessors can be
    missing or lie; a successful round-trip cannot.
    """
    import cv2

    out: dict[str, Any] = {"attempted": True, "ok": False, "stage": "", "error": ""}
    try:
        src = np.full((32, 32, 3), 128, dtype=np.uint8)
        out["stage"] = "GpuMat.upload"
        gm = cv2.cuda_GpuMat()
        gm.upload(src)
        out["stage"] = "cuda.resize"
        rs = cv2.cuda.resize(gm, (16, 16), interpolation=cv2.INTER_AREA)
        out["stage"] = "download"
        host = rs.download()
        out["stage"] = "verify"
        if host.shape != (16, 16, 3):
            out["error"] = f"unexpected shape {host.shape}"
            return out
        out["ok"] = True
        out["stage"] = "complete"
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def probe_environment() -> dict[str, Any]:
    """Record everything needed to interpret or reproduce the timings."""
    import cv2
    import onnxruntime as ort

    build = cv2.getBuildInformation()

    def _grep(token: str) -> list[str]:
        return [ln.strip() for ln in build.splitlines() if token.lower() in ln.lower()]

    cuda_dev_count, cuda_dev_err = 0, None
    try:
        cuda_dev_count = int(cv2.cuda.getCudaEnabledDeviceCount())
    except Exception as exc:  # noqa: BLE001
        cuda_dev_err = f"{type(exc).__name__}: {exc}"

    devices = [probe_cuda_device(i) for i in range(max(0, cuda_dev_count))]
    functional = cuda_functional_check()

    return {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "opencv_version": cv2.__version__,
        "onnxruntime_version": ort.__version__,
        "onnxruntime_available_providers": list(ort.get_available_providers()),
        "onnxruntime_device": ort.get_device(),
        "cv2_cuda_enabled_device_count": cuda_dev_count,
        "cv2_cuda_probe_error": cuda_dev_err,
        "cv2_cuda_devices": devices,
        "cv2_cuda_functional_check": functional,
        "cv2_build_cuda_lines": _grep("CUDA")[:12] or ["ABSENT - OpenCV built without CUDA"],
        "cv2_build_cudnn_lines": _grep("cuDNN")[:6] or ["ABSENT"],
        "cv2_build_information_sha256": __import__("hashlib").sha256(
            build.encode()).hexdigest(),
        "nvidia_smi": _sh(["nvidia-smi",
                           "--query-gpu=name,driver_version,memory.total",
                           "--format=csv,noheader"]),
        "nvcc_version": _sh(["nvcc", "--version"]).splitlines()[-1]
        if _sh(["nvcc", "--version"]) != "UNVERIFIED" else "UNVERIFIED",
        "cudnn_version": "UNVERIFIED (not exposed by OpenCV or ONNX Runtime Python API)",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or "UNVERIFIED",
        "cpu_count": __import__("os").cpu_count(),
        "numpy_version": np.__version__,
    }


@dataclass
class ModeSpec:
    name: str
    cuda_preprocessing: bool
    ort_providers: list[str]
    available: bool
    unavailable_reason: str = ""


def detect_modes(env: dict[str, Any]) -> list[ModeSpec]:
    """Decide which modes can run.

    Availability is driven by the **functional** upload/resize/download check,
    not by ``DeviceInfo`` metadata. Metadata is advisory only: on some builds an
    accessor is missing or ``isCompatible()`` is unreliable, and trusting it
    caused a working RTX GPU to be reported as unavailable.
    """
    func = env.get("cv2_cuda_functional_check", {})
    devices = env.get("cv2_cuda_devices", [])
    n_dev = env.get("cv2_cuda_enabled_device_count", 0)

    has_cv_cuda = bool(func.get("ok"))
    has_ort_cuda = "CUDAExecutionProvider" in env["onnxruntime_available_providers"]

    if has_cv_cuda:
        cv_reason = ""
    elif n_dev == 0:
        cv_reason = (
            f"OpenCV CUDA unavailable: getCudaEnabledDeviceCount()=0 and the "
            f"functional check did not run "
            f"(build CUDA lines={env['cv2_build_cuda_lines'][0]!r})"
        )
    else:
        compat = [d.get("is_compatible") for d in devices]
        cv_reason = (
            f"OpenCV reports {n_dev} CUDA device(s) (is_compatible={compat}) but the "
            f"functional check FAILED at stage {func.get('stage')!r}: "
            f"{func.get('error')!r}. Availability is decided by the functional "
            "check, not by DeviceInfo metadata."
        )
    ort_reason = (
        "" if has_ort_cuda else
        f"CUDAExecutionProvider not in available providers "
        f"{env['onnxruntime_available_providers']}"
    )

    return [
        ModeSpec(MODE_1, False, ["CPUExecutionProvider"], True),
        ModeSpec(MODE_2, True, ["CPUExecutionProvider"], has_cv_cuda, cv_reason),
        ModeSpec(MODE_3, True, ["CUDAExecutionProvider", "CPUExecutionProvider"],
                 has_cv_cuda and has_ort_cuda,
                 "; ".join(x for x in (cv_reason, ort_reason) if x)),
    ]


# --------------------------------------------------------------------------- #
# timing
# --------------------------------------------------------------------------- #
class Timer:
    """Nanosecond stage accumulator with an explicit CUDA synchronisation hook."""

    def __init__(self, sync: Callable[[], None] | None = None) -> None:
        self.sync = sync or (lambda: None)
        self.t: dict[str, float] = {}

    def time(self, stage: str, fn: Callable[[], Any]) -> Any:
        t0 = time.perf_counter_ns()
        out = fn()
        self.sync()  # never stop a timer before the device has finished
        self.t[stage] = (time.perf_counter_ns() - t0) / 1e6  # ms
        return out


_SYNC_METHOD: str = "not-probed"


def _resolve_cuda_sync() -> Callable[[], None]:
    """Return a real null-stream synchroniser, and record which form worked.

    ``cv2.cuda.Stream.Null`` is a **static method**, not an attribute, so
    ``cv2.cuda.Stream.Null.waitForCompletion()`` raises ``AttributeError``.
    Falling back to ``cv2.cuda.Stream().waitForCompletion()`` is *worse than
    useless*: it creates a brand-new stream and waits on that, which does not
    synchronise the null stream where the work actually ran, so timers would
    stop before the GPU finished.
    """
    global _SYNC_METHOD
    import cv2

    candidates: list[tuple[str, Callable[[], None]]] = []
    try:
        s = cv2.cuda.Stream.Null()
        s.waitForCompletion()
        candidates.append(("cv2.cuda.Stream.Null()", lambda: cv2.cuda.Stream.Null().waitForCompletion()))
    except Exception:  # noqa: BLE001
        pass
    if not candidates and hasattr(cv2.cuda, "Stream_Null"):
        try:
            cv2.cuda.Stream_Null().waitForCompletion()
            candidates.append(("cv2.cuda.Stream_Null()", lambda: cv2.cuda.Stream_Null().waitForCompletion()))
        except Exception:  # noqa: BLE001
            pass
    if not candidates:
        _SYNC_METHOD = "NONE - no working null-stream synchroniser found"
        raise BenchmarkError(
            "CUDA mode requested but no working null-stream synchroniser was found. "
            "Timers could stop before the GPU finishes, producing invalid timings. "
            "Refusing to benchmark CUDA modes without synchronisation."
        )
    _SYNC_METHOD = candidates[0][0]
    return candidates[0][1]


def _cuda_sync() -> None:
    _resolve_cuda_sync()()


def cuda_upload(image: np.ndarray, sync: Callable[[], None]):
    """Host -> device. Timed as ``h2d``."""
    import cv2

    gm = cv2.cuda_GpuMat()
    gm.upload(image)
    sync()
    return gm


def cuda_degrade(gm, spec: DegradationSpec, out_hw: tuple[int, int],
                 sync: Callable[[], None]):
    """Device-side mirror of ``research.degrade.apply_degradation``.

    Same down-then-up sequence and the same interpolation flags, executed with
    ``cv2.cuda.resize``. Stays on the device; the download is timed separately
    as ``d2h`` so transfer overhead is not hidden inside the compute stage.
    """
    import cv2

    from research.degrade import _cv2_flag

    if spec.condition == CLEAN:
        sync()
        return gm
    h, w = out_hw
    small = cv2.cuda.resize(gm, (spec.size, spec.size),
                            interpolation=_cv2_flag(spec.down_interpolation))
    big = cv2.cuda.resize(small, (w, h),
                          interpolation=_cv2_flag(spec.up_interpolation))
    sync()
    return big


def cuda_download(gm, sync: Callable[[], None]) -> np.ndarray:
    """Device -> host. Timed as ``d2h``."""
    out = gm.download()
    sync()
    return out


# --------------------------------------------------------------------------- #
# workload
# --------------------------------------------------------------------------- #
@dataclass
class WorkItem:
    pair_id: str
    label: int
    condition_label: str
    spec_ref: DegradationSpec
    spec_probe: DegradationSpec
    path_ref: str
    path_probe: str


def load_workload(pairs_csv: Path, lowres_size: int,
                  down_interp: str, up_interp: str) -> list[WorkItem]:
    """Rebuild the exact 30-pair x 2-condition workload from the frozen pair list."""
    if not pairs_csv.is_file():
        raise BenchmarkError(
            f"{pairs_csv} not found. Run the LFW pilot first so the frozen pair "
            "list exists; the benchmark must use exactly that workload."
        )
    pairs = list(csv.DictReader(pairs_csv.open(encoding="utf-8")))
    clean = DegradationSpec(CLEAN)
    lowres = DegradationSpec(LOW_RESOLUTION, lowres_size, down_interp, up_interp)
    items: list[WorkItem] = []
    for spec in (clean, lowres):
        for p in pairs:
            items.append(WorkItem(p["pair_id"], int(p["label"]), spec.label,
                                  clean, spec, p["path_a"], p["path_b"]))
    return items


# --------------------------------------------------------------------------- #
# one measured pass
# --------------------------------------------------------------------------- #
def process_pair(item: WorkItem, detector, embedder, mode: ModeSpec) -> dict[str, Any]:
    """One end-to-end pair, fully instrumented. Returns stage times + score."""
    import cv2

    sync = _resolve_cuda_sync() if mode.cuda_preprocessing else (lambda: None)
    tm = Timer(sync if mode.cuda_preprocessing else None)
    t_start = time.perf_counter_ns()
    warn, fail = "", ""

    def one_side(path: str, spec: DegradationSpec, tag: str):
        nonlocal warn, fail
        img = tm.time(f"decode_{tag}", lambda: cv2.imread(path, cv2.IMREAD_COLOR))
        if img is None:
            fail = f"decode: cv2.imread returned None ({path})"
            return None

        if mode.cuda_preprocessing:
            # Three genuinely distinct, separately-timed steps. The transfer
            # cost is never folded into the compute stage.
            gm = tm.time(f"h2d_{tag}", lambda: cuda_upload(img, sync))
            gd = tm.time(f"degrade_{tag}",
                         lambda: cuda_degrade(gm, spec, img.shape[:2], sync))
            deg = tm.time(f"d2h_{tag}", lambda: cuda_download(gd, sync))
        else:
            tm.t[f"h2d_{tag}"] = 0.0
            deg = tm.time(f"degrade_{tag}", lambda: apply_degradation(img, spec))
            tm.t[f"d2h_{tag}"] = 0.0

        faces = tm.time(f"detect_{tag}", lambda: detector.get(deg))
        if not faces:
            fail = f"detect: no face detected ({path})"
            return None
        if len(faces) > 1:
            faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                           reverse=True)
            warn = f"multiple faces detected ({len(faces)}); resolved by policy 'largest_bbox_area'"
        face = faces[0]

        aligned = tm.time(f"align_{tag}",
                          lambda: align_face(deg, np.asarray(face.kps, dtype=np.float64)))
        tm.time(f"quality_{tag}",
                lambda: measure_quality(deg, np.asarray(face.bbox, float), float(face.det_score)))
        emb = tm.time(f"embed_{tag}", lambda: embedder.embed(aligned[np.newaxis, ...])[0])
        return emb

    ea = one_side(item.path_ref, item.spec_ref, "ref")
    eb = one_side(item.path_probe, item.spec_probe, "probe") if ea is not None else None

    score = ""
    if ea is not None and eb is not None:
        score = float(tm.time("similarity",
                              lambda: cosine_similarity(ea[None, :], eb[None, :])[0]))
    else:
        tm.t["similarity"] = 0.0

    end_to_end = (time.perf_counter_ns() - t_start) / 1e6
    row = {"pair_id": item.pair_id, "label": item.label,
           "condition": item.condition_label, "score": score,
           "warning": warn, "hard_failure": fail}
    for s in STAGES[:-1]:
        if s == "similarity":
            row[f"{s}_ms"] = round(tm.t.get("similarity", 0.0), 6)
        else:
            row[f"{s}_ms"] = round(tm.t.get(f"{s}_ref", 0.0) + tm.t.get(f"{s}_probe", 0.0), 6)
    row["end_to_end_ms"] = round(end_to_end, 6)
    return row


ROW_FIELDS = (["mode", "round", "pair_id", "label", "condition", "score",
               "warning", "hard_failure"] + [f"{s}_ms" for s in STAGES])
ROWS_CSV = OUT_DIR / "benchmark_rows.csv"


def _completed_units(mode_name: str) -> set[tuple[int, str, str]]:
    """(round, pair_id, condition) already measured for *mode_name*."""
    if not ROWS_CSV.is_file():
        return set()
    out = set()
    with ROWS_CSV.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("mode") == mode_name:
                out.add((int(r["round"]), r["pair_id"], r["condition"]))
    return out


def _append_row(row: dict[str, Any]) -> None:
    """Append one measured row immediately so a killed process loses nothing."""
    new = not ROWS_CSV.is_file()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with ROWS_CSV.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ROW_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in ROW_FIELDS})


def _load_rows(mode_name: str) -> list[dict[str, Any]]:
    if not ROWS_CSV.is_file():
        return []
    out = []
    with ROWS_CSV.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("mode") != mode_name:
                continue
            for k in [f"{s}_ms" for s in STAGES]:
                r[k] = float(r[k]) if r[k] != "" else 0.0
            r["label"] = int(r["label"]); r["round"] = int(r["round"])
            out.append(r)
    return out


def run_mode(mode: ModeSpec, workload: list[WorkItem], *, model: Path, model_root: Path,
             pack: str, det_size: int, warmup: int, rounds: int,
             time_budget: float = 0.0) -> dict[str, Any]:
    """Warm up, then run *rounds* measured passes over the full workload."""
    from research._compat import import_face_analysis

    FaceAnalysis = import_face_analysis()

    # --- initialisation, timed separately, never in per-image latency ---
    t0 = time.perf_counter_ns()
    det_providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if "CUDAExecutionProvider" in mode.ort_providers
                     else ["CPUExecutionProvider"])
    app = FaceAnalysis(name=pack, root=str(model_root), providers=det_providers,
                       allowed_modules=["detection"])
    app.prepare(ctx_id=0 if "CUDAExecutionProvider" in det_providers else -1,
                det_size=(det_size, det_size))
    t_det_init = (time.perf_counter_ns() - t0) / 1e6

    t0 = time.perf_counter_ns()
    embedder = ResearchFaceEmbedder(str(model), mode.ort_providers)
    t_emb_init = (time.perf_counter_ns() - t0) / 1e6

    # --- warm-up (not measured) ---
    # The first process for a mode performs the full warm-up. A *resumed*
    # process performs a shorter re-warm, because the OS page cache, the ONNX
    # Runtime kernels and the library code paths are already exercised by the
    # completed rounds on disk. Disclosed in the manifest as
    # `warmup_policy`, so the reader can see which applied.
    already = _completed_units(mode.name)
    resumed = len(already) > 0
    effective_warmup = max(5, warmup // 4) if resumed else warmup
    t0 = time.perf_counter_ns()
    done = 0
    while done < effective_warmup:
        for item in workload:
            process_pair(item, app, embedder, mode)
            done += 1
            if done >= effective_warmup:
                break
    t_warmup = (time.perf_counter_ns() - t0) / 1e6

    # --- measured rounds, appended incrementally so partial progress survives ---
    rows: list[dict[str, Any]] = []
    done = already
    deadline = time.time() + time_budget if time_budget else None
    stopped_early = False
    for rnd in range(1, rounds + 1):
        for item in workload:
            key = (rnd, item.pair_id, item.condition_label)
            if key in done:
                continue
            if deadline and time.time() > deadline:
                stopped_early = True
                break
            r = process_pair(item, app, embedder, mode)
            r.update(mode=mode.name, round=rnd)
            _append_row(r)
            rows.append(r)
        if stopped_early:
            logger.info("[BENCH] %s time budget reached during round %d - resumable",
                        mode.name, rnd)
            break
        logger.info("[BENCH] %s round %d/%d complete", mode.name, rnd, rounds)

    return {
        "stopped_early": stopped_early,
        "mode": mode.name,
        "rows": _load_rows(mode.name),
        "rows_this_run": len(rows),
        "initialisation_ms": {
            "detector_init": round(t_det_init, 3),
            "embedder_init": round(t_emb_init, 3),
            "total_init": round(t_det_init + t_emb_init, 3),
            "warmup_total": round(t_warmup, 3),
            "warmup_iterations_requested": warmup,
            "warmup_iterations_performed_this_process": effective_warmup,
            "warmup_policy": ("full warm-up (first process for this mode)" if not resumed
                              else "reduced re-warm (resumed process; earlier rounds already "
                                   "warmed the OS cache and ORT kernels)"),
            "resumed_process": resumed,
            "note": "initialisation and warm-up are excluded from per-pair latency",
        },
        "active_ort_providers": list(embedder.info.active_providers),
        "cuda_sync_method": _SYNC_METHOD if mode.cuda_preprocessing else "n/a (CPU mode)",
    }


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def _stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    return {
        "n": len(vals),
        "mean_ms": round(st.mean(vals), 4),
        "median_ms": round(st.median(vals), 4),
        "p95_ms": round(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], 4),
        "stdev_ms": round(st.pstdev(vals) if len(vals) > 1 else 0.0, 4),
        "min_ms": round(min(vals), 4),
        "max_ms": round(max(vals), 4),
    }


def summarize_mode(res: dict[str, Any]) -> dict[str, Any]:
    rows = res["rows"]
    ok = [r for r in rows if not r["hard_failure"]]
    per_stage = {s: _stats([r[f"{s}_ms"] for r in ok]) for s in STAGES}
    e2e = [r["end_to_end_ms"] for r in ok]
    transfer = [r["h2d_ms"] + r["d2h_ms"] for r in ok]
    return {
        "mode": res["mode"],
        "active_ort_providers": res["active_ort_providers"],
        "initialisation_ms": res["initialisation_ms"],
        "cuda_sync_method": res.get("cuda_sync_method", "n/a"),
        "rows_measured": len(rows),
        "rows_ok": len(ok),
        "hard_failures": sum(1 for r in rows if r["hard_failure"]),
        "warnings": sum(1 for r in rows if r["warning"]),
        "per_stage_ms": per_stage,
        "throughput_pairs_per_s": round(1000.0 / st.mean(e2e), 4) if e2e else None,
        "transfer_overhead_ms": _stats(transfer),
        "transfer_overhead_pct_of_end_to_end": (
            round(100.0 * sum(transfer) / sum(e2e), 4) if e2e and sum(e2e) else 0.0
        ),
    }


def compare_scores(by_mode: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Numerical agreement of similarity scores across backends."""
    if MODE_1 not in by_mode:
        return {"status": "baseline mode_1 not run"}
    def key_scores(rows):
        out = {}
        for r in rows:
            if r["score"] != "" and r["hard_failure"] == "":
                out[(r["pair_id"], r["condition"])] = float(r["score"])
        return out
    base = key_scores(by_mode[MODE_1])
    out: dict[str, Any] = {"baseline": MODE_1, "comparisons": {}}
    for m, rows in by_mode.items():
        if m == MODE_1:
            continue
        other = key_scores(rows)
        common = sorted(set(base) & set(other))
        diffs = [abs(base[k] - other[k]) for k in common]
        out["comparisons"][m] = {
            "compared_pairs": len(common),
            "max_abs_diff": round(max(diffs), 10) if diffs else None,
            "mean_abs_diff": round(st.mean(diffs), 10) if diffs else None,
            "bitwise_identical": bool(diffs and max(diffs) == 0.0),
        }
    return out


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Supplementary performance benchmark.")
    ap.add_argument("--pairs-csv", type=Path, default=OUT_DIR / "pilot_pairs.csv")
    ap.add_argument("--model", type=Path, default=REPO_ROOT / "models/buffalo_l/w600k_r50.onnx")
    ap.add_argument("--model-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--pack-name", default="buffalo_l")
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--lowres-size", type=int, default=32)
    ap.add_argument("--down-interp", default="area")
    ap.add_argument("--up-interp", default="linear")
    ap.add_argument("--warmup", type=int, default=20, help="minimum 20")
    ap.add_argument("--rounds", type=int, default=5, help="minimum 5")
    ap.add_argument("--only-mode", default=None)
    ap.add_argument("--time-budget", type=float, default=0.0,
                    help="seconds; stop and allow resume. 0 = run to completion")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s")
    if args.warmup < 20 or args.rounds < 5:
        raise BenchmarkError("warmup must be >= 20 and rounds must be >= 5")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    env = probe_environment()
    (OUT_DIR / "benchmark_environment.json").write_text(
        json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("[BENCH] environment recorded -> benchmark_environment.json")

    modes = detect_modes(env)
    for m in modes:
        logger.info("[BENCH] %s available=%s %s", m.name, m.available,
                    f"({m.unavailable_reason})" if not m.available else "")

    workload = load_workload(args.pairs_csv, args.lowres_size,
                             args.down_interp, args.up_interp)
    logger.info("[BENCH] workload: %d pair-condition items", len(workload))

    all_rows: list[dict[str, Any]] = []
    incomplete = False
    by_mode: dict[str, list[dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for m in modes:
        if args.only_mode and m.name != args.only_mode:
            continue
        if not m.available:
            skipped.append({"mode": m.name, "status": "NOT EXECUTED - UNAVAILABLE",
                            "reason": m.unavailable_reason})
            continue
        logger.info("[BENCH] running %s", m.name)
        res = run_mode(m, workload, model=args.model, model_root=args.model_root,
                       pack=args.pack_name, det_size=args.det_size,
                       warmup=args.warmup, rounds=args.rounds,
                       time_budget=args.time_budget)
        incomplete = incomplete or res["stopped_early"]
        by_mode[m.name] = res["rows"]
        all_rows.extend(res["rows"])
        summaries.append(summarize_mode(res))

    # benchmark_rows.csv is written incrementally by _append_row during the run.

    executed = [s["mode"] for s in summaries]
    e2e_means = {s["mode"]: s["per_stage_ms"]["end_to_end"].get("mean_ms") for s in summaries}
    acceleration: dict[str, Any] = {"claim": "NO ACCELERATION CLAIMED"}
    if MODE_1 in e2e_means and len(e2e_means) > 1:
        base = e2e_means[MODE_1]
        acceleration = {
            m: {"end_to_end_mean_ms": v,
                "speedup_vs_mode_1": round(base / v, 4) if v else None,
                "faster_end_to_end": bool(v is not None and v < base)}
            for m, v in e2e_means.items() if m != MODE_1
        }

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "SUPPLEMENTARY ENGINEERING RESULT - not a thesis methodology result",
        "scope_note": ("Measures wall-clock cost only. No threshold, FMR, FNMR, "
                       "quality bins or accuracy conclusion is computed here."),
        "workload": {
            "source_pair_list": str(args.pairs_csv.relative_to(REPO_ROOT)),
            "base_pairs": len(workload) // 2,
            "conditions": sorted({w.condition_label for w in workload}),
            "items_per_round": len(workload),
            "warmup_iterations": args.warmup,
            "measured_rounds": args.rounds,
            "det_size": args.det_size,
        },
        "run_complete": not incomplete,
        "modes_executed": executed,
        "modes_skipped": skipped,
        "per_mode": summaries,
        "score_agreement_across_backends": compare_scores(by_mode),
        "acceleration": acceleration,
        "outputs": ["research/outputs/benchmark_rows.csv",
                    "research/outputs/benchmark_summary.json",
                    "research/outputs/benchmark_environment.json"],
    }
    (OUT_DIR / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({"modes_executed": executed, "modes_skipped": skipped,
                      "rows": len(all_rows), "run_complete": not incomplete}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
