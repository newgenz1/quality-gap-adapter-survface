"""Minimal reproducible 1:1 verification pilot with one controlled degradation.

Scope guard
-----------
This is a **plumbing pilot**, not a thesis experiment. It deliberately does NOT:

* select or report a threshold,
* compute FMR / FNMR / TAR at any operating point,
* implement quality-conditioned thresholds,
* draw any thesis-level conclusion.

Conditions
----------
Exactly two: ``clean`` and ``low_resolution``. The **reference image is always
clean**; degradation is applied to the **probe only**, **before face detection**,
so detection, landmarking, alignment and embedding all see the degraded image.

Data policy
-----------
``--images-root`` must contain public, synthetic, or explicitly authorised
images laid out as ``<root>/<identity>/<image files>``. The script refuses paths
containing ``known_faces``, ``logged_faces`` or ``learning_dataset``. It never
touches PostgreSQL, FAISS or RTSP.

Outputs (fixed paths, per the task specification)
-------------------------------------------------
``research/outputs/pilot_pairs.csv``         frozen base pair list
``research/outputs/pilot_scores.csv``        one row per (pair x condition), failures included
``research/outputs/pilot_summary.json``      counts and failure reasons
``research/outputs/pilot_run_manifest.json`` full reproducibility record
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import random
import subprocess
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.align import align_face  # noqa: E402
from research.degrade import (  # noqa: E402
    CLEAN,
    DegradationSpec,
    apply_degradation,
    parse_conditions,
)
from research.detector_config import (  # noqa: E402
    DetectorConfigError,
    verify_resolved_detector,
)
from research.embedder import ResearchFaceEmbedder, cosine_similarity  # noqa: E402
from research.quality import (  # noqa: E402
    QUALITY_COLUMNS,
    QualityIndicators,
    measure_quality,
)

logger = logging.getLogger("research.pilot")

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FORBIDDEN_PATH_MARKERS = ("known_faces", "logged_faces", "learning_dataset")
OUT_DIR = REPO_ROOT / "research" / "outputs"


class PilotError(RuntimeError):
    """Unrecoverable pilot configuration error."""


# --------------------------------------------------------------------------- #
# data model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Pair:
    pair_id: str
    label: int  # 1 = genuine (mated), 0 = impostor (non-mated)
    identity_a: str
    identity_b: str
    path_a: str  # reference - ALWAYS clean
    path_b: str  # probe     - receives the degradation condition


HARD_FAILURE = "hard_failure"
WARNING = "warning"
FACE_SELECTION_POLICY = "largest_bbox_area"


@dataclass
class Event:
    """A traceable processing event: either a hard failure or a resolved warning.

    A *hard failure* means no embedding could be produced. A *warning* means
    processing continued successfully but something notable happened -- most
    commonly a multiple-face detection resolved by the selection policy.
    """

    event_id: str
    event_type: str          # hard_failure | warning
    pair_id: str
    condition: str
    side: str                # reference | probe
    image_path: str
    stage: str               # read | degrade | detect | landmarks | align | embed | quality
    reason: str
    face_count: int
    selected_bbox: str
    face_selection_policy: str


@dataclass
class ImageResult:
    """Outcome of processing one (image, condition) combination.

    Cached per unique ``(path, condition)``; the *events* it implies are emitted
    once per referencing (pair, side) so every warning stays traceable.
    """

    embedding: Any = None                 # np.ndarray (512,) or None
    quality: Any = None                   # QualityIndicators or None
    face_count: int = 0
    selected_bbox: str = ""
    hard_failure_stage: str = ""
    hard_failure_reason: str = ""
    warning_stage: str = ""
    warning_reason: str = ""

    @property
    def ok(self) -> bool:
        return self.embedding is not None


# --------------------------------------------------------------------------- #
# dataset + pairs
# --------------------------------------------------------------------------- #
def assert_data_policy(root: Path) -> None:
    resolved = str(root.resolve()).replace("\\", "/").lower()
    for marker in FORBIDDEN_PATH_MARKERS:
        if marker in resolved:
            raise PilotError(
                f"Refusing to run on {root}: path contains '{marker}'. "
                "Use public, synthetic, or explicitly authorised images only."
            )


def scan_identities(root: Path, min_images: int = 1) -> dict[str, list[Path]]:
    if not root.is_dir():
        raise PilotError(f"images-root not found or not a directory: {root}")
    out: dict[str, list[Path]] = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if len(imgs) >= min_images:
            out[d.name] = imgs
    if not out:
        raise PilotError(
            f"No identity folders with images under {root}. "
            "Expected layout: <root>/<identity>/<image files>."
        )
    return out


@dataclass(frozen=True)
class IdentityRecord:
    """Per-identity inventory, written to pilot_dataset_inventory.csv."""

    identity: str
    image_count: int
    max_possible_genuine_pairs: int      # C(n, 2), uncapped
    capped_genuine_pairs: int            # min(C(n,2), max_pairs_per_identity)
    eligible_for_genuine: bool           # image_count >= 2


@dataclass(frozen=True)
class PairCapacity:
    """What the dataset can actually supply, computed before any inference."""

    identities_total: int
    images_total: int
    identities_eligible_for_genuine: int
    genuine_available_uncapped: int
    genuine_available: int               # after max_pairs_per_identity
    impostor_available_uncapped: int
    impostor_available: int              # after max_pairs_per_identity
    max_pairs_per_identity: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def inventory_identities(
    identities: dict[str, list[Path]], max_pairs_per_identity: int
) -> list[IdentityRecord]:
    """Build the per-identity inventory. Pure function, no I/O."""
    out: list[IdentityRecord] = []
    for ident in sorted(identities):
        n = len(identities[ident])
        possible = n * (n - 1) // 2
        out.append(
            IdentityRecord(
                identity=ident,
                image_count=n,
                max_possible_genuine_pairs=possible,
                capped_genuine_pairs=min(possible, max_pairs_per_identity),
                eligible_for_genuine=n >= 2,
            )
        )
    return out


def compute_pair_capacity(
    identities: dict[str, list[Path]], max_pairs_per_identity: int
) -> PairCapacity:
    """Compute how many genuine/impostor pairs the dataset can supply.

    Impostor capacity has two independent bounds:

    * combinatorial: ``(T^2 - sum(n_i^2)) / 2`` where ``T`` is the image count
    * the per-identity cap: each impostor pair consumes one slot from each of two
      identities, so with ``k`` identities and cap ``C`` at most ``floor(k*C/2)``
      pairs can be formed.
    """
    counts = [len(v) for v in identities.values()]
    k, total_images = len(counts), sum(counts)

    genuine_uncapped = sum(n * (n - 1) // 2 for n in counts)
    genuine_capped = sum(min(n * (n - 1) // 2, max_pairs_per_identity) for n in counts)

    impostor_uncapped = (total_images**2 - sum(n * n for n in counts)) // 2
    impostor_capped = min(impostor_uncapped, (k * max_pairs_per_identity) // 2)

    return PairCapacity(
        identities_total=k,
        images_total=total_images,
        identities_eligible_for_genuine=sum(1 for n in counts if n >= 2),
        genuine_available_uncapped=genuine_uncapped,
        genuine_available=genuine_capped,
        impostor_available_uncapped=impostor_uncapped,
        impostor_available=impostor_capped,
        max_pairs_per_identity=max_pairs_per_identity,
    )


def _pair_key(a: Path | str, b: Path | str) -> tuple[str, str]:
    """Order-independent key: (a,b) and (b,a) collapse to the same value."""
    return tuple(sorted((str(a), str(b))))  # type: ignore[return-value]


_MAX_COMBOS_PER_IDENTITY_PAIR = 256


def build_pairs(
    identities: dict[str, list[Path]],
    *,
    n_genuine: int,
    n_impostor: int,
    seed: int,
    max_pairs_per_identity: int = 4,
) -> list[Pair]:
    """Build exactly the requested pairs when capacity allows.

    Guarantees
    ----------
    * genuine pairs contain two *different* images of the *same* identity
    * impostor pairs contain images from *different* identities
    * no duplicate and no reversed-duplicate pairs (``_pair_key``)
    * fully determined by *seed*
    * exactly ``n_genuine`` / ``n_impostor`` pairs when capacity permits;
      otherwise as many as the data allow — the caller is responsible for
      validating the shortfall (see :func:`validate_pair_counts`)

    The impostor stage uses deterministic round-robin over shuffled
    identity-pair queues rather than rejection sampling, so it reaches the true
    capacity instead of stopping early on random collisions.
    """
    rng = random.Random(seed)
    pairs: list[Pair] = []
    seen: set[tuple[str, str]] = set()

    # ---------------- genuine ----------------
    genuine_pool: list[tuple[str, Path, Path]] = []
    for ident in sorted(identities):
        imgs = identities[ident]
        if len(imgs) < 2:
            continue
        combos = list(combinations(imgs, 2))
        rng.shuffle(combos)
        for a, b in combos[:max_pairs_per_identity]:
            genuine_pool.append((ident, a, b))
    rng.shuffle(genuine_pool)
    for ident, a, b in genuine_pool:
        if len(pairs) >= n_genuine:
            break
        k = _pair_key(a, b)
        if k in seen:
            continue
        seen.add(k)
        pairs.append(Pair(f"G{len(pairs):04d}", 1, ident, ident, str(a), str(b)))

    n_gen = len(pairs)

    # ---------------- impostor ----------------
    names = sorted(identities)
    if len(names) < 2:
        raise PilotError(
            f"At least 2 identities are required to build impostor pairs; found {len(names)}."
        )

    queues: dict[tuple[str, str], list[tuple[Path, Path]]] = {}
    for ia, ib in combinations(names, 2):
        combos = [(a, b) for a in identities[ia] for b in identities[ib]]
        rng.shuffle(combos)
        queues[(ia, ib)] = combos[:_MAX_COMBOS_PER_IDENTITY_PAIR]

    ident_pairs = list(queues)
    rng.shuffle(ident_pairs)
    used: dict[str, int] = {n: 0 for n in names}

    while len(pairs) - n_gen < n_impostor:
        progressed = False
        for ia, ib in ident_pairs:
            if len(pairs) - n_gen >= n_impostor:
                break
            if used[ia] >= max_pairs_per_identity or used[ib] >= max_pairs_per_identity:
                continue
            q = queues[(ia, ib)]
            while q:
                a, b = q.pop()
                k = _pair_key(a, b)
                if k in seen:
                    continue
                seen.add(k)
                used[ia] += 1
                used[ib] += 1
                pairs.append(Pair(f"I{len(pairs) - n_gen:04d}", 0, ia, ib, str(a), str(b)))
                progressed = True
                break
        if not progressed:
            break  # capacity exhausted

    return pairs


def validate_pair_counts(
    pairs: list[Pair],
    capacity: PairCapacity,
    *,
    requested_genuine: int,
    requested_impostor: int,
    allow_shortfall: bool,
) -> dict[str, Any]:
    """Fail loudly when the generated experiment differs from the request.

    Raises
    ------
    PilotError
        When fewer pairs were generated than requested and *allow_shortfall*
        is ``False``.
    """
    gen_g = sum(1 for p in pairs if p.label == 1)
    gen_i = sum(1 for p in pairs if p.label == 0)
    short_g = max(0, requested_genuine - gen_g)
    short_i = max(0, requested_impostor - gen_i)
    passed = short_g == 0 and short_i == 0

    report: dict[str, Any] = {
        "genuine_requested": requested_genuine,
        "impostor_requested": requested_impostor,
        "genuine_available": capacity.genuine_available,
        "impostor_available": capacity.impostor_available,
        "genuine_generated": gen_g,
        "impostor_generated": gen_i,
        "genuine_shortfall": short_g,
        "impostor_shortfall": short_i,
        "identities_total": capacity.identities_total,
        "images_total": capacity.images_total,
        "identities_eligible_for_genuine": capacity.identities_eligible_for_genuine,
        "pair_count_validation_passed": passed,
        "allow_pair_shortfall": allow_shortfall,
    }
    if passed:
        return report

    lines = [
        "PAIR COUNT VALIDATION FAILED — the generated experiment does not match the request.",
        "",
        f"  genuine   requested={requested_genuine:5d}  "
        f"available={capacity.genuine_available:5d}  generated={gen_g:5d}  shortfall={short_g:5d}",
        f"  impostor  requested={requested_impostor:5d}  "
        f"available={capacity.impostor_available:5d}  generated={gen_i:5d}  shortfall={short_i:5d}",
        "",
        f"  identities total                : {capacity.identities_total}",
        f"  images total                    : {capacity.images_total}",
        f"  identities with >= 2 images     : {capacity.identities_eligible_for_genuine}",
        f"  max-pairs-per-identity          : {capacity.max_pairs_per_identity}",
        f"  genuine available (uncapped)    : {capacity.genuine_available_uncapped}",
        f"  impostor available (uncapped)   : {capacity.impostor_available_uncapped}",
        "",
        "RECOMMENDED CORRECTIVE ACTION:",
    ]
    if short_g:
        if capacity.identities_eligible_for_genuine == 0:
            lines.append(
                "  * No identity has 2 or more images, so ZERO genuine pairs are possible. "
                "Supply a dataset with at least 2 images per identity."
            )
        else:
            lines.append(
                f"  * Lower --n-genuine to {capacity.genuine_available} or fewer, "
                f"raise --max-pairs-per-identity (currently "
                f"{capacity.max_pairs_per_identity}), or add more images per identity."
            )
    if short_i:
        lines.append(
            f"  * Lower --n-impostor to {capacity.impostor_available} or fewer, "
            f"raise --max-pairs-per-identity, or add more identities "
            f"(currently {capacity.identities_total})."
        )
    lines += [
        "  * To proceed anyway with a smaller experiment, pass --allow-pair-shortfall.",
        "    This is NOT recommended: the run will no longer match the requested design.",
    ]
    message = "\n".join(lines)

    if allow_shortfall:
        logger.warning("=" * 78)
        logger.warning(message)
        logger.warning("--allow-pair-shortfall was given: CONTINUING WITH A REDUCED EXPERIMENT.")
        logger.warning("=" * 78)
        return report

    raise PilotError(message)


# --------------------------------------------------------------------------- #
# detection
# --------------------------------------------------------------------------- #
class Detector:
    """InsightFace detection, imported lazily.

    Does not import ``app.utils.face_detector``: that module transitively
    requires cupy, tensorrt, pycuda and tensorflow.
    """

    def __init__(
        self,
        model_root: Path,
        pack_name: str,
        det_size: int,
        providers: list[str],
        expected_detector_file: str,
        strict: bool,
    ):
        try:
            from research._compat import import_face_analysis

            FaceAnalysis = import_face_analysis()
        except ImportError as exc:
            raise PilotError(
                "insightface is required for detection. Install it, or run "
                "--self-test to validate the embedder only."
            ) from exc

        # NOTE: det_name is deliberately NOT passed. It is inert in insightface
        # 0.7.3 (no such parameter); detector choice is by file discovery.
        self.app = FaceAnalysis(
            name=pack_name,
            root=str(model_root),
            providers=providers,
            allowed_modules=["detection"],
        )
        ctx = 0 if any("CUDA" in p for p in providers) else -1
        self.app.prepare(ctx_id=ctx, det_size=(det_size, det_size))

        # The check that actually matters: which artifact got loaded.
        self.detector_facts = verify_resolved_detector(
            self.app, expected_detector_file, strict=strict
        )
        logger.info(
            "[PILOT] detector verified file=%s class=%s matches=%s strict=%s",
            self.detector_facts["actual_detector_file"],
            self.detector_facts["detector_class"],
            self.detector_facts["matches"],
            strict,
        )

    def detect(self, img: np.ndarray) -> list[Any]:
        return self.app.get(img)


# --------------------------------------------------------------------------- #
# per-image processing
# --------------------------------------------------------------------------- #
def process_image(
    path: Path,
    spec: DegradationSpec,
    detector: Detector,
    embedder: ResearchFaceEmbedder,
) -> ImageResult:
    """Degrade -> detect -> align -> embed -> measure quality.

    Quality is measured on the image **after** degradation, i.e. exactly the
    array handed to the detector. Never returns ``None``; failures and warnings
    are recorded on the returned :class:`ImageResult`.
    """
    import cv2

    res = ImageResult()

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        res.hard_failure_stage, res.hard_failure_reason = "read", "cv2.imread returned None"
        return res

    # DEGRADATION HAPPENS HERE - before detection, as required.
    try:
        img = apply_degradation(img, spec)
    except Exception as exc:
        res.hard_failure_stage = "degrade"
        res.hard_failure_reason = f"{type(exc).__name__}: {exc}"
        return res

    try:
        faces = detector.detect(img)
    except Exception as exc:
        res.hard_failure_stage = "detect"
        res.hard_failure_reason = f"{type(exc).__name__}: {exc}"
        return res

    res.face_count = len(faces)
    if not faces:
        res.hard_failure_stage, res.hard_failure_reason = "detect", "no face detected"
        return res

    if len(faces) > 1:
        faces = sorted(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            reverse=True,
        )
        # Resolved, not fatal: processing continues with the selected face.
        res.warning_stage = "detect"
        res.warning_reason = (
            f"multiple faces detected ({len(faces)}); "
            f"resolved by policy '{FACE_SELECTION_POLICY}'"
        )

    face = faces[0]
    bbox = np.asarray(face.bbox, dtype=float)
    res.selected_bbox = "[" + ",".join(f"{v:.1f}" for v in bbox[:4]) + "]"

    kps = getattr(face, "kps", None)
    if kps is None or np.asarray(kps).shape != (5, 2):
        res.hard_failure_stage = "landmarks"
        res.hard_failure_reason = "missing or malformed 5-point landmarks"
        return res

    try:
        aligned = align_face(img, np.asarray(kps, dtype=np.float64))
    except Exception as exc:
        res.hard_failure_stage = "align"
        res.hard_failure_reason = f"{type(exc).__name__}: {exc}"
        return res

    try:
        res.embedding = embedder.embed(aligned[np.newaxis, ...])[0]
    except Exception as exc:
        res.hard_failure_stage = "embed"
        res.hard_failure_reason = f"{type(exc).__name__}: {exc}"
        return res

    # Observable operational quality indicators, measured on the degraded image.
    quality, why = measure_quality(img, bbox, float(face.det_score))
    if quality is None:
        # Embedding succeeded, so this is a warning, not a hard failure.
        if not res.warning_reason:
            res.warning_stage, res.warning_reason = "quality", why
    res.quality = quality
    return res


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #
def self_test(model_path: Path, providers: list[str]) -> dict[str, Any]:
    emb = ResearchFaceEmbedder(str(model_path), providers)
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(4, 112, 112, 3), dtype=np.uint8)
    v, v2 = emb.embed(x), emb.embed(x)
    single = emb.embed(x[0])
    empty = emb.embed(np.zeros((0, 112, 112, 3), dtype=np.uint8))

    # degradation must be deterministic and must actually change the image
    img = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    spec = DegradationSpec("low_resolution", 32, "area", "linear")
    d1, d2 = apply_degradation(img, spec), apply_degradation(img, spec)
    clean_copy = apply_degradation(img, DegradationSpec(CLEAN))

    checks = {
        "shape_is_N_512": v.shape == (4, 512),
        "dtype_float32": v.dtype == np.float32,
        "l2_normalised": bool(np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)),
        "all_finite": bool(np.isfinite(v).all()),
        "deterministic": bool(np.array_equal(v, v2)),
        "single_image_keeps_rank2": single.shape == (1, 512),
        "empty_batch_shape": empty.shape == (0, 512),
        "self_similarity_is_one": bool(np.allclose(cosine_similarity(v[:1], v[:1]), 1.0, atol=1e-5)),
        "degradation_deterministic": bool(np.array_equal(d1, d2)),
        "degradation_preserves_shape": d1.shape == img.shape,
        "degradation_changes_image": bool(not np.array_equal(d1, img)),
        "clean_is_identity": bool(np.array_equal(clean_copy, img)),
        "clean_returns_copy": clean_copy is not img,
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "raw_norms_random_input": [round(float(n), 4) for n in emb.raw_norms(x)],
        "embedder_info": emb.info.as_dict(),
    }


# --------------------------------------------------------------------------- #
# io helpers
# --------------------------------------------------------------------------- #
def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _git(cmd: list[str], timeout: float = 10.0) -> str:
    """Run a git command, never fatally.

    NOTE: callers must avoid enumerating untracked files. After extracting a
    dataset into the working tree, ``git status --porcelain`` walks tens of
    thousands of untracked paths on a slow filesystem and can outlive any
    reasonable timeout. Use ``--untracked-files=no``.
    """
    try:
        r = subprocess.run(
            ["git", *cmd], cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout
        )
        return r.stdout.strip() or "UNVERIFIED"
    except Exception:
        return "UNVERIFIED"


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="1:1 verification pilot, clean + low_resolution.")
    ap.add_argument("--images-root", type=Path)
    ap.add_argument("--model", type=Path, default=REPO_ROOT / "models/buffalo_l/w600k_r50.onnx")
    ap.add_argument("--model-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--pack-name", default="buffalo_l")
    ap.add_argument("--expected-detector", default="det_10g.onnx",
                    help="detector filename that MUST be loaded; run fails otherwise")
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--providers", nargs="*", default=["CPUExecutionProvider"])
    ap.add_argument("--n-genuine", type=int, default=12)
    ap.add_argument("--n-impostor", type=int, default=12)
    ap.add_argument("--max-pairs-per-identity", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260727)
    # degradation
    ap.add_argument("--lowres-size", type=int, default=32,
                    help="intermediate square size in px for the low_resolution condition")
    ap.add_argument("--down-interp", default="area",
                    choices=["nearest", "linear", "area", "cubic", "lanczos4"])
    ap.add_argument("--up-interp", default="linear",
                    choices=["nearest", "linear", "area", "cubic", "lanczos4"])
    ap.add_argument("--no-strict-detector", action="store_true",
                    help="NOT recommended: allow detector substitution in a research run")
    ap.add_argument("--allow-pair-shortfall", action="store_true",
                    help="NOT recommended: continue when fewer pairs were generated than "
                         "requested. Without this flag, a shortfall is fatal.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", default="", help="optional label recorded in the manifest")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s | %(message)s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.self_test:
        result = self_test(args.model, args.providers)
        (OUT_DIR / "self_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result["checks"], indent=2))
        print(f"[pilot] self-test {'PASSED' if result['all_passed'] else 'FAILED'}")
        return 0 if result["all_passed"] else 1

    if args.images_root is None:
        ap.error("--images-root is required unless --self-test is given")

    strict_detector = not args.no_strict_detector
    started = datetime.now(timezone.utc)

    assert_data_policy(args.images_root)
    identities = scan_identities(args.images_root)

    # ---- STAGE 1: dataset inventory (before any pair generation) ----
    inventory = inventory_identities(identities, args.max_pairs_per_identity)
    _write_csv(
        OUT_DIR / "pilot_dataset_inventory.csv",
        [asdict(r) for r in inventory],
        list(IdentityRecord.__annotations__),
    )
    logger.info(
        "[PILOT] inventory: identities=%d images=%d eligible_for_genuine=%d -> %s",
        len(inventory),
        sum(r.image_count for r in inventory),
        sum(1 for r in inventory if r.eligible_for_genuine),
        OUT_DIR / "pilot_dataset_inventory.csv",
    )

    # ---- STAGE 2: pair capacity (before any inference) ----
    capacity = compute_pair_capacity(identities, args.max_pairs_per_identity)
    logger.info(
        "[PILOT] capacity: genuine avail=%d (uncapped %d) | impostor avail=%d (uncapped %d) "
        "| requested G=%d I=%d",
        capacity.genuine_available, capacity.genuine_available_uncapped,
        capacity.impostor_available, capacity.impostor_available_uncapped,
        args.n_genuine, args.n_impostor,
    )

    # ---- STAGE 3: generate pairs ----
    pairs = build_pairs(
        identities,
        n_genuine=args.n_genuine,
        n_impostor=args.n_impostor,
        seed=args.seed,
        max_pairs_per_identity=args.max_pairs_per_identity,
    )

    # ---- STAGE 4: validate BEFORE detection or embedding ----
    pair_report = validate_pair_counts(
        pairs, capacity,
        requested_genuine=args.n_genuine,
        requested_impostor=args.n_impostor,
        allow_shortfall=args.allow_pair_shortfall,
    )

    # ---- STAGE 5: freeze the pair list, then run inference ----
    _write_csv(OUT_DIR / "pilot_pairs.csv", [asdict(p) for p in pairs], list(Pair.__annotations__))

    conditions = parse_conditions(args.lowres_size, args.down_interp, args.up_interp)
    n_gen = sum(p.label for p in pairs)
    logger.info(
        "[PILOT] identities=%d images=%d base_pairs=%d (G=%d I=%d) conditions=%s",
        len(identities), sum(len(v) for v in identities.values()),
        len(pairs), n_gen, len(pairs) - n_gen, [c.label for c in conditions],
    )

    detector = Detector(
        args.model_root, args.pack_name, args.det_size, args.providers,
        args.expected_detector, strict_detector,
    )
    embedder = ResearchFaceEmbedder(str(args.model), args.providers)

    events: list[Event] = []
    cache: dict[tuple[str, str], ImageResult] = {}

    def get_result(p: str, spec: DegradationSpec) -> ImageResult:
        k = (p, spec.label)
        if k not in cache:
            cache[k] = process_image(Path(p), spec, detector, embedder)
        return cache[k]

    def emit_events(res: ImageResult, pair_id: str, cond: str, side: str, path: str) -> None:
        """Emit one event row per (pair, side) occurrence, preserving traceability."""
        if res.hard_failure_reason:
            events.append(Event(f"E{len(events):05d}", HARD_FAILURE, pair_id, cond, side, path,
                                res.hard_failure_stage, res.hard_failure_reason,
                                res.face_count, res.selected_bbox, FACE_SELECTION_POLICY))
        if res.warning_reason:
            events.append(Event(f"E{len(events):05d}", WARNING, pair_id, cond, side, path,
                                res.warning_stage, res.warning_reason,
                                res.face_count, res.selected_bbox, FACE_SELECTION_POLICY))

    clean_spec = DegradationSpec(CLEAN)
    rows: list[dict[str, Any]] = []
    for spec in conditions:
        for pr in pairs:
            ra = get_result(pr.path_a, clean_spec)   # reference ALWAYS clean
            rb = get_result(pr.path_b, spec)         # probe carries the condition
            emit_events(ra, pr.pair_id, spec.label, "reference", pr.path_a)
            emit_events(rb, pr.pair_id, spec.label, "probe", pr.path_b)

            row: dict[str, Any] = {
                **asdict(pr), **spec.as_row(), "reference_condition": CLEAN,
                "reference_face_count": ra.face_count,
                "probe_face_count": rb.face_count,
                "reference_warning": ra.warning_reason,
                "probe_warning": rb.warning_reason,
                "face_selection_policy": FACE_SELECTION_POLICY,
                "reference_selected_bbox": ra.selected_bbox,
                "probe_selected_bbox": rb.selected_bbox,
            }
            row.update(rb.quality.as_row("probe") if rb.quality
                       else QualityIndicators.empty_row("probe"))
            row.update(ra.quality.as_row("reference") if ra.quality
                       else QualityIndicators.empty_row("reference"))

            if ra.ok and rb.ok:
                row.update(
                    score=float(cosine_similarity(ra.embedding[None, :], rb.embedding[None, :])[0]),
                    processed=1, hard_failure_side="", hard_failure_reason="",
                )
            else:
                side = "reference" if not ra.ok else "probe"
                bad = ra if not ra.ok else rb
                row.update(score="", processed=0, hard_failure_side=side,
                           hard_failure_reason=f"{bad.hard_failure_stage}: {bad.hard_failure_reason}")
            rows.append(row)

    score_fields = (
        list(Pair.__annotations__)
        + ["degradation_condition", "degradation_label", "degradation_size_px",
           "degradation_down_interp", "degradation_up_interp", "reference_condition",
           "reference_face_count", "probe_face_count", "reference_warning", "probe_warning",
           "face_selection_policy", "reference_selected_bbox", "probe_selected_bbox"]
        + [f"probe_{c}" for c in QUALITY_COLUMNS]
        + [f"reference_{c}" for c in QUALITY_COLUMNS]
        + ["score", "processed", "hard_failure_side", "hard_failure_reason"]
    )
    _write_csv(OUT_DIR / "pilot_scores.csv", rows, score_fields)
    _write_csv(OUT_DIR / "pilot_events.csv", [asdict(e) for e in events],
               list(Event.__annotations__))

    def _agg(cond_label: str) -> dict[str, Any]:
        sel = [r for r in rows if r["degradation_label"] == cond_label]
        ok = [r for r in sel if r["processed"] == 1]
        g = [r["score"] for r in ok if r["label"] == 1]
        i = [r["score"] for r in ok if r["label"] == 0]
        f = lambda xs, fn: round(float(fn(xs)), 6) if xs else None  # noqa: E731
        return {
            "rows": len(sel), "processed": len(ok), "failed": len(sel) - len(ok),
            "genuine_n": len(g), "genuine_mean": f(g, np.mean),
            "genuine_min": f(g, np.min), "genuine_max": f(g, np.max),
            "impostor_n": len(i), "impostor_mean": f(i, np.mean),
            "impostor_min": f(i, np.min), "impostor_max": f(i, np.max),
        }

    processed = [r for r in rows if r["processed"] == 1]
    # Optional dataset provenance written by research/lfw_prepare.py subset.
    dataset_provenance: dict[str, Any] = {"status": "NOT PROVIDED"}
    prov_path = OUT_DIR / "lfw_dataset_provenance.json"
    if prov_path.is_file():
        try:
            dataset_provenance = json.loads(prov_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            dataset_provenance = {"status": f"UNREADABLE ({type(exc).__name__})"}

    summary = {
        "generated_utc": started.isoformat(),
        "dataset_provenance": dataset_provenance,
        "model_identity": {
            "model_sha256": embedder.info.model_sha256,
            "model_path": embedder.info.model_path,
            "detector_filename": detector.detector_facts["actual_detector_file"],
            "detector_class": detector.detector_facts["detector_class"],
            "selected_onnx_providers": list(embedder.info.active_providers),
            "pair_generation_seed": args.seed,
        },
        "pair_counts": pair_report,
        "dataset_inventory": [asdict(r) for r in inventory],
        "pair_capacity": capacity.as_dict(),
        "counts": {
            "identities": len(identities),
            "images_total": sum(len(v) for v in identities.values()),
            "base_pairs": len(pairs),
            "base_pairs_genuine": n_gen,
            "base_pairs_impostor": len(pairs) - n_gen,
            "conditions": [c.label for c in conditions],
            "scored_rows_total": len(rows),
            "scored_rows_processed": len(processed),
            "scored_rows_with_hard_failure": len(rows) - len(processed),
        },
        "events": {
            "_terminology": (
                "hard_failure = no embedding could be produced, the row is unscored. "
                "warning = processing succeeded but something notable occurred. "
                "A resolved multiple-face detection is a WARNING, never a hard failure."
            ),
            "hard_failures": sum(1 for e in events if e.event_type == HARD_FAILURE),
            "warnings": sum(1 for e in events if e.event_type == WARNING),
            "multiple_face_resolution_events": sum(
                1 for e in events
                if e.event_type == WARNING and "multiple faces" in e.reason
            ),
            "events_total": len(events),
            "face_selection_policy": FACE_SELECTION_POLICY,
            "hard_failure_reasons": {
                r: sum(1 for e in events if e.event_type == HARD_FAILURE and e.reason == r)
                for r in sorted({e.reason for e in events if e.event_type == HARD_FAILURE})
            },
            "warning_reasons": {
                r: sum(1 for e in events if e.event_type == WARNING and e.reason == r)
                for r in sorted({e.reason for e in events if e.event_type == WARNING})
            },
            "events_by_stage": {
                s: sum(1 for e in events if e.stage == s)
                for s in sorted({e.stage for e in events})
            },
            "events_by_condition": {
                c: sum(1 for e in events if e.condition == c)
                for c in sorted({e.condition for e in events})
            },
            "events_by_side": {
                s: sum(1 for e in events if e.side == s)
                for s in sorted({e.side for e in events})
            },
        },
        "observable_quality_indicators": {
            "_label": (
                "Observable operational image-quality indicators. NOT a FIQA score. "
                "Raw values kept separate, never combined, never binned, never used "
                "to select a threshold. Measured on the probe image AFTER degradation, "
                "i.e. exactly the array presented to the detector. The degradation "
                "type and severity are never used as an input."
            ),
            "columns": [f"probe_{c}" for c in QUALITY_COLUMNS],
            "optional_reference_columns": [f"reference_{c}" for c in QUALITY_COLUMNS],
            "missing_values_per_column": {
                f"probe_{c}": sum(1 for r in rows if r.get(f"probe_{c}", "") == "")
                for c in QUALITY_COLUMNS
            },
        },
        "per_condition_DESCRIPTIVE_ONLY": {c.label: _agg(c.label) for c in conditions},
        "SCOPE_NOTE": (
            "Plumbing pilot. No threshold, FMR, FNMR or TAR is computed or reported. "
            "Sample size is far too small for any operating-point claim. Score "
            "statistics are descriptive only and confirm the pipeline runs."
        ),
    }
    (OUT_DIR / "pilot_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "run": {
            "started_utc": started.isoformat(),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "tag": args.tag,
            "argv": sys.argv,
        },
        "config": {
            "images_root": str(args.images_root),
            "seed": args.seed,
            "n_genuine_requested": args.n_genuine,
            "n_impostor_requested": args.n_impostor,
            "max_pairs_per_identity": args.max_pairs_per_identity,
            "det_size": args.det_size,
            "providers": args.providers,
            "pack_name": args.pack_name,
            "expected_detector": args.expected_detector,
            "strict_detector_check": strict_detector,
            "allow_pair_shortfall": args.allow_pair_shortfall,
        },
        "dataset_provenance": dataset_provenance,
        "pair_counts": pair_report,
        "pair_capacity": capacity.as_dict(),
        "dataset_inventory": [asdict(r) for r in inventory],
        "degradation_conditions": [c.as_dict() for c in conditions],
        "detector": detector.detector_facts,
        "embedder": embedder.info.as_dict(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "git": {
            "commit": _git(["rev-parse", "HEAD"]),
            "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
            # --untracked-files=no: see _git() docstring. Counting untracked
            # files after a dataset extraction is prohibitively slow.
            "modified_tracked_files": len(
                [
                    l
                    for l in _git(["status", "--porcelain", "--untracked-files=no"]).splitlines()
                    if l.strip()
                ]
            ),
        },
        "outputs": [
            "research/outputs/pilot_dataset_inventory.csv",
            "research/outputs/pilot_pairs.csv",
            "research/outputs/pilot_scores.csv",
            "research/outputs/pilot_summary.json",
            "research/outputs/pilot_run_manifest.json",
            "research/outputs/pilot_events.csv",
        ],
    }
    try:
        import onnxruntime as ort

        manifest["environment"]["onnxruntime"] = ort.__version__
        import insightface

        manifest["environment"]["insightface"] = insightface.__version__
    except Exception:
        pass
    (OUT_DIR / "pilot_run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("[PILOT] done rows=%d processed=%d hard_failures=%d warnings=%d",
                len(rows), len(processed),
                sum(1 for e in events if e.event_type == HARD_FAILURE),
                sum(1 for e in events if e.event_type == WARNING))
    print(json.dumps(summary["counts"], indent=2))
    print(json.dumps(summary["events"], indent=2, ensure_ascii=False))
    print(json.dumps(summary["per_condition_DESCRIPTIVE_ONLY"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
