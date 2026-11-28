"""Phase 3 - image-level feature extraction and pair-level score generation.

Two separate stages, deliberately:

``features``  each unique (image, condition) is detected, transformed, embedded and
              measured **once**; results are cached and written to
              ``<split>_image_features.csv`` plus an embedding store
``scores``    the frozen pair list is joined against those features to produce
              ``<split>_scores.csv``

Reference images are always **clean**; the degradation condition is applied to
the **probe only, before detection**.

Cache key
---------
``sha256(image_sha256 | condition | detector_sha256 | model_sha256 |
         preprocessing_config | alignment_config)``

**Role is deliberately NOT part of the compute key.** Detection, alignment,
embedding and quality measurement do not depend on whether an image is used as a
reference or a probe -- the computation is bit-identical -- so keying on role
would duplicate work for no benefit. Role is still *recorded* per feature row
(``used_as_reference`` / ``used_as_probe``). Pass ``--cache-key-includes-role``
to disable the sharing if you want strict per-role isolation.

Failure policy
--------------
Nothing is silently dropped. A row is written for every requested unit, with
``processing_success``, ``hard_failure_reason`` and ``warning_reason`` populated.
Genuine pairs whose reference or probe failed are kept in the score file with
``processing_success=0`` so the end-to-end FNMR can count them as rejections.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import time
import zipfile
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.align import ARC_FACE_DST, align_face  # noqa: E402
from research.degrade import CLEAN, DegradationSpec, apply_degradation, parse_conditions  # noqa: E402
from research.detector_config import verify_resolved_detector  # noqa: E402
from research.embedder import ResearchFaceEmbedder, cosine_similarity  # noqa: E402
from research.quality import QUALITY_COLUMNS, measure_quality  # noqa: E402

logger = logging.getLogger("research.features")

CODE_VERSION = "features.py/1.1.0"
FACE_SELECTION_POLICY = "largest_bbox_area"
PREPROCESSING_CONFIG = "x/127.5-1.0; NHWC->NCHW; 112x112 BGR"
ALIGNMENT_CONFIG = "umeyama 5-point -> ARC_FACE_DST@112; INTER_LINEAR; border=0"

FEATURE_FIELDS = [
    "feature_id", "split", "image_path", "identity", "role", "condition",
    "processing_success", "hard_failure_reason", "warning_reason",
    "face_count", "selected_bbox",
    *QUALITY_COLUMNS,
    "embedding_index", "embedding_store",
    "image_sha256", "model_sha256", "detector_sha256",
]

SCORE_FIELDS = [
    "pair_id", "split", "condition", "label",
    "reference_identity", "probe_identity",
    "reference_feature_id", "probe_feature_id",
    "similarity_score", "processing_success", "failure_reason",
    "reference_condition",
    *[f"probe_{c}" for c in QUALITY_COLUMNS],
]


class FeatureError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
def _rel(p: Path) -> str:
    """Repo-relative path when possible; absolute otherwise (out-dir may be external)."""
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_ZIP_CACHE: dict[str, zipfile.ZipFile] = {}


def read_image_bytes(path: str) -> bytes:
    """Read an image from ``<zip>::<member>`` or from a plain filesystem path."""
    if "::" in path:
        zpath, member = path.split("::", 1)
        zf = _ZIP_CACHE.get(zpath)
        if zf is None:
            zf = _ZIP_CACHE[zpath] = zipfile.ZipFile(REPO_ROOT / zpath)
        return zf.read(member)
    return (REPO_ROOT / path).read_bytes()


def decode_image(path: str) -> np.ndarray | None:
    import cv2

    try:
        buf = np.frombuffer(read_image_bytes(path), np.uint8)
    except Exception:  # noqa: BLE001
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def cache_key(image_sha: str, condition: str, det_sha: str, model_sha: str,
              role: str | None = None, no_detect: bool = False,
              crop_no_align: bool = False) -> str:
    parts = [image_sha, condition, det_sha, model_sha,
             PREPROCESSING_CONFIG, ALIGNMENT_CONFIG]
    if no_detect:
        parts.append("pipeline=no_detect_resize_whole_image_to_112")
    elif crop_no_align:
        parts.append("pipeline=detect_largest_bbox_crop_resize_112_without_landmark_alignment")
    if role is not None:
        parts.append(role)
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


# --------------------------------------------------------------------------- #
@dataclass
class FeatureRow:
    feature_id: str
    split: str
    image_path: str
    identity: str
    role: str
    condition: str
    processing_success: int = 0
    hard_failure_reason: str = ""
    warning_reason: str = ""
    face_count: int = 0
    selected_bbox: str = ""
    face_width: Any = ""
    face_height: Any = ""
    face_area: Any = ""
    blur_score: Any = ""
    brightness: Any = ""
    contrast: Any = ""
    det_score: Any = ""
    embedding_index: Any = ""
    embedding_store: str = ""
    image_sha256: str = ""
    model_sha256: str = ""
    detector_sha256: str = ""


def process_unit(path: str, spec: DegradationSpec, detector, embedder,
                 *, no_detect: bool = False, crop_no_align: bool = False
                 ) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Degrade, preprocess, embed, and measure quality for one image."""
    if no_detect and crop_no_align:
        raise FeatureError("no_detect and crop_no_align are mutually exclusive")
    info: dict[str, Any] = {"face_count": 0, "selected_bbox": "",
                            "hard_failure_reason": "", "warning_reason": "",
                            "quality": None}

    img = decode_image(path)
    if img is None:
        info["hard_failure_reason"] = "decode: unreadable image"
        return None, info

    try:
        img = apply_degradation(img, spec)          # BEFORE detection
    except Exception as exc:  # noqa: BLE001
        info["hard_failure_reason"] = f"degrade: {type(exc).__name__}: {exc}"
        return None, info

    if no_detect:
        import cv2
        from types import SimpleNamespace

        try:
            aligned = cv2.resize(img, (112, 112), interpolation=cv2.INTER_LINEAR)
            emb = embedder.embed(aligned[np.newaxis, ...])[0]
        except Exception as exc:  # noqa: BLE001
            info["hard_failure_reason"] = f"embed-no-detect: {type(exc).__name__}: {exc}"
            return None, info

        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        info["quality"] = SimpleNamespace(
            face_width="",
            face_height="",
            face_area="",
            blur_score=round(float(cv2.Laplacian(grey, cv2.CV_64F).var()), 6),
            brightness=round(float(np.mean(grey)), 6),
            contrast=round(float(np.std(grey)), 6),
            det_score="",
        )
        return emb, info

    try:
        faces = detector.get(img)
    except Exception as exc:  # noqa: BLE001
        info["hard_failure_reason"] = f"detect: {type(exc).__name__}: {exc}"
        return None, info

    info["face_count"] = len(faces)
    if not faces:
        info["hard_failure_reason"] = "detect: no face detected"
        return None, info
    if len(faces) > 1:
        faces = sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                       reverse=True)
        info["warning_reason"] = (f"multiple faces detected ({len(faces)}); "
                                  f"resolved by policy '{FACE_SELECTION_POLICY}'")

    face = faces[0]
    bbox = np.asarray(face.bbox, dtype=float)
    info["selected_bbox"] = "[" + ",".join(f"{v:.1f}" for v in bbox[:4]) + "]"

    if crop_no_align:
        import cv2

        height, width = img.shape[:2]
        x1 = max(0, min(width, int(np.floor(bbox[0]))))
        y1 = max(0, min(height, int(np.floor(bbox[1]))))
        x2 = max(0, min(width, int(np.ceil(bbox[2]))))
        y2 = max(0, min(height, int(np.ceil(bbox[3]))))
        if x2 <= x1 or y2 <= y1:
            info["hard_failure_reason"] = "crop: detector bbox is empty after image-bound clipping"
            return None, info
        crop = img[y1:y2, x1:x2]
        try:
            resized = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)
            emb = embedder.embed(resized[np.newaxis, ...])[0]
        except Exception as exc:  # noqa: BLE001
            info["hard_failure_reason"] = f"embed-crop-no-align: {type(exc).__name__}: {exc}"
            return None, info
        q, why = measure_quality(img, bbox, float(face.det_score))
        if q is None and not info["warning_reason"]:
            info["warning_reason"] = f"quality: {why}"
        info["quality"] = q
        return emb, info

    kps = getattr(face, "kps", None)
    if kps is None or np.asarray(kps).shape != (5, 2):
        info["hard_failure_reason"] = "landmarks: missing or malformed 5-point landmarks"
        return None, info

    try:
        aligned = align_face(img, np.asarray(kps, dtype=np.float64))
    except Exception as exc:  # noqa: BLE001
        info["hard_failure_reason"] = f"align: {type(exc).__name__}: {exc}"
        return None, info

    try:
        emb = embedder.embed(aligned[np.newaxis, ...])[0]
    except Exception as exc:  # noqa: BLE001
        info["hard_failure_reason"] = f"embed: {type(exc).__name__}: {exc}"
        return None, info

    q, why = measure_quality(img, bbox, float(face.det_score))
    if q is None and not info["warning_reason"]:
        info["warning_reason"] = f"quality: {why}"
    info["quality"] = q
    return emb, info


# --------------------------------------------------------------------------- #
def build_detector(model_root: Path, pack: str, det_size: int,
                   providers: list[str], expected_detector: str, strict: bool):
    from research._compat import import_face_analysis

    FaceAnalysis = import_face_analysis()
    app = FaceAnalysis(name=pack, root=str(model_root), providers=providers,
                       allowed_modules=["detection"])
    app.prepare(ctx_id=0 if any("CUDA" in p for p in providers) else -1,
                det_size=(det_size, det_size))
    facts = verify_resolved_detector(app, expected_detector, strict=strict)
    return app, facts


def resolve_conditions(args: argparse.Namespace) -> list[DegradationSpec]:
    """Condition list for a run. Must be identical in ``features`` and ``scores``.

    ``--clean-only`` exists for benchmarks that already encode the quality
    variation in the data itself (XQLFW). Applying this project's synthetic
    degradation on top of such a benchmark would confound two independent
    sources of quality loss. Default is False, so existing behaviour and every
    previously generated artefact are unchanged.
    """
    if getattr(args, "clean_only", False):
        return [DegradationSpec(CLEAN)]
    return parse_conditions(args.lowres_size, args.down_interp, args.up_interp)


def _flush_features(feat_csv: Path, store_path: Path, rows: list["FeatureRow"],
                    embeddings: list[np.ndarray]) -> None:
    """Persist the feature table and embedding store consistently.

    The embedding store is written **first**: feature rows reference embeddings
    by index, so a crash between the two writes must never leave a table that
    points past the end of the store.
    """
    if embeddings:
        tmp = store_path.with_suffix(".npy.partial")
        with tmp.open("wb") as fh:
            np.save(fh, np.vstack(embeddings).astype(np.float32))
        os.replace(tmp, store_path)

    tmp_csv = feat_csv.with_suffix(".csv.partial")
    with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FEATURE_FIELDS)
        w.writeheader()
        w.writerows(asdict(r) for r in rows)
    os.replace(tmp_csv, feat_csv)


def run_features(split: str, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Stage 1: one row per unique (image, condition) work unit."""
    pairs_csv = out_dir / f"{split}_pairs.csv"
    if not pairs_csv.is_file():
        raise FeatureError(f"{pairs_csv} not found - generate pairs first")
    with pairs_csv.open(encoding="utf-8") as fh:
        pairs = list(csv.DictReader(fh))

    conditions = resolve_conditions(args)
    clean = DegradationSpec(CLEAN)

    model_sha = sha256_file(args.model)
    det_path = args.model_root / "models" / args.pack_name / args.expected_detector
    no_detect = getattr(args, "no_detect", False)
    crop_no_align = getattr(args, "crop_no_align", False)
    if no_detect and crop_no_align:
        raise FeatureError("--no-detect and --crop-no-align are mutually exclusive")
    det_sha = "NO_DETECT" if no_detect else (
        sha256_file(det_path) if det_path.is_file() else "UNVERIFIED"
    )

    # ---- enumerate work units ----
    # reference: always clean.  probe: every condition.
    units: dict[str, dict[str, Any]] = {}
    roles: dict[str, set[str]] = {}
    for p in pairs:
        for role, path, sha, specs in (
            ("reference", p["reference_path"], p["reference_sha256"], [clean]),
            ("probe", p["probe_path"], p["probe_sha256"], conditions),
        ):
            ident = p[f"{role}_identity"]
            for spec in specs:
                k = cache_key(sha, spec.label, det_sha, model_sha,
                              role if args.cache_key_includes_role else None,
                              no_detect=no_detect, crop_no_align=crop_no_align)
                units.setdefault(k, {"path": path, "sha": sha, "identity": ident,
                                     "spec": spec, "role": role})
                roles.setdefault(k, set()).add(role)

    feat_csv = out_dir / f"{split}_image_features.csv"
    store_path = out_dir / f"{split}_embeddings.npy"
    done: dict[str, dict[str, str]] = {}
    if feat_csv.is_file() and not args.overwrite_features:
        with feat_csv.open(encoding="utf-8") as fh:
            done = {r["feature_id"]: r for r in csv.DictReader(fh)}
        logger.info("[FEAT] %s resuming: %d units already present", split, len(done))

    todo = [k for k in units if k not in done]
    logger.info("[FEAT] %s units=%d todo=%d", split, len(units), len(todo))

    detector = embedder = None
    embeddings: list[np.ndarray] = []
    if store_path.is_file() and done:
        embeddings = list(np.load(store_path))

    rows: list[FeatureRow] = [FeatureRow(**{k: v for k, v in r.items()
                                            if k in FeatureRow.__annotations__})
                              for r in done.values()] if done else []

    if todo:
        det_facts = {"actual_detector_file": "NO_DETECT"}
        if not no_detect:
            detector, det_facts = build_detector(
                args.model_root, args.pack_name, args.det_size, args.providers,
                args.expected_detector, not args.no_strict_detector)
        embedder = ResearchFaceEmbedder(str(args.model), args.providers)
        logger.info("[FEAT] detector=%s providers=%s",
                    det_facts["actual_detector_file"], embedder.info.active_providers)

    t0 = time.time()
    for i, k in enumerate(todo, 1):
        u = units[k]
        emb, info = process_unit(u["path"], u["spec"], detector, embedder,
                                 no_detect=no_detect, crop_no_align=crop_no_align)
        row = FeatureRow(
            feature_id=k, split=split, image_path=u["path"], identity=u["identity"],
            role="+".join(sorted(roles[k])), condition=u["spec"].label,
            processing_success=1 if emb is not None else 0,
            hard_failure_reason=info["hard_failure_reason"],
            warning_reason=info["warning_reason"],
            face_count=info["face_count"], selected_bbox=info["selected_bbox"],
            image_sha256=u["sha"], model_sha256=model_sha, detector_sha256=det_sha,
            embedding_store=store_path.name if emb is not None else "",
        )
        if info["quality"] is not None:
            for c in QUALITY_COLUMNS:
                setattr(row, c, getattr(info["quality"], c))
        if emb is not None:
            row.embedding_index = len(embeddings)
            embeddings.append(emb)
        rows.append(row)

        if i % 200 == 0 or i == len(todo):
            rate = i / max(1e-9, time.time() - t0)
            logger.info("[FEAT] %s %d/%d (%.1f units/s, eta %.1f min)",
                        split, i, len(todo), rate, (len(todo) - i) / rate / 60)

        # Periodic checkpoint. Without this the stage is only resumable between
        # *completed* runs: an interruption part-way through a long benchmark
        # would discard every unit computed so far.
        every = getattr(args, "checkpoint_every", 0) or 0
        if every and i % every == 0 and i != len(todo):
            _flush_features(feat_csv, store_path, rows, embeddings)
            logger.info("[FEAT] checkpoint at %d/%d", i, len(todo))

    _flush_features(feat_csv, store_path, rows, embeddings)

    ok = sum(1 for r in rows if r.processing_success == 1)
    return {
        "split": split, "units_total": len(units), "units_processed_this_run": len(todo),
        "success": ok, "hard_failures": len(rows) - ok,
        "warnings": sum(1 for r in rows if r.warning_reason),
            "conditions": [c.label for c in conditions],
        "no_detect": no_detect,
        "crop_no_align": crop_no_align,
        "preprocessing_mode": (
            "no_detect_whole_image_resize" if no_detect else
            "detect_crop_resize_no_landmark_alignment" if crop_no_align else
            "detect_five_point_alignment"
        ),
        "cache_key_includes_role": args.cache_key_includes_role,
        "model_sha256": model_sha, "detector_sha256": det_sha,
        "elapsed_s": round(time.time() - t0, 1),
    }


# --------------------------------------------------------------------------- #
def run_scores(split: str, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Stage 2: join the frozen pair list against cached features."""
    with (out_dir / f"{split}_pairs.csv").open(encoding="utf-8") as fh:
        pairs = list(csv.DictReader(fh))
    feat_csv = out_dir / f"{split}_image_features.csv"
    if not feat_csv.is_file():
        raise FeatureError(f"{feat_csv} not found - run the features stage first")
    with feat_csv.open(encoding="utf-8") as fh:
        feats = {r["feature_id"]: r for r in csv.DictReader(fh)}
    store_path = out_dir / f"{split}_embeddings.npy"
    if store_path.is_file():
        store = np.load(store_path)
    else:
        # No embedding was produced at all: every image failed. That is a real,
        # reportable outcome (e.g. a misconfigured detector), so continue and
        # emit a score file where every row is an explicit failure, rather than
        # dying with a confusing "file not found".
        n_ok = sum(1 for r in feats.values() if r["processing_success"] == "1")
        if n_ok:
            raise FeatureError(
                f"{store_path} is missing but {n_ok} feature row(s) claim success. "
                "The embedding store and the feature table are inconsistent; "
                "re-run the features stage with --overwrite-features."
            )
        logger.warning("no embeddings were produced for split %r - every image "
                       "failed; writing an all-failure score file", split)
        store = np.zeros((0, 512), dtype=np.float32)

    conditions = resolve_conditions(args)
    no_detect = getattr(args, "no_detect", False)
    crop_no_align = getattr(args, "crop_no_align", False)
    clean = DegradationSpec(CLEAN)
    any_feat = next(iter(feats.values()))
    model_sha, det_sha = any_feat["model_sha256"], any_feat["detector_sha256"]

    rows: list[dict[str, Any]] = []
    for spec in conditions:
        for p in pairs:
            rk = cache_key(p["reference_sha256"], clean.label, det_sha, model_sha,
                           "reference" if args.cache_key_includes_role else None,
                           no_detect=no_detect, crop_no_align=crop_no_align)
            pk = cache_key(p["probe_sha256"], spec.label, det_sha, model_sha,
                           "probe" if args.cache_key_includes_role else None,
                           no_detect=no_detect, crop_no_align=crop_no_align)
            rf, pf = feats.get(rk), feats.get(pk)
            row: dict[str, Any] = {
                "pair_id": p["pair_id"], "split": split, "condition": spec.label,
                "label": int(p["label"]),
                "reference_identity": p["reference_identity"],
                "probe_identity": p["probe_identity"],
                "reference_feature_id": rk, "probe_feature_id": pk,
                "reference_condition": clean.label,
                "similarity_score": "", "processing_success": 0, "failure_reason": "",
            }
            for c in QUALITY_COLUMNS:
                row[f"probe_{c}"] = (pf.get(c, "") if pf else "")

            if rf is None or pf is None:
                row["failure_reason"] = "missing feature row (cache incomplete)"
            elif rf["processing_success"] != "1" or pf["processing_success"] != "1":
                bad = "reference" if rf["processing_success"] != "1" else "probe"
                src = rf if bad == "reference" else pf
                row["failure_reason"] = f"{bad}: {src['hard_failure_reason']}"
            else:
                a = store[int(rf["embedding_index"])]
                b = store[int(pf["embedding_index"])]
                row["similarity_score"] = float(cosine_similarity(a[None, :], b[None, :])[0])
                row["processing_success"] = 1
            rows.append(row)

    out = out_dir / f"{split}_scores.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SCORE_FIELDS)
        w.writeheader()
        w.writerows(rows)

    ok = sum(1 for r in rows if r["processing_success"] == 1)
    by_cond = {c.label: sum(1 for r in rows if r["condition"] == c.label)
               for c in conditions}
    return {
        "split": split, "score_rows": len(rows), "processed": ok,
        "failed": len(rows) - ok, "rows_by_condition": by_cond,
        "genuine_rows": sum(1 for r in rows if r["label"] == 1),
        "impostor_rows": sum(1 for r in rows if r["label"] == 0),
        "genuine_processed": sum(1 for r in rows if r["label"] == 1
                                 and r["processing_success"] == 1),
        "impostor_processed": sum(1 for r in rows if r["label"] == 0
                                  and r["processing_success"] == 1),
        "output": _rel(out),
    }


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Feature and score generation.")
    ap.add_argument("stage", choices=["features", "scores"])
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--out-dir", type=Path,
                    default=REPO_ROOT / "research/outputs/main_experiment")
    ap.add_argument("--model", type=Path,
                    default=REPO_ROOT / "models/buffalo_l/w600k_r50.onnx")
    ap.add_argument("--model-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--pack-name", default="buffalo_l")
    ap.add_argument("--expected-detector", default="det_10g.onnx")
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--providers", nargs="*", default=["CPUExecutionProvider"])
    ap.add_argument("--lowres-size", type=int, default=32)
    ap.add_argument("--down-interp", default="area")
    ap.add_argument("--up-interp", default="linear")
    ap.add_argument("--checkpoint-every", type=int, default=500,
                    help="flush the feature table every N units so an "
                         "interrupted run keeps its work (0 disables)")
    ap.add_argument("--clean-only", action="store_true",
                    help="skip the synthetic low-resolution condition; use for "
                         "benchmarks whose quality variation is already in the data")
    preprocess_group = ap.add_mutually_exclusive_group()
    preprocess_group.add_argument("--no-detect", action="store_true",
                                  help="skip face detection/alignment and resize the whole image "
                                       "to 112x112 before embedding; for pre-cropped benchmarks "
                                       "such as QMUL-SurvFace")
    preprocess_group.add_argument("--crop-no-align", action="store_true",
                                  help="detect the largest face, crop its bounding box, resize to "
                                       "112x112, and skip landmark alignment")
    ap.add_argument("--cache-key-includes-role", action="store_true")
    ap.add_argument("--overwrite-features", action="store_true")
    ap.add_argument("--no-strict-detector", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s")
    fn = run_features if args.stage == "features" else run_scores
    result = fn(args.split, args.out_dir, args)
    result["code_version"] = CODE_VERSION
    result["generated_utc"] = datetime.now(timezone.utc).isoformat()
    (args.out_dir / f"{args.split}_{args.stage}_manifest.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
