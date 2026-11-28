"""Build a detect-crop-no-align ablation using saved detector boxes.

Reuses the exact largest-face boxes from each benchmark's existing
detect+align run, so this variant removes landmark alignment without rerunning
or changing face detection. Input pair files and scoring outputs stay separate.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.features import (
    FEATURE_FIELDS,
    FeatureRow,
    cache_key,
    decode_image,
    sha256_file,
)
from research.embedder import ResearchFaceEmbedder

OUT_ROOT = ROOT / "research/outputs/detect_crop_noalign_ablation_v1"
SOURCES = {
    "lfw": ROOT / "research/outputs/main_experiment/test_image_features.csv",
    "xqlfw": ROOT / "research/outputs/xqlfw_experiment/test_image_features.csv",
}
MODEL = ROOT / "models/buffalo_l/w600k_r50.onnx"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_feature_rows(path: Path, rows: list[FeatureRow]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FEATURE_FIELDS)
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def _parse_bbox(value: str) -> np.ndarray | None:
    try:
        result = np.asarray([float(part) for part in value.strip("[]").split(",")], dtype=float)
    except (TypeError, ValueError):
        return None
    return result if result.shape == (4,) and np.isfinite(result).all() else None


def build(dataset: str) -> dict[str, Any]:
    out = OUT_ROOT / dataset
    pairs = read_csv(out / "test_pairs.csv")
    source_path = SOURCES[dataset]
    source_rows = [r for r in read_csv(source_path) if r.get("condition") == "clean"]
    source_by_sha: dict[str, dict[str, str]] = {}
    for row in source_rows:
        old = source_by_sha.get(row["image_sha256"])
        if old and old.get("selected_bbox") != row.get("selected_bbox"):
            raise ValueError(f"Inconsistent cached detector boxes for {row['image_sha256']}")
        source_by_sha[row["image_sha256"]] = row

    units: dict[str, dict[str, Any]] = {}
    for pair in pairs:
        for role in ("reference", "probe"):
            digest = pair[f"{role}_sha256"]
            unit = units.setdefault(digest, {
                "path": pair[f"{role}_path"],
                "identity": pair[f"{role}_identity"],
                "roles": set(),
            })
            if unit["path"] != pair[f"{role}_path"] or unit["identity"] != pair[f"{role}_identity"]:
                raise ValueError(f"Image hash maps to conflicting metadata in {dataset}: {digest}")
            unit["roles"].add(role)

    source_detector_hashes = {r["detector_sha256"] for r in source_rows}
    source_model_hashes = {r["model_sha256"] for r in source_rows}
    if len(source_detector_hashes) != 1 or len(source_model_hashes) != 1:
        raise ValueError(f"Expected one detector and model hash in source features for {dataset}")
    detector_sha = next(iter(source_detector_hashes))
    model_sha = next(iter(source_model_hashes))
    if model_sha != sha256_file(MODEL):
        raise ValueError(f"Recognition checkpoint hash mismatch for {dataset}")
    detector_path = ROOT / "models/buffalo_l/det_10g.onnx"
    if detector_sha != sha256_file(detector_path):
        raise ValueError(f"Detector hash mismatch for {dataset}")

    import cv2

    embedder = ResearchFaceEmbedder(str(MODEL), ["CPUExecutionProvider"])
    crops: list[np.ndarray | None] = []
    rows: list[FeatureRow] = []
    counters = {"success": 0, "no_bbox": 0, "crop_or_decode_failure": 0}
    for index, (image_sha, unit) in enumerate(units.items(), 1):
        source = source_by_sha.get(image_sha)
        if source is None:
            raise ValueError(f"No existing detected feature row for image hash {image_sha}")
        feature_id = cache_key(
            image_sha,
            "clean",
            detector_sha,
            model_sha,
            crop_no_align=True,
        )
        bbox = _parse_bbox(source.get("selected_bbox", ""))
        failure = ""
        crop_112 = None
        if bbox is None or int(source.get("face_count") or 0) < 1:
            failure = source.get("hard_failure_reason") or "detect: no cached face bounding box"
            counters["no_bbox"] += 1
        else:
            image = decode_image(unit["path"])
            if image is None:
                failure = "decode: unreadable image at the path in the frozen pair list"
            else:
                height, width = image.shape[:2]
                x1 = max(0, min(width, int(np.floor(bbox[0]))))
                y1 = max(0, min(height, int(np.floor(bbox[1]))))
                x2 = max(0, min(width, int(np.ceil(bbox[2]))))
                y2 = max(0, min(height, int(np.ceil(bbox[3]))))
                if x2 <= x1 or y2 <= y1:
                    failure = "crop: cached detector bbox is empty after clipping"
                else:
                    crop = image[y1:y2, x1:x2]
                    crop_112 = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)
            if failure:
                counters["crop_or_decode_failure"] += 1
        row = FeatureRow(
            feature_id=feature_id,
            split="test",
            image_path=unit["path"],
            identity=unit["identity"],
            role="+".join(sorted(unit["roles"])),
            condition="clean",
            processing_success=0,
            hard_failure_reason=failure,
            warning_reason=source.get("warning_reason", ""),
            face_count=int(source.get("face_count") or 0),
            selected_bbox=source.get("selected_bbox", ""),
            embedding_index="",
            embedding_store="",
            image_sha256=image_sha,
            model_sha256=model_sha,
            detector_sha256=detector_sha,
        )
        for column in ("face_width", "face_height", "face_area", "blur_score", "brightness", "contrast", "det_score"):
            setattr(row, column, source.get(column, ""))
        crops.append(crop_112)
        rows.append(row)
        if index % 500 == 0 or index == len(units):
            print(f"[{dataset.upper()}] cropped {index}/{len(units)} image units", flush=True)

    embeddings: list[np.ndarray] = []
    valid_indices = [i for i, crop in enumerate(crops) if crop is not None]
    batch_size = 64
    for start in range(0, len(valid_indices), batch_size):
        batch_indices = valid_indices[start:start + batch_size]
        batch = np.stack([crops[i] for i in batch_indices])
        batch_embeddings = embedder.embed(batch)
        for i, embedding in zip(batch_indices, batch_embeddings):
            rows[i].processing_success = 1
            rows[i].embedding_index = len(embeddings)
            rows[i].embedding_store = "test_embeddings.npy"
            embeddings.append(embedding)
        if start + batch_size >= len(valid_indices) or (start // batch_size) % 20 == 0:
            print(f"[{dataset.upper()}] embedded {min(start + batch_size, len(valid_indices))}/{len(valid_indices)} crops", flush=True)
    counters["success"] = len(embeddings)
    counters["crop_or_decode_failure"] = len(units) - counters["no_bbox"] - len(embeddings)

    _write_feature_rows(out / "test_image_features.csv", rows)
    matrix = np.stack(embeddings).astype(np.float32) if embeddings else np.zeros((0, 512), dtype=np.float32)
    np.save(out / "test_embeddings.npy", matrix)
    manifest = {
        "split": "test",
        "dataset": dataset.upper(),
        "units_total": len(units),
        "units_processed": len(units),
        "embedding_batch_size": batch_size,
        "success": counters["success"],
        "failures_no_cached_bbox": counters["no_bbox"],
        "failures_crop_or_decode": counters["crop_or_decode_failure"],
        "preprocessing_mode": "reuse largest-face bbox from matching detect+align feature table; crop and resize to 112x112; no landmark alignment",
        "cached_detector_features": str(source_path.relative_to(ROOT)),
        "cached_detector_feature_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "model_sha256": model_sha,
        "detector_sha256": detector_sha,
        "crop_rounding": "floor x1/y1; ceil x2/y2; clip to image bounds",
        "resize_interpolation": "cv2.INTER_LINEAR",
        "outputs": ["test_image_features.csv", "test_embeddings.npy"],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out / "test_features_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    reports = [build(dataset) for dataset in ("lfw", "xqlfw")]
    print(json.dumps(reports, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
