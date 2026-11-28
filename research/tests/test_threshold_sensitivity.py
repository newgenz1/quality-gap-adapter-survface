"""Tests for threshold sensitivity analysis."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.metric_adapter import MetricRow  # noqa: E402
from research.threshold_sensitivity import collect_sensitivity, run  # noqa: E402


class DummyAdapter:
    def __init__(self, probs: list[float]):
        self.probs = np.asarray(probs, dtype=np.float64)

    def predict_proba(self, rows):
        return self.probs[:len(rows)]


def _row(i: int, label: int, split: str = "dev") -> MetricRow:
    return MetricRow(
        pair_id=f"p{i}",
        split=split,
        condition="clean",
        label=label,
        score=0.5,
        processed=True,
        ref_identity=f"r{i}",
        probe_identity=f"p{i}",
        features={"probe_blur_score": 100.0},
    )


def test_collect_sensitivity_returns_pooled_rows_for_each_alpha_and_coverage():
    rows = [_row(i, 1 if i < 5 else 0) for i in range(10)]
    adapter = DummyAdapter([0.95, 0.90, 0.85, 0.20, 0.10, 0.70, 0.30, 0.15, 0.05, 0.01])

    result = collect_sensitivity(
        adapter, rows, {"toy": rows}, calibration_source="toy",
        alphas=[0.01, 0.2], coverage_levels=[0.4, 0.6])
    assert len(result) == 4
    assert {r["target_dataset"] for r in result} == {"toy"}
    assert {r["alpha"] for r in result} == {0.01, 0.2}
    assert {r["target_coverage"] for r in result} == {0.4, 0.6}


def _write_minimal_experiment(path: Path, split: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    features = [
        "pair_id", "split", "condition", "label", "reference_identity",
        "probe_identity", "reference_feature_id", "probe_feature_id",
        "similarity_score", "processing_success", "probe_blur_score",
        "probe_brightness", "probe_contrast", "probe_face_area", "probe_det_score",
    ]
    image_fields = [
        "feature_id", "split", "image_path", "identity", "role", "condition",
        "processing_success", "embedding_index", "embedding_store",
    ]
    embeddings = []
    image_rows = []
    score_rows = []
    for i in range(12):
        label = 1 if i < 6 else 0
        ref = f"r{i}"
        probe = f"p{i}"
        ref_vec = np.array([1.0, 0.0], dtype=np.float32)
        probe_vec = np.array([0.95, 0.05], dtype=np.float32) if label else np.array([0.0, 1.0], dtype=np.float32)
        for fid, vec, role in ((ref, ref_vec, "reference"), (probe, probe_vec, "probe")):
            image_rows.append({
                "feature_id": fid, "split": split, "image_path": f"{fid}.jpg",
                "identity": fid, "role": role, "condition": "clean",
                "processing_success": 1, "embedding_index": len(embeddings),
                "embedding_store": f"{split}_embeddings.npy",
            })
            embeddings.append(vec)
        score_rows.append({
            "pair_id": f"pair{i}", "split": split, "condition": "clean",
            "label": label, "reference_identity": ref, "probe_identity": probe,
            "reference_feature_id": ref, "probe_feature_id": probe,
            "similarity_score": 0.9 if label else 0.1,
            "processing_success": 1, "probe_blur_score": 100,
            "probe_brightness": 100, "probe_contrast": 40,
            "probe_face_area": 9000, "probe_det_score": 0.8,
        })
    with (path / f"{split}_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=features)
        writer.writeheader()
        writer.writerows(score_rows)
    with (path / f"{split}_image_features.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=image_fields)
        writer.writeheader()
        writer.writerows(image_rows)
    np.save(path / f"{split}_embeddings.npy", np.vstack(embeddings))


def test_run_writes_sensitivity_outputs(tmp_path):
    outputs = tmp_path / "outputs"
    train = outputs / "train"
    target = outputs / "target"
    _write_minimal_experiment(train, "dev")
    _write_minimal_experiment(target, "test")
    out = outputs / "sensitivity"

    manifest = run(train, ["target"], out, outputs=outputs,
                   alphas=[0.01], coverage_levels=[0.5], max_iter=5)
    assert manifest["outputs"][0] == "threshold_sensitivity.csv"
    assert (out / "threshold_sensitivity.html").is_file()
    assert not (target / "test_metrics.csv").exists()
