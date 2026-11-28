"""Tests for the additive quality-aware metric adapter."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.metric_adapter import (  # noqa: E402
    DECISION_FIELDS,
    METRIC_FIELDS,
    MetricAdapterError,
    calibrate_metric_adapter,
    evaluate_targets,
    fit_metric_adapter,
    load_metric_rows,
    run,
)


SCORE_FIELDS = [
    "pair_id", "split", "condition", "label",
    "reference_identity", "probe_identity",
    "reference_feature_id", "probe_feature_id",
    "similarity_score", "processing_success",
    "probe_blur_score", "probe_brightness", "probe_contrast",
    "probe_face_area", "probe_det_score",
]

IMAGE_FIELDS = [
    "feature_id", "split", "image_path", "identity", "role", "condition",
    "processing_success", "face_area", "blur_score", "brightness",
    "contrast", "det_score", "embedding_index", "embedding_store",
]


def _make_embedding(idx: int, *, same_group: bool) -> np.ndarray:
    rng = np.random.default_rng(1000 + idx)
    base = np.zeros(8, dtype=np.float64)
    base[0] = 1.0 if same_group else -1.0
    vec = base + rng.normal(0.0, 0.02, size=8)
    vec /= np.linalg.norm(vec)
    return vec.astype(np.float32)


def _write_experiment(path: Path, split: str, *, shift: float = 0.0) -> None:
    path.mkdir(parents=True, exist_ok=True)
    feature_rows: list[dict[str, object]] = []
    score_rows: list[dict[str, object]] = []
    embeddings: list[np.ndarray] = []

    def add_feature(fid: str, identity: str, role: str, idx: int, same_group: bool) -> None:
        embeddings.append(_make_embedding(idx, same_group=same_group))
        feature_rows.append({
            "feature_id": fid, "split": split, "image_path": f"{fid}.jpg",
            "identity": identity, "role": role, "condition": "clean",
            "processing_success": 1, "face_area": 9000,
            "blur_score": 100, "brightness": 110, "contrast": 42,
            "det_score": 0.8, "embedding_index": len(embeddings) - 1,
            "embedding_store": f"{split}_embeddings.npy",
        })

    for i in range(80):
        ref = f"g_ref_{i}"
        probe = f"g_probe_{i}"
        add_feature(ref, f"id{i}", "reference", i, True)
        add_feature(probe, f"id{i}", "probe", i + 200, True)
        score_rows.append({
            "pair_id": f"g{i}", "split": split, "condition": "clean",
            "label": 1, "reference_identity": f"id{i}",
            "probe_identity": f"id{i}",
            "reference_feature_id": ref, "probe_feature_id": probe,
            "similarity_score": 0.72 + shift + i * 0.0005,
            "processing_success": 1, "probe_blur_score": 120 + i,
            "probe_brightness": 100, "probe_contrast": 40,
            "probe_face_area": 9000, "probe_det_score": 0.8,
        })

    for i in range(240):
        ref = f"i_ref_{i}"
        probe = f"i_probe_{i}"
        add_feature(ref, f"a{i}", "reference", i + 400, True)
        add_feature(probe, f"b{i}", "probe", i + 800, False)
        score_rows.append({
            "pair_id": f"i{i}", "split": split, "condition": "clean",
            "label": 0, "reference_identity": f"a{i}",
            "probe_identity": f"b{i}",
            "reference_feature_id": ref, "probe_feature_id": probe,
            "similarity_score": 0.10 + shift + (i % 40) * 0.001,
            "processing_success": 1, "probe_blur_score": 20 + i % 40,
            "probe_brightness": 90, "probe_contrast": 25,
            "probe_face_area": 2500, "probe_det_score": 0.7,
        })

    with (path / f"{split}_image_features.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=IMAGE_FIELDS)
        writer.writeheader()
        writer.writerows(feature_rows)
    with (path / f"{split}_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(score_rows)
    np.save(path / f"{split}_embeddings.npy", np.vstack(embeddings))


def test_training_refuses_test_split(tmp_path):
    _write_experiment(tmp_path, "test")
    rows = load_metric_rows(tmp_path, "test")
    with pytest.raises(Exception, match="LEAKAGE GUARD"):
        fit_metric_adapter(rows, max_iter=3)


def test_metric_adapter_joins_embeddings_and_evaluates(tmp_path):
    _write_experiment(tmp_path, "dev")
    _write_experiment(tmp_path, "test")
    dev = load_metric_rows(tmp_path, "dev")
    test = load_metric_rows(tmp_path, "test")

    assert "embedding_l2_distance" in dev[0].features
    model = fit_metric_adapter(dev, max_iter=30)
    cal = calibrate_metric_adapter(dev, model, alpha=0.01, beta=0.05)
    assert cal["accept_threshold"] >= cal["reject_threshold"]
    assert model.as_dict()["uses_condition_label"] is False

    metrics, decisions = evaluate_targets(
        model, cal, {"toy": test}, calibration_source="toy_dev",
        alpha=0.01, beta=0.05)
    assert {m["method"] for m in metrics} == {"metric_adapter", "metric_selective"}
    assert all(set(METRIC_FIELDS) == set(m) for m in metrics)
    assert all(set(DECISION_FIELDS) == set(d) for d in decisions)

    forced = next(m for m in metrics if m["method"] == "metric_adapter"
                  and m["condition"] == "POOLED")
    assert forced["coverage"] == pytest.approx(1.0)
    assert forced["meets_alpha_on_decided"] is True


def test_run_writes_separate_outputs_only(tmp_path):
    outputs = tmp_path / "outputs"
    train = outputs / "main_experiment"
    target = outputs / "xqlfw_experiment"
    _write_experiment(train, "dev")
    _write_experiment(target, "test", shift=-0.01)
    out = outputs / "metric_adapter_test"

    manifest = run(train, ["xqlfw_experiment"], out, outputs=outputs, max_iter=30)
    assert manifest["status"].startswith("additive")
    for f in manifest["outputs"]:
        assert (out / f).is_file()
    assert not (target / "test_metrics.csv").exists()


def test_missing_embedding_file_names_the_file(tmp_path):
    with pytest.raises(MetricAdapterError, match="dev_scores.csv"):
        load_metric_rows(tmp_path, "dev")
