"""Tests for the additive learned quality-aware adapter."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.learned_adapter import (  # noqa: E402
    DECISION_FIELDS,
    METRIC_FIELDS,
    LearnedAdapterError,
    calibrate_adapter,
    evaluate_targets,
    fit_adapter,
    load_score_rows,
    run,
)


FIELDS = [
    "pair_id", "split", "condition", "label",
    "reference_identity", "probe_identity",
    "similarity_score", "processing_success", "probe_blur_score",
    "probe_brightness", "probe_contrast", "probe_face_area", "probe_det_score",
]


def _write_scores(path: Path, split: str, *, shift: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for i in range(80):
            w.writerow({
                "pair_id": f"g{i}", "split": split, "condition": "clean",
                "label": 1, "reference_identity": f"id{i}",
                "probe_identity": f"id{i}",
                "similarity_score": 0.72 + shift + i * 0.0005,
                "processing_success": 1, "probe_blur_score": 120 + i,
                "probe_brightness": 100, "probe_contrast": 40,
                "probe_face_area": 9000, "probe_det_score": 0.8,
            })
        for i in range(240):
            w.writerow({
                "pair_id": f"i{i}", "split": split, "condition": "clean",
                "label": 0, "reference_identity": f"a{i}",
                "probe_identity": f"b{i}",
                "similarity_score": 0.10 + shift + (i % 40) * 0.001,
                "processing_success": 1, "probe_blur_score": 20 + i % 40,
                "probe_brightness": 90, "probe_contrast": 25,
                "probe_face_area": 2500, "probe_det_score": 0.7,
            })


def test_training_refuses_test_split(tmp_path):
    _write_scores(tmp_path / "test_scores.csv", "test")
    rows = load_score_rows(tmp_path / "test_scores.csv", "test")
    with pytest.raises(Exception, match="LEAKAGE GUARD"):
        fit_adapter(rows, max_iter=3)


def test_adapter_calibrates_and_evaluates_without_condition_labels(tmp_path):
    _write_scores(tmp_path / "dev_scores.csv", "dev")
    _write_scores(tmp_path / "test_scores.csv", "test")
    dev = load_score_rows(tmp_path / "dev_scores.csv", "dev")
    test = load_score_rows(tmp_path / "test_scores.csv", "test")

    model = fit_adapter(dev, max_iter=30)
    cal = calibrate_adapter(dev, model, alpha=0.01, beta=0.05)
    assert cal["accept_threshold"] >= cal["reject_threshold"]
    assert model.as_dict()["uses_condition_label"] is False

    metrics, decisions = evaluate_targets(
        model, cal, {"toy": test}, calibration_source="toy_dev",
        alpha=0.01, beta=0.05)
    assert {m["method"] for m in metrics} == {
        "learned_calibration", "learned_selective"}
    assert all(set(METRIC_FIELDS) == set(m) for m in metrics)
    assert all(set(DECISION_FIELDS) == set(d) for d in decisions)

    forced = next(m for m in metrics if m["method"] == "learned_calibration"
                  and m["condition"] == "POOLED")
    assert forced["coverage"] == pytest.approx(1.0)
    assert forced["meets_alpha_on_decided"] is True


def test_run_writes_separate_outputs_only(tmp_path):
    outputs = tmp_path / "outputs"
    train = outputs / "main_experiment"
    target = outputs / "xqlfw_experiment"
    _write_scores(train / "dev_scores.csv", "dev")
    _write_scores(target / "test_scores.csv", "test", shift=-0.01)
    out = outputs / "learned_adapter_test"

    manifest = run(train, ["xqlfw_experiment"], out, outputs=outputs, max_iter=30)
    assert manifest["status"].startswith("additive")
    for f in manifest["outputs"]:
        assert (out / f).is_file()
    assert not (target / "test_metrics.csv").exists()


def test_missing_score_file_names_the_file(tmp_path):
    with pytest.raises(LearnedAdapterError, match="dev_scores.csv"):
        load_score_rows(tmp_path / "dev_scores.csv", "dev")
