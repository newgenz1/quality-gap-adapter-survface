"""Tests for XQLFW protocol audit and fair selective comparison reports."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.fair_selective_comparison import evaluate_method, run as run_fair  # noqa: E402
from research.fair_selective_comparison import DecisionRow  # noqa: E402
from research.xqlfw_protocol_audit import CalibrationSource, run as run_audit  # noqa: E402


def _write_identities(path: Path, identities: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["identity"])
        writer.writeheader()
        writer.writerows({"identity": x} for x in identities)


def test_xqlfw_protocol_audit_marks_overlap_and_disjoint_sources(tmp_path):
    xq = tmp_path / "xqlfw"
    _write_identities(xq / "test_identities.csv", ["a", "b", "c"])
    lfw = tmp_path / "lfw" / "dev_identities.csv"
    surv = tmp_path / "surv" / "dev_identities.csv"
    _write_identities(lfw, ["a", "z"])
    _write_identities(surv, ["1001", "1002"])

    out = tmp_path / "audit"
    manifest = run_audit(
        xq, out,
        sources=[
            CalibrationSource("lfw", lfw),
            CalibrationSource("surv", surv),
        ],
    )
    rows = {r["calibration_source"]: r for r in manifest["summary"]}
    assert rows["lfw"]["status"] == "FAIL_DIAGNOSTIC_ONLY"
    assert rows["lfw"]["overlap_count"] == 1
    assert rows["surv"]["status"] == "PASS_DISJOINT"
    assert (out / "xqlfw_protocol_audit.html").is_file()


def test_evaluate_method_uses_decided_denominator_for_coverage():
    rows = [
        DecisionRow("g1", "clean", 1, True, 0.9, 0.5, "m", "toy"),
        DecisionRow("g2", "clean", 1, True, 0.1, 0.5, "m", "toy"),
        DecisionRow("i1", "clean", 0, True, 0.8, 0.5, "m", "toy"),
        DecisionRow("i2", "clean", 0, True, 0.2, 0.5, "m", "toy"),
    ]
    metric = evaluate_method(rows, target_coverage=1.0, alpha=0.01)
    assert metric["observed_FMR"] == pytest.approx(0.5)
    assert metric["observed_FNMR"] == pytest.approx(0.5)
    assert metric["actual_coverage"] == pytest.approx(1.0)


def _write_baseline_decisions(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "pair_id", "condition", "label", "score", "quality_value", "quality_bin",
        "global_threshold", "global_decision", "quality_threshold",
        "quality_decision", "oracle_threshold", "oracle_decision",
        "processing_success", "failure_policy_applied",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for i in range(12):
            label = 1 if i < 6 else 0
            score = 0.8 if label else 0.2
            writer.writerow({
                "pair_id": f"p{i}", "condition": "clean", "label": label,
                "score": score, "quality_value": 100, "quality_bin": "high",
                "global_threshold": 0.5, "global_decision": int(label == 1),
                "quality_threshold": 0.5, "quality_decision": int(label == 1),
                "oracle_threshold": 0.5, "oracle_decision": int(label == 1),
                "processing_success": 1, "failure_policy_applied": "",
            })


def _write_metric_decisions(path: Path, target: str) -> None:
    fields = [
        "target_dataset", "method", "pair_id", "condition", "label",
        "probability_same", "decision", "calibration_threshold",
        "accept_threshold", "reject_threshold", "processing_success", "score",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for i in range(12):
            label = 1 if i < 6 else 0
            prob = 0.8 if label else 0.2
            writer.writerow({
                "target_dataset": target, "method": "metric_adapter",
                "pair_id": f"p{i}", "condition": "clean", "label": label,
                "probability_same": prob, "decision": "accept" if label else "reject",
                "calibration_threshold": 0.5, "accept_threshold": 0.5,
                "reject_threshold": 0.4, "processing_success": 1, "score": prob,
            })


def test_fair_comparison_writes_outputs_without_touching_target_metrics(tmp_path):
    outputs = tmp_path / "outputs"
    target = outputs / "toy_experiment"
    _write_baseline_decisions(target / "test_decisions.csv")
    metric = outputs / "metric_adapter_survcalib" / "metric_adapter_decisions.csv"
    _write_metric_decisions(metric, "toy_experiment")
    out = outputs / "fair"

    manifest = run_fair(out, outputs=outputs, metric_decisions=metric,
                        target_dirs=["toy_experiment"],
                        coverage_levels=[0.5, 1.0])
    assert manifest["outputs"][0] == "fair_selective_comparison.csv"
    assert (out / "fair_selective_comparison.html").is_file()
    assert not (target / "test_metrics.csv").exists()
