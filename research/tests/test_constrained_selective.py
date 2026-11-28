"""Tests for constrained selective thresholding."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.constrained_selective import calibrate_rules, evaluate_targets  # noqa: E402
from research.metric_adapter import MetricAdapter, MetricPreprocessor, MetricRow  # noqa: E402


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


def test_calibrate_rules_refuses_test_split():
    rows = [_row(i, 1 if i < 5 else 0, split="test") for i in range(10)]
    adapter = DummyAdapter([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01])
    with pytest.raises(Exception, match="LEAKAGE GUARD"):
        calibrate_rules(rows, adapter, coverage_levels=[0.5])


def test_calibrate_rules_respects_alpha_and_coverage():
    rows = [_row(i, 1 if i < 5 else 0) for i in range(10)]
    probs = [0.95, 0.90, 0.85, 0.20, 0.10, 0.70, 0.30, 0.15, 0.05, 0.01]
    adapter = DummyAdapter(probs)

    rules = calibrate_rules(rows, adapter, alpha=0.01, coverage_levels=[0.6])
    rule = rules["0.6"]
    assert rule.development_FMR <= 0.01
    assert rule.development_coverage >= 0.6
    assert rule.accept_threshold > rule.reject_threshold

    metrics, decisions = evaluate_targets(
        adapter, rules, {"toy": rows}, calibration_source="toy",
        alpha=0.01)
    pooled = next(m for m in metrics if m["condition"] == "POOLED")
    assert pooled["meets_alpha"] is True
    assert decisions


def test_metric_adapter_shape_can_be_serialized():
    pre = MetricPreprocessor(["score"], {"score": "raw"}, {"score": 0.0}, [0.0], [1.0])
    adapter = MetricAdapter([1.0], 0.0, pre, 0.0, 1, 1.0, 1.0)
    assert adapter.as_dict()["uses_condition_label"] is False


def test_tar_counts_accepted_genuine_not_one_minus_fnmr():
    """With a third outcome, TAR must be accepted genuine / genuine, not 1-FNMR.

    Five genuine and five impostor rows.  Only one genuine pair lands above the
    accept threshold; three genuine pairs land in the inconclusive band.  A
    correct TAR is therefore 1/5, while ``1 - FNMR`` would report 4/5.
    """
    rows = [_row(i, 1 if i < 5 else 0) for i in range(10)]
    probs = [0.95, 0.60, 0.55, 0.50, 0.02, 0.45, 0.30, 0.15, 0.05, 0.01]
    adapter = DummyAdapter(probs)

    rules = calibrate_rules(rows, adapter, alpha=0.01, coverage_levels=[0.2])
    rule = rules["0.2"]
    metrics, _ = evaluate_targets(adapter, rules, {"toy": rows},
                                  calibration_source="toy", alpha=0.01)
    pooled = next(m for m in metrics if m["condition"] == "POOLED")

    accepted = sum(1 for i, r in enumerate(rows)
                   if r.label == 1 and probs[i] >= rule.accept_threshold)
    rejected = sum(1 for i, r in enumerate(rows)
                   if r.label == 1 and probs[i] < rule.reject_threshold)
    assert accepted + rejected < 5, "test needs at least one inconclusive genuine pair"

    assert pooled["true_accepts"] == accepted
    assert pooled["observed_TAR"] == pytest.approx(accepted / 5)
    assert pooled["observed_FNMR"] == pytest.approx(rejected / 5)
    assert pooled["genuine_inconclusive"] == 5 - accepted - rejected
    # The bug this guards against: reporting 1 - FNMR as TAR.
    assert pooled["observed_TAR"] != pytest.approx(1.0 - pooled["observed_FNMR"])


def test_fair_comparison_tar_matches_accepted_genuine():
    from research.fair_selective_comparison import DecisionRow, evaluate_method

    rows = [
        DecisionRow("g1", "clean", 1, True, 0.9, 0.5, "m", "toy"),
        DecisionRow("g2", "clean", 1, True, 0.1, 0.5, "m", "toy"),
        DecisionRow("i1", "clean", 0, True, 0.8, 0.5, "m", "toy"),
        DecisionRow("i2", "clean", 0, True, 0.2, 0.5, "m", "toy"),
    ]
    metric = evaluate_method(rows, target_coverage=1.0, alpha=0.01)
    assert metric["true_accepts"] == 1
    assert metric["observed_TAR"] == pytest.approx(0.5)


def test_objective_maximises_tar_not_merely_minimises_fnmr():
    """The search must optimise TAR, the primary metric of this work.

    Minimising FNMR is satisfied by any rule that declines to reject, so it can
    settle on an accept threshold that admits fewer genuine pairs.  This test
    brute-forces every feasible accept threshold and asserts the returned rule
    attains the maximum achievable development TAR.
    """
    rows = [_row(i, 1 if i < 6 else 0) for i in range(12)]
    #        genuine ->                          impostor ->
    probs = [0.95, 0.80, 0.62, 0.61, 0.30, 0.05, 0.60, 0.40, 0.20, 0.10, 0.05, 0.01]
    adapter = DummyAdapter(probs)
    alpha, gamma = 0.01, 0.3

    rules = calibrate_rules(rows, adapter, alpha=alpha, coverage_levels=[gamma])
    rule = rules[str(gamma)]

    n_gen = sum(1 for r in rows if r.label == 1)
    n_imp = sum(1 for r in rows if r.label == 0)
    best_tar = 0.0
    for threshold in sorted(set(probs)):
        false_matches = sum(1 for i, r in enumerate(rows)
                            if r.label == 0 and probs[i] >= threshold)
        if false_matches / n_imp > alpha + 1e-12:
            continue
        accepted = sum(1 for i, r in enumerate(rows)
                       if r.label == 1 and probs[i] >= threshold)
        best_tar = max(best_tar, accepted / n_gen)

    assert rule.development_TAR == pytest.approx(best_tar)
    assert rule.true_accepts == pytest.approx(best_tar * n_gen)
    assert rule.development_FMR <= alpha + 1e-12
    assert rule.development_coverage >= gamma - 1e-12
    # development_TAR must be counted from accepts, never derived from FNMR.
    assert rule.development_TAR != pytest.approx(1.0 - rule.development_FNMR)
