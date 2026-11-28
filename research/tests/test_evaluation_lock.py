"""Phase-9 items 28, 31, 32 plus experiment-lock behaviour."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.calibration import QualityBins, Trial  # noqa: E402
from research.evaluate import (  # noqa: E402
    DECISION_FIELDS,
    METRIC_FIELDS,
    build_strategies,
    evaluate_all,
    load_trials,
    write_outputs,
)
from research.lock import LOCKED_FILES, LockError, create_lock, verify_lock  # noqa: E402


BINS = QualityBins("probe_blur_score", [50.0, 150.0], ["low", "medium", "high"],
                   3, 3, "quantile", [50.0, 150.0])

GLOBAL = {"per_alpha": {"0.01": {"selected_threshold": 0.50}}}
QUALITY = {"per_alpha": {"0.01": {"low": {"selected_threshold": 0.30},
                                  "medium": {"selected_threshold": 0.45},
                                  "high": {"selected_threshold": 0.60}}}}
ORACLE = {"per_alpha": {"0.01": {"clean": {"selected_threshold": 0.62},
                                 "low_resolution_32px_area-linear":
                                     {"selected_threshold": 0.28}}}}


def mk(pid, label, score, cond="clean", q=100.0, ref="A", probe=None, ok=True):
    return Trial(pid, label, score, cond, q, ref,
                 probe or (ref if label == 1 else "B"), ok, "test")


def _trials():
    return [
        mk("p1", 1, 0.70, "clean", q=200.0),                       # high bin
        mk("p2", 1, 0.40, "clean", q=100.0),                       # medium bin
        mk("p3", 1, float("nan"), "clean", q=10.0, ok=False),      # genuine failure
        mk("p4", 0, 0.55, "clean", q=200.0, ref="A", probe="C"),
        mk("p5", 0, 0.20, "low_resolution_32px_area-linear", q=10.0, ref="D", probe="E"),
        mk("p6", 0, float("nan"), "clean", q=10.0, ref="F", probe="G", ok=False),
    ]


# =========================================================================== #
# 28  threshold files are immutable during test evaluation
# =========================================================================== #
def _make_locked_experiment(tmp_path: Path) -> None:
    for f in LOCKED_FILES:
        (tmp_path / f).write_text("placeholder\n", encoding="utf-8")
    create_lock(tmp_path, experiment_id="exp1", repo_root=REPO_ROOT,
                model_path=tmp_path / "nope", detector_path=tmp_path / "nope",
                dataset_archive=tmp_path / "nope", config={"alpha": [0.01]})


def test_28_lock_detects_a_changed_threshold_file(tmp_path):
    _make_locked_experiment(tmp_path)
    assert verify_lock(tmp_path)["verified"] is True

    (tmp_path / "global_thresholds.json").write_text("TAMPERED\n", encoding="utf-8")
    with pytest.raises(LockError) as exc:
        verify_lock(tmp_path)
    msg = str(exc.value)
    assert "EXPERIMENT LOCK VIOLATED" in msg
    assert "global_thresholds.json" in msg
    assert "NEW experiment id" in msg


def test_28_extra_benchmark_manifest_can_be_locked(tmp_path):
    for f in LOCKED_FILES:
        (tmp_path / f).write_text("placeholder\n", encoding="utf-8")
    (tmp_path / "xqlfw_manifest.json").write_text('{"benchmark":"xqlfw"}\n',
                                                   encoding="utf-8")

    lock = create_lock(tmp_path, experiment_id="xqlfw_v1", repo_root=REPO_ROOT,
                       model_path=tmp_path / "n", detector_path=tmp_path / "n",
                       dataset_archive=tmp_path / "n", config={},
                       extra_locked_files=["xqlfw_manifest.json"])

    assert "xqlfw_manifest.json" in lock["locked_files"]
    assert verify_lock(tmp_path)["files_verified"] == len(LOCKED_FILES) + 1


def test_28b_lock_detects_a_deleted_artefact(tmp_path):
    _make_locked_experiment(tmp_path)
    (tmp_path / "quality_bin_definition.json").unlink()
    with pytest.raises(LockError, match="missing files"):
        verify_lock(tmp_path)


def test_28c_relocking_requires_an_explicit_flag(tmp_path):
    _make_locked_experiment(tmp_path)
    with pytest.raises(LockError, match="already locked"):
        create_lock(tmp_path, experiment_id="exp1", repo_root=REPO_ROOT,
                    model_path=tmp_path / "n", detector_path=tmp_path / "n",
                    dataset_archive=tmp_path / "n", config={})
    create_lock(tmp_path, experiment_id="exp2", repo_root=REPO_ROOT,
                model_path=tmp_path / "n", detector_path=tmp_path / "n",
                dataset_archive=tmp_path / "n", config={}, overwrite=True)
    assert verify_lock(tmp_path)["experiment_id"] == "exp2"


def test_28d_cannot_lock_before_calibration_exists(tmp_path):
    with pytest.raises(LockError, match="do not exist yet"):
        create_lock(tmp_path, experiment_id="x", repo_root=REPO_ROOT,
                    model_path=tmp_path / "n", detector_path=tmp_path / "n",
                    dataset_archive=tmp_path / "n", config={})


def test_28e_missing_lock_blocks_evaluation(tmp_path):
    with pytest.raises(LockError, match="No experiment_lock.json"):
        verify_lock(tmp_path)


def test_28f_wrong_experiment_id_is_rejected(tmp_path):
    _make_locked_experiment(tmp_path)
    with pytest.raises(LockError, match="Lock is for experiment"):
        verify_lock(tmp_path, allow_experiment_id="other")


def test_28g_evaluation_does_not_mutate_threshold_objects():
    import copy

    g, q, o = copy.deepcopy(GLOBAL), copy.deepcopy(QUALITY), copy.deepcopy(ORACLE)
    S = {"0.01": build_strategies("0.01", g, q, BINS, o)}
    evaluate_all(_trials(), S, BINS)
    assert g == GLOBAL and q == QUALITY and o == ORACLE


# =========================================================================== #
# 31  recognition-only and end-to-end are separate
# =========================================================================== #
def test_31_recognition_only_and_end_to_end_are_reported_separately():
    S = {"0.01": build_strategies("0.01", GLOBAL, QUALITY, BINS, ORACLE)}
    metrics, _ = evaluate_all(_trials(), S, BINS)
    modes = {m["evaluation_mode"] for m in metrics}
    assert modes == {"recognition_only", "end_to_end"}

    g_ro = next(m for m in metrics if m["strategy"] == "global"
                and m["condition"] == "POOLED" and m["evaluation_mode"] == "recognition_only")
    g_e2e = next(m for m in metrics if m["strategy"] == "global"
                 and m["condition"] == "POOLED" and m["evaluation_mode"] == "end_to_end")
    # one genuine failure -> end-to-end has one more genuine trial and one more FNM
    assert g_e2e["genuine_trials"] == g_ro["genuine_trials"] + 1
    assert g_e2e["false_non_matches"] == g_ro["false_non_matches"] + 1
    assert g_e2e["observed_FNMR"] > g_ro["observed_FNMR"]
    assert g_e2e["processing_failures_genuine"] == 1


def test_31b_impostor_failure_excluded_from_denominator_and_reported():
    S = {"0.01": build_strategies("0.01", GLOBAL, QUALITY, BINS, ORACLE)}
    metrics, _ = evaluate_all(_trials(), S, BINS)
    m = next(x for x in metrics if x["strategy"] == "global"
             and x["condition"] == "POOLED" and x["evaluation_mode"] == "end_to_end")
    assert m["impostor_trials"] == 2                 # p4, p5 - p6 excluded
    assert m["processing_failures_impostor"] == 1    # but reported


def test_31c_per_condition_and_pooled_are_all_present():
    S = {"0.01": build_strategies("0.01", GLOBAL, QUALITY, BINS, ORACLE)}
    metrics, _ = evaluate_all(_trials(), S, BINS)
    conds = {m["condition"] for m in metrics}
    assert "POOLED" in conds
    assert "clean" in conds and "low_resolution_32px_area-linear" in conds


def test_29_observed_test_fmr_reported_even_when_above_alpha():
    """Adversarial test set: every impostor scores high."""
    trials = [mk(f"i{i}", 0, 0.99, ref=f"R{i}", probe=f"P{i}") for i in range(20)]
    trials += [mk("g0", 1, 0.9)]
    S = {"0.01": build_strategies("0.01", GLOBAL, QUALITY, BINS, ORACLE)}
    metrics, _ = evaluate_all(trials, S, BINS)
    m = next(x for x in metrics if x["strategy"] == "global"
             and x["condition"] == "POOLED" and x["evaluation_mode"] == "end_to_end")
    assert m["observed_FMR"] == 1.0                  # reported as measured
    assert m["meets_alpha_on_test"] is False         # not silently claimed


# =========================================================================== #
# 32  every decision row is traceable
# =========================================================================== #
def test_32_every_decision_row_is_traceable_to_pair_and_thresholds():
    trials = _trials()
    S = {"0.01": build_strategies("0.01", GLOBAL, QUALITY, BINS, ORACLE)}
    _, decisions = evaluate_all(trials, S, BINS)

    assert len(decisions) == len(trials)
    assert {d["pair_id"] for d in decisions} == {t.pair_id for t in trials}
    for d in decisions:
        assert set(DECISION_FIELDS) == set(d)
        assert d["global_threshold"] != ""
        assert d["quality_threshold"] != ""
        assert d["oracle_threshold"] != ""
        assert d["quality_bin"] in {"low", "medium", "high", "unknown"}
        assert d["global_decision"] in (0, 1)
        if not d["processing_success"]:
            assert d["failure_policy_applied"]        # policy is stated, not implied


def test_32b_quality_strategy_uses_the_bin_threshold_not_the_global_one():
    """p1 sits in the high bin (0.60) and scores 0.70 -> accepted by both."""
    S = build_strategies("0.01", GLOBAL, QUALITY, BINS, ORACLE)
    t_high = mk("x", 1, 0.55, q=200.0)      # high bin threshold 0.60 -> reject
    t_low = mk("y", 1, 0.55, q=10.0)        # low bin threshold 0.30 -> accept
    assert S["quality_conditioned"].decide(t_high) is False
    assert S["quality_conditioned"].decide(t_low) is True
    assert S["global"].decide(t_high) is True and S["global"].decide(t_low) is True


def test_32c_oracle_uses_the_condition_label_and_quality_does_not():
    S = build_strategies("0.01", GLOBAL, QUALITY, BINS, ORACLE)
    a = mk("a", 1, 0.30, "clean", q=10.0)
    b = mk("b", 1, 0.30, "low_resolution_32px_area-linear", q=10.0)
    # same quality -> quality strategy must decide identically
    assert S["quality_conditioned"].decide(a) == S["quality_conditioned"].decide(b)
    # different condition -> oracle may differ (0.62 vs 0.28)
    assert S["oracle"].decide(a) is False and S["oracle"].decide(b) is True


def test_unprocessed_rows_are_never_accepted_by_any_strategy():
    S = build_strategies("0.01", GLOBAL, QUALITY, BINS, ORACLE)
    bad = mk("z", 1, float("nan"), ok=False)
    assert not any(s.decide(bad) for s in S.values())


def test_write_outputs_produces_all_three_artefacts(tmp_path):
    S = {"0.01": build_strategies("0.01", GLOBAL, QUALITY, BINS, ORACLE)}
    metrics, decisions = evaluate_all(_trials(), S, BINS)
    m = write_outputs(tmp_path, metrics, decisions,
                      {"experiment_id": "exp1", "verified": True}, {})
    for f in ("test_metrics.csv", "test_decisions.csv", "evaluation_manifest.json"):
        assert (tmp_path / f).is_file()
    with (tmp_path / "test_metrics.csv").open(encoding="utf-8") as fh:
        assert list(next(csv.DictReader(fh))) == METRIC_FIELDS
    assert "exceeds alpha" in m["reporting_policy"]
    assert "NOT deployable" in m["oracle_status"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
