"""Threshold-independent statistics, and the fairness of the matched-FMR view.

The property these tests protect is that the module can only ever *describe*.
If a future change lets it pick a threshold that a headline number depends on,
or lets the matched-FMR rows lose their diagnostic label, that is the failure
these tests are here to catch.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.calibration import Trial  # noqa: E402
from research.discriminability import (  # noqa: E402
    DISCRIMINABILITY_FIELDS,
    MATCHED_FMR_FIELDS,
    DiscriminabilityError,
    analyse_by_condition,
    d_prime,
    equal_error_rate,
    matched_fmr_comparison,
    operating_point_at_fmr,
    roc_auc,
    split_scores,
    sweep_rates,
    write_outputs,
)


def _trial(pid: str, label: int, score: float, *, condition: str = "clean",
           processed: bool = True, ref: str = "a", probe: str = "b",
           quality: float = 1.0) -> Trial:
    return Trial(pair_id=pid, label=label, score=score, condition=condition,
                 quality=quality, ref_identity=ref if label == 0 else "a",
                 probe_identity=probe if label == 0 else "a",
                 processed=processed, split="test")


# --------------------------------------------------------------------------- #
# AUC
# --------------------------------------------------------------------------- #
def test_auc_is_one_when_separation_is_perfect():
    assert roc_auc(np.array([0.8, 0.9]), np.array([0.1, 0.2])) == pytest.approx(1.0)


def test_auc_is_zero_when_the_ordering_is_inverted():
    assert roc_auc(np.array([0.1, 0.2]), np.array([0.8, 0.9])) == pytest.approx(0.0)


def test_identical_distributions_give_exactly_one_half_under_ties():
    """Every comparison is a tie, so the AUC must be 0.5 and not drift."""
    g = np.array([0.3, 0.3, 0.3])
    i = np.array([0.3, 0.3, 0.3])
    assert roc_auc(g, i) == pytest.approx(0.5)


def test_auc_matches_the_brute_force_definition_including_half_credit():
    rng = np.random.default_rng(20260727)
    g = np.round(rng.normal(0.5, 0.1, 60), 3)      # rounding forces real ties
    i = np.round(rng.normal(0.2, 0.1, 90), 3)
    wins = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in g for b in i)
    assert roc_auc(g, i) == pytest.approx(wins / (g.size * i.size))


# --------------------------------------------------------------------------- #
# EER, d', sweep
# --------------------------------------------------------------------------- #
def test_eer_is_zero_for_perfectly_separated_scores():
    out = equal_error_rate(np.array([0.7, 0.8, 0.9]), np.array([0.1, 0.2, 0.3]))
    assert out["eer"] == pytest.approx(0.0)
    assert out["eer_gap"] == pytest.approx(0.0)


def test_eer_reports_the_residual_gap_so_a_loose_crossing_is_visible():
    out = equal_error_rate(np.array([0.4, 0.6]), np.array([0.5, 0.55]))
    assert 0.0 <= out["eer"] <= 1.0
    assert out["eer_gap"] >= 0.0


def test_d_prime_has_the_documented_sign_and_scale():
    g = np.array([1.0, 1.0, 1.0, 1.0])
    i = np.array([0.0, 0.0, 0.0, 0.0])
    # zero within-group variance is undefined, not infinite
    assert math.isnan(d_prime(g, i))

    g = np.array([1.0, 2.0, 3.0])
    i = np.array([0.0, 1.0, 2.0])
    assert d_prime(g, i) == pytest.approx(1.0)


def test_sweep_rates_are_monotone_in_opposite_directions():
    rng = np.random.default_rng(7)
    g, i = rng.normal(0.6, 0.1, 200), rng.normal(0.1, 0.1, 300)
    t, fmr, fnmr = sweep_rates(g, i)
    assert np.all(np.diff(t) > 0)
    assert np.all(np.diff(fmr) <= 1e-12)        # non-increasing
    assert np.all(np.diff(fnmr) >= -1e-12)      # non-decreasing


# --------------------------------------------------------------------------- #
# operating point
# --------------------------------------------------------------------------- #
def test_operating_point_never_exceeds_the_requested_fmr():
    rng = np.random.default_rng(11)
    g, i = rng.normal(0.5, 0.15, 400), rng.normal(0.1, 0.15, 1000)
    for target in (0.2, 0.05, 0.01):
        op = operating_point_at_fmr(g, i, target)
        assert op["achieved_fmr"] <= target + 1e-12


def test_operating_point_falls_back_to_rejecting_everything():
    """An unreachable target must reject all, not silently overshoot."""
    g = np.array([0.9, 0.9])
    i = np.array([0.9, 0.9])
    op = operating_point_at_fmr(g, i, 0.0)
    assert op["achieved_fmr"] == 0.0
    assert op["tar"] == 0.0


# --------------------------------------------------------------------------- #
# extraction and failure policy
# --------------------------------------------------------------------------- #
def test_unprocessed_comparisons_are_excluded_but_counted():
    trials = [
        _trial("g1", 1, 0.9), _trial("g2", 1, float("nan"), processed=False),
        _trial("i1", 0, 0.1), _trial("i2", 0, float("nan"), processed=False),
    ]
    arrays = split_scores(trials)
    assert arrays.genuine.size == 1 and arrays.impostor.size == 1
    assert arrays.genuine_unprocessed == 1
    assert arrays.impostor_unprocessed == 1


def test_a_split_with_no_usable_scores_raises_rather_than_returning_nan():
    with pytest.raises(DiscriminabilityError):
        split_scores([_trial("g1", 1, float("nan"), processed=False)])


def test_analyse_by_condition_emits_one_row_per_condition_plus_pooled():
    trials = ([_trial(f"g{k}", 1, 0.8, condition="clean") for k in range(5)] +
              [_trial(f"i{k}", 0, 0.1, condition="clean") for k in range(5)] +
              [_trial(f"G{k}", 1, 0.6, condition="lowres") for k in range(5)] +
              [_trial(f"I{k}", 0, 0.2, condition="lowres") for k in range(5)])
    rows = analyse_by_condition(trials, 0.01)
    assert [r["condition"] for r in rows] == ["clean", "lowres", "POOLED"]
    assert all(r["evaluation_mode"] == "recognition_only" for r in rows)


# --------------------------------------------------------------------------- #
# matched-FMR comparison
# --------------------------------------------------------------------------- #
@pytest.fixture()
def mixed_trials() -> list[Trial]:
    rng = np.random.default_rng(20260815)
    out: list[Trial] = []
    for k in range(200):
        out.append(_trial(f"g{k}", 1, float(rng.normal(0.55, 0.12)),
                          quality=float(k)))
    for k in range(400):
        out.append(_trial(f"i{k}", 0, float(rng.normal(0.10, 0.12)),
                          ref=f"r{k}", probe=f"p{k}", quality=float(k)))
    return out


def test_two_strategies_land_on_the_same_achieved_fmr(mixed_trials):
    """The whole point: comparability. A constant offset must not change it."""
    rows = matched_fmr_comparison(
        mixed_trials,
        {"global": lambda t: 0.30, "shifted": lambda t: 0.55},
        fmr_target=0.01)
    pooled = {r["strategy"]: r for r in rows if r["condition"] == "POOLED"}
    assert pooled["global"]["achieved_FMR"] == pytest.approx(
        pooled["shifted"]["achieved_FMR"])
    assert pooled["global"]["FNMR_at_matched_FMR"] == pytest.approx(
        pooled["shifted"]["FNMR_at_matched_FMR"])


def test_matched_fmr_respects_the_constraint(mixed_trials):
    rows = matched_fmr_comparison(mixed_trials, {"global": lambda t: 0.3},
                                  fmr_target=0.02)
    assert all(r["achieved_FMR"] <= 0.02 + 1e-12 for r in rows)


def test_matched_fmr_reproduces_the_in_domain_operating_point(mixed_trials):
    """With one flat threshold the sweep must agree with the direct calculation."""
    arrays = split_scores(mixed_trials)
    op = operating_point_at_fmr(arrays.genuine, arrays.impostor, 0.01)
    pooled = next(r for r in matched_fmr_comparison(
        mixed_trials, {"global": lambda t: 0.0}, fmr_target=0.01,
        end_to_end=False) if r["condition"] == "POOLED")
    assert pooled["achieved_FMR"] == pytest.approx(op["achieved_fmr"])
    assert pooled["FNMR_at_matched_FMR"] == pytest.approx(op["fnmr"], abs=1e-8)


def test_every_matched_fmr_row_is_labelled_diagnostic(mixed_trials):
    """This label is the disclosure. It must not be droppable by accident."""
    rows = matched_fmr_comparison(mixed_trials, {"global": lambda t: 0.3}, 0.01)
    assert rows and all(r["diagnostic_only"] is True for r in rows)
    assert all("not a deployable" in r["note"] for r in rows)


def test_end_to_end_counts_unprocessed_genuine_as_a_false_non_match():
    trials = ([_trial(f"g{k}", 1, 0.9) for k in range(9)] +
              [_trial("gx", 1, float("nan"), processed=False)] +
              [_trial(f"i{k}", 0, 0.1, ref=f"r{k}", probe=f"p{k}")
               for k in range(100)])
    e2e = next(r for r in matched_fmr_comparison(
        trials, {"g": lambda t: 0.5}, 0.01, end_to_end=True)
        if r["condition"] == "POOLED")
    rec = next(r for r in matched_fmr_comparison(
        trials, {"g": lambda t: 0.5}, 0.01, end_to_end=False)
        if r["condition"] == "POOLED")
    assert e2e["genuine_trials"] == 10 and rec["genuine_trials"] == 9
    assert e2e["false_non_matches"] == rec["false_non_matches"] + 1


# --------------------------------------------------------------------------- #
# artefacts
# --------------------------------------------------------------------------- #
def test_write_outputs_produces_readable_artefacts_and_a_manifest(tmp_path,
                                                                  mixed_trials):
    rows = analyse_by_condition(mixed_trials, 0.01)
    matched = matched_fmr_comparison(mixed_trials, {"global": lambda t: 0.3}, 0.01)
    manifest = write_outputs(tmp_path, rows, matched, {"source_scores": "x.csv"})

    with (tmp_path / "score_discriminability.csv").open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == DISCRIMINABILITY_FIELDS
        assert list(reader)

    with (tmp_path / "matched_fmr_comparison.csv").open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == MATCHED_FMR_FIELDS

    saved = json.loads((tmp_path / "discriminability_manifest.json").read_text(
        encoding="utf-8"))
    assert saved["code_version"] == manifest["code_version"]
    assert "UPPER REFERENCE" in saved["in_domain_operating_point_status"]
    assert "not a deployable" in saved["matched_fmr_status"]


def test_manifest_records_that_matched_fmr_was_skipped(tmp_path, mixed_trials):
    rows = analyse_by_condition(mixed_trials, 0.01)
    write_outputs(tmp_path, rows, None, {})
    saved = json.loads((tmp_path / "discriminability_manifest.json").read_text(
        encoding="utf-8"))
    assert saved["matched_fmr_status"] == "not computed"
    assert not (tmp_path / "matched_fmr_comparison.csv").exists()


# --------------------------------------------------------------------------- #
# CLI wiring, including the lock relationship
# --------------------------------------------------------------------------- #
SCORE_FIELDS = ["pair_id", "split", "condition", "label", "reference_identity",
                "probe_identity", "similarity_score", "processing_success",
                "probe_blur_score"]


def _make_experiment(tmp_path: Path) -> Path:
    """A minimal but *real* locked experiment directory."""
    from research.lock import LOCKED_FILES, create_lock

    rng = np.random.default_rng(4)
    rows = []
    for k in range(120):
        rows.append({"pair_id": f"g{k}", "split": "test", "condition": "clean",
                     "label": 1, "reference_identity": f"id{k}",
                     "probe_identity": f"id{k}",
                     "similarity_score": float(rng.normal(0.6, 0.1)),
                     "processing_success": 1, "probe_blur_score": float(k)})
    for k in range(300):
        rows.append({"pair_id": f"i{k}", "split": "test", "condition": "clean",
                     "label": 0, "reference_identity": f"a{k}",
                     "probe_identity": f"b{k}",
                     "similarity_score": float(rng.normal(0.1, 0.1)),
                     "processing_success": 1, "probe_blur_score": float(k)})

    for name in ("test_scores.csv", "dev_scores.csv"):
        with (tmp_path / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=SCORE_FIELDS)
            w.writeheader()
            w.writerows(rows)

    (tmp_path / "global_thresholds.json").write_text(json.dumps(
        {"per_alpha": {"0.01": {"selected_threshold": 0.42}}}), encoding="utf-8")
    (tmp_path / "quality_conditioned_thresholds.json").write_text(json.dumps(
        {"per_alpha": {"0.01": {"low": {"selected_threshold": 0.38},
                                "medium": {"selected_threshold": 0.42},
                                "high": {"selected_threshold": 0.46}}}}),
        encoding="utf-8")
    (tmp_path / "oracle_thresholds.json").write_text(json.dumps(
        {"per_alpha": {"0.01": {"clean": {"selected_threshold": 0.44}}}}),
        encoding="utf-8")
    (tmp_path / "quality_bin_definition.json").write_text(json.dumps(
        {"feature": "probe_blur_score", "edges": [100.0, 200.0],
         "labels": ["low", "medium", "high"], "initial_bin_count": 3,
         "final_bin_count": 3, "quantile_method": "q", "initial_edges": [100.0, 200.0],
         "merge_history": []}), encoding="utf-8")

    for f in LOCKED_FILES:
        if not (tmp_path / f).exists():
            (tmp_path / f).write_text("placeholder\n", encoding="utf-8")

    create_lock(tmp_path, experiment_id="disc_test", repo_root=REPO_ROOT,
                model_path=tmp_path / "n", detector_path=tmp_path / "n",
                dataset_archive=tmp_path / "n", config={"alpha": [0.01]})
    return tmp_path


def test_cli_command_writes_both_tables_and_leaves_the_lock_intact(tmp_path):
    from research.experiment import main as experiment_main
    from research.lock import verify_lock

    d = _make_experiment(tmp_path)
    assert experiment_main(["--out-dir", str(d), "--alpha", "0.01",
                            "--experiment-id", "disc_test", "discriminability"]) == 0

    assert (d / "score_discriminability.csv").is_file()
    assert (d / "matched_fmr_comparison.csv").is_file()
    # the whole point of running after evaluate-test: nothing locked moved
    assert verify_lock(d)["verified"] is True


def test_cli_skip_flag_omits_the_diagnostic_table(tmp_path):
    from research.experiment import main as experiment_main

    d = _make_experiment(tmp_path)
    assert experiment_main(["--out-dir", str(d), "--alpha", "0.01", "--experiment-id",
                            "disc_test", "--skip-matched-fmr", "discriminability"]) == 0
    assert (d / "score_discriminability.csv").is_file()
    assert not (d / "matched_fmr_comparison.csv").exists()


def test_cli_refuses_to_run_when_the_lock_is_broken(tmp_path):
    from research.experiment import main as experiment_main
    from research.lock import LockError

    d = _make_experiment(tmp_path)
    (d / "global_thresholds.json").write_text("TAMPERED\n", encoding="utf-8")
    with pytest.raises(LockError):
        experiment_main(["--out-dir", str(d), "--alpha", "0.01",
                         "--experiment-id", "disc_test", "discriminability"])


# --------------------------------------------------------------------------- #
# reporting runner
# --------------------------------------------------------------------------- #
def test_runner_reads_the_id_from_the_lock_instead_of_being_told(tmp_path):
    """The whole reason the runner exists: a wrong --experiment-id points the
    verification at the wrong lock, and that must not be typeable."""
    from research.run_reports import resolve_experiment_id

    d = _make_experiment(tmp_path)
    assert resolve_experiment_id(d) == "disc_test"


def test_runner_says_which_stage_is_missing_when_there_is_no_lock(tmp_path):
    from research.run_reports import RunnerError, resolve_experiment_id

    with pytest.raises(RunnerError, match="evaluate-test"):
        resolve_experiment_id(tmp_path)


def test_runner_covers_exactly_the_directories_the_matrix_declares():
    from research.cross_calibration import LAYOUT
    from research.run_reports import EXPERIMENT_DIRS

    assert set(EXPERIMENT_DIRS) == {c.directory for c in LAYOUT}
    assert len(EXPERIMENT_DIRS) == len(set(EXPERIMENT_DIRS))
