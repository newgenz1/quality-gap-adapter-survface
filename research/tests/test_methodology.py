"""Leakage and correctness tests for the methodology modules.

Covers the threshold, quality-conditioned, evaluation and statistical items of
the Phase-9 checklist that are verifiable without running inference.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.calibration import (  # noqa: E402
    REJECT_ALL,
    CalibrationError,
    QualityBins,
    Trial,
    assert_no_test_data,
    assign_bin,
    calibrate_global,
    calibrate_oracle,
    calibrate_quality_conditioned,
    candidate_thresholds,
    fit_quality_bins,
    fmr_at,
    fnmr_at,
    select_threshold,
)
from research.statistics import (  # noqa: E402
    holm_correction,
    identity_bootstrap,
    mcnemar_exact,
    percentile_ci,
    weighted_rates,
)


def mk(pid, label, score, *, cond="clean", q=100.0, ref="A", probe=None,
       processed=True, split="dev"):
    return Trial(pid, label, score, cond, q, ref, probe or (ref if label == 1 else "B"),
                 processed, split)


# =========================================================================== #
# 13-15  score direction, decision rule, formulas
# =========================================================================== #
def test_13_higher_score_means_more_similar():
    """FMR must be non-increasing as the threshold rises."""
    trials = [mk(f"I{i}", 0, s) for i, s in enumerate(np.linspace(0, 1, 21))]
    prev = 1.1
    for t in np.linspace(0, 1, 11):
        f, _, _ = fmr_at(trials, t)
        assert f <= prev + 1e-12
        prev = f


def test_14_decision_uses_score_ge_threshold():
    """A score exactly equal to the threshold must be ACCEPTED."""
    trials = [mk("I0", 0, 0.5)]
    f, fm, n = fmr_at(trials, 0.5)
    assert (fm, n) == (1, 1) and f == 1.0
    f, fm, _ = fmr_at(trials, np.nextafter(0.5, 1.0))
    assert fm == 0 and f == 0.0


def test_15_fmr_fnmr_formulas_on_synthetic_example():
    trials = [
        mk("G0", 1, 0.9), mk("G1", 1, 0.8), mk("G2", 1, 0.4), mk("G3", 1, 0.3),
        mk("I0", 0, 0.6), mk("I1", 0, 0.2), mk("I2", 0, 0.1), mk("I3", 0, 0.05),
    ]
    f, fm, ni = fmr_at(trials, 0.5)
    assert (fm, ni) == (1, 4) and f == pytest.approx(0.25)
    fn, fnm, ng = fnmr_at(trials, 0.5)
    assert (fnm, ng) == (2, 4) and fn == pytest.approx(0.5)


def test_15b_end_to_end_counts_failed_genuine_as_false_non_match():
    """Requirement 30."""
    trials = [mk("G0", 1, 0.9), mk("G1", 1, float("nan"), processed=False),
              mk("I0", 0, 0.1)]
    fn_e2e, fnm_e2e, ng_e2e = fnmr_at(trials, 0.5, end_to_end=True)
    assert (fnm_e2e, ng_e2e) == (1, 2) and fn_e2e == pytest.approx(0.5)
    fn_ro, fnm_ro, ng_ro = fnmr_at(trials, 0.5, end_to_end=False)
    assert (fnm_ro, ng_ro) == (0, 1) and fn_ro == 0.0


def test_15c_impostor_failure_never_becomes_a_successful_non_match():
    trials = [mk("I0", 0, 0.9), mk("I1", 0, float("nan"), processed=False)]
    f, fm, n = fmr_at(trials, 0.5)
    assert n == 1 and fm == 1 and f == 1.0   # failed impostor excluded, not counted as pass


# =========================================================================== #
# 16-19  global calibration
# =========================================================================== #
def test_16_global_calibration_obeys_alpha_on_development():
    rng = np.random.default_rng(0)
    trials = ([mk(f"G{i}", 1, float(x)) for i, x in enumerate(rng.normal(0.7, 0.1, 200))] +
              [mk(f"I{i}", 0, float(x)) for i, x in enumerate(rng.normal(0.1, 0.1, 2000))])
    for a in (0.01, 0.05):
        r = select_threshold(trials, a)
        assert r["development_FMR"] <= a + 1e-12


def test_17_reject_all_threshold_available():
    c = candidate_thresholds([mk("I0", 0, 0.9)])
    assert REJECT_ALL in c and REJECT_ALL > 1.0
    f, fm, _ = fmr_at([mk("I0", 0, 1.0)], REJECT_ALL)
    assert fm == 0 and f == 0.0


def test_17b_alpha_zero_prefers_a_separating_threshold_over_reject_all():
    """With perfectly separable data, alpha=0 must NOT degenerate to reject-all."""
    trials = [mk("G0", 1, 0.9), mk("I0", 0, 0.8)]
    r = select_threshold(trials, 0.0)
    assert r["development_FMR"] == 0.0
    assert r["development_FNMR"] == 0.0
    assert r["selected_threshold"] == pytest.approx(0.9)
    assert not r["is_reject_all"]


def test_17c_reject_all_used_when_nothing_else_satisfies_alpha():
    """Impostor scores above every genuine score -> only reject-all is feasible."""
    trials = [mk("G0", 1, 0.4), mk("I0", 0, 0.9), mk("I1", 0, 0.95)]
    r = select_threshold(trials, 0.0)
    assert r["is_reject_all"]
    assert r["development_FMR"] == 0.0
    assert r["development_FNMR"] == 1.0


def test_18_19_tie_handling_is_deterministic_and_conservative():
    """Several thresholds give the same FNMR; the HIGHEST must win."""
    trials = [mk("G0", 1, 0.9), mk("G1", 1, 0.8),
              mk("I0", 0, 0.1), mk("I1", 0, 0.2), mk("I2", 0, 0.3)]
    a = select_threshold(trials, 0.34)
    b = select_threshold(trials, 0.34)
    assert a["selected_threshold"] == b["selected_threshold"]
    # thresholds in (0.3, 0.8] all give FNMR 0 with FMR 0 -> highest is 0.8
    assert a["selected_threshold"] == pytest.approx(0.8)
    assert a["development_FNMR"] == 0.0


def test_20_test_scores_are_never_passed_into_calibration():
    trials = [mk("G0", 1, 0.9, split="test"), mk("I0", 0, 0.1, split="dev")]
    with pytest.raises(CalibrationError, match="LEAKAGE GUARD"):
        assert_no_test_data(trials)
    with pytest.raises(CalibrationError, match="LEAKAGE GUARD"):
        calibrate_global(trials, [0.01])


# =========================================================================== #
# 21-27  quality-conditioned
# =========================================================================== #
def _qtrials(n=600, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        q = float(rng.uniform(0, 300))
        out.append(mk(f"G{i}", 1, float(rng.normal(0.7, 0.1)), q=q, ref=f"P{i % 40}"))
    for i in range(n * 6):
        q = float(rng.uniform(0, 300))
        out.append(mk(f"I{i}", 0, float(rng.normal(0.1, 0.1)), q=q,
                      ref=f"P{i % 40}", probe=f"P{(i * 7 + 3) % 40}"))
    return out


def test_21_edges_fitted_from_development_only():
    t = _qtrials()
    t[0] = Trial(t[0].pair_id, t[0].label, t[0].score, t[0].condition, t[0].quality,
                 t[0].ref_identity, t[0].probe_identity, True, "test")
    with pytest.raises(CalibrationError, match="LEAKAGE GUARD"):
        fit_quality_bins(t, alpha=0.05)


def test_22_repeated_probe_rows_do_not_duplicate_quantile_observations():
    """One probe observation repeated in many rows must count once."""
    base = [mk("P0", 0, 0.1, q=10.0, ref="A", probe="B")] * 500
    varied = [mk(f"P{i}", 0, 0.1, q=float(i), ref="A", probe="B") for i in range(1, 300)]
    bins = fit_quality_bins(base + varied, n_bins=2, alpha=0.5, min_impostor_per_bin=1)
    # with duplicates counted once, the median sits mid-range, not pinned at 10
    assert bins.edges[0] > 20.0


def test_23_test_qualities_assigned_using_saved_edges():
    bins = QualityBins("probe_blur_score", [10.0, 20.0], ["low", "medium", "high"],
                       3, 3, "q", [10.0, 20.0])
    assert assign_bin(5.0, bins) == "low"
    assert assign_bin(10.0, bins) == "medium"     # right-edge inclusive
    assert assign_bin(15.0, bins) == "medium"
    assert assign_bin(999.0, bins) == "high"
    assert assign_bin(float("nan"), bins) == "unknown"


def test_24_sparse_bins_trigger_predefined_merge_then_unavailable():
    t = _qtrials(n=20)
    bins = fit_quality_bins(t, n_bins=3, alpha=0.05, min_impostor_per_bin=50)
    assert bins.final_bin_count < 3 and bins.merge_history
    with pytest.raises(CalibrationError, match="UNAVAILABLE"):
        fit_quality_bins(t, n_bins=3, alpha=0.001)   # needs 10000 per bin


def test_25_quality_strategy_ignores_condition_label():
    """Same quality values but shuffled condition labels -> identical thresholds."""
    t = _qtrials(seed=3)
    bins = fit_quality_bins(t, alpha=0.05)
    a = calibrate_quality_conditioned(t, bins, [0.05])
    flipped = [Trial(x.pair_id, x.label, x.score,
                     "low_resolution_32px_area-linear" if i % 2 else "clean",
                     x.quality, x.ref_identity, x.probe_identity, x.processed, x.split)
               for i, x in enumerate(t)]
    b = calibrate_quality_conditioned(flipped, bins, [0.05])
    assert a["per_alpha"]["0.05"] == b["per_alpha"]["0.05"]
    assert a["uses_condition_label"] is False


def test_26_oracle_does_use_condition_label():
    t = [mk(f"G{i}", 1, 0.9, cond="clean", ref=f"P{i}") for i in range(30)]
    t += [mk(f"G2{i}", 1, 0.4, cond="low_resolution_32px_area-linear", ref=f"P{i}")
          for i in range(30)]
    t += [mk(f"I{i}", 0, 0.1, cond="clean", ref=f"P{i}", probe=f"Q{i}") for i in range(300)]
    t += [mk(f"I2{i}", 0, 0.05, cond="low_resolution_32px_area-linear",
             ref=f"P{i}", probe=f"Q{i}") for i in range(300)]
    o = calibrate_oracle(t, [0.05])
    assert o["uses_condition_label"] is True
    assert set(o["per_alpha"]["0.05"]) == {"clean", "low_resolution_32px_area-linear"}
    assert "NOT DEPLOYABLE" in o["status"]


def test_27_quality_and_oracle_thresholds_are_distinct_objects():
    t = _qtrials(seed=5)
    bins = fit_quality_bins(t, alpha=0.05)
    q = calibrate_quality_conditioned(t, bins, [0.05])
    o = calibrate_oracle(t, [0.05])
    assert q["strategy"] == "quality_conditioned" and o["strategy"] == "oracle"
    assert set(q["per_alpha"]["0.05"]) != set(o["per_alpha"]["0.05"])


# =========================================================================== #
# 29  observed FMR is reported, not forced
# =========================================================================== #
def test_29_observed_fmr_is_reported_even_when_above_alpha():
    dev = [mk(f"G{i}", 1, 0.9) for i in range(10)] + \
          [mk(f"I{i}", 0, 0.1) for i in range(100)]
    r = select_threshold(dev, 0.01)
    t = r["selected_threshold"]
    test_trials = [mk(f"TI{i}", 0, 0.95) for i in range(50)]   # adversarial test set
    observed, fm, n = fmr_at(test_trials, t)
    assert observed == 1.0 and fm == 50 and n == 50   # reported as-is, not clipped


# =========================================================================== #
# 33-38  statistics
# =========================================================================== #
def _bt():
    rng = np.random.default_rng(1)
    out = []
    ids = [f"P{i}" for i in range(30)]
    for i in range(150):
        out.append(mk(f"G{i}", 1, float(rng.normal(0.7, 0.12)),
                      q=float(rng.uniform(0, 200)), ref=ids[i % 30], split="test"))
    for i in range(900):
        a, b = ids[i % 30], ids[(i * 11 + 5) % 30]
        if a == b:
            b = ids[(i + 1) % 30]
        out.append(mk(f"I{i}", 0, float(rng.normal(0.12, 0.1)),
                      q=float(rng.uniform(0, 200)), ref=a, probe=b, split="test"))
    return out


def test_33_same_seed_reproduces_bootstrap():
    t = _bt()
    strat = {"global": lambda x: x.score >= 0.5,
             "quality_conditioned": lambda x: x.score >= (0.45 if x.quality < 100 else 0.55)}
    a = identity_bootstrap(t, strat, n_replicates=50, seed=20260727)
    b = identity_bootstrap(t, strat, n_replicates=50, seed=20260727)
    assert a.series("global_FNMR").tolist() == b.series("global_FNMR").tolist()
    c = identity_bootstrap(t, strat, n_replicates=50, seed=7)
    assert a.series("global_FNMR").tolist() != c.series("global_FNMR").tolist()


def test_34_35_paired_strategies_share_replicate_weights():
    """Two identical strategies must give exactly zero paired delta everywhere."""
    t = _bt()
    same = {"global": lambda x: x.score >= 0.5,
            "quality_conditioned": lambda x: x.score >= 0.5}
    r = identity_bootstrap(t, same, n_replicates=100, seed=20260727)
    d = r.series("delta_FNMR_quality_minus_global")
    assert d.size > 0 and np.allclose(d, 0.0)
    assert np.allclose(r.series("delta_FMR_quality_minus_global"), 0.0)


def test_35b_identity_multiplicities_applied_consistently():
    """Impostor weight must be m_i * m_j, genuine weight m_i."""
    trials = [mk("G0", 1, 0.9, ref="A"), mk("I0", 0, 0.9, ref="A", probe="B")]
    r = weighted_rates(trials, lambda t: t.score >= 0.5, {"A": 3, "B": 2})
    assert r["genuine_weight"] == 3
    assert r["impostor_weight"] == 6


def test_36_confidence_intervals_are_finite_and_ordered():
    t = _bt()
    r = identity_bootstrap(t, {"global": lambda x: x.score >= 0.5},
                           n_replicates=200, seed=20260727)
    ci = percentile_ci(r.series("global_FNMR"))
    assert math.isfinite(ci["lo"]) and math.isfinite(ci["hi"])
    assert ci["lo"] <= ci["point"] <= ci["hi"]
    assert 0.0 <= ci["lo"] and ci["hi"] <= 1.0


def test_37_degenerate_replicates_are_reported_not_dropped_silently():
    trials = [mk("G0", 1, 0.9, ref="A"), mk("G1", 1, 0.8, ref="B")]  # no impostors
    r = identity_bootstrap(trials, {"global": lambda x: x.score >= 0.5},
                           n_replicates=20, seed=1)
    assert r.n_valid == 0
    assert len(r.degenerate) == 20
    assert "impostor_weight=0" in r.degenerate[0]["reason"]


def test_38_holm_correction_on_synthetic_example():
    res = holm_correction({"a": 0.01, "b": 0.04, "c": 0.03}, alpha=0.05)
    # sorted: a=0.01(x3)=0.03, c=0.03(x2)=0.06, b=0.04(x1)=0.04 -> monotone -> 0.06
    assert res["adjusted"]["a"] == pytest.approx(0.03)
    assert res["adjusted"]["c"] == pytest.approx(0.06)
    assert res["adjusted"]["b"] == pytest.approx(0.06)
    assert res["reject"] == {"a": True, "b": False, "c": False}
    assert res["family_size"] == 3


def test_38b_holm_is_monotone_and_capped_at_one():
    res = holm_correction({f"h{i}": p for i, p in enumerate([0.5, 0.6, 0.7])})
    vals = [res["adjusted"][f"h{i}"] for i in range(3)]
    assert all(v <= 1.0 for v in vals)
    assert vals == sorted(vals)


def test_mcnemar_supplementary():
    r = mcnemar_exact(10, 2)
    assert 0.0 <= r["p_value"] <= 1.0
    assert mcnemar_exact(0, 0)["p_value"] == 1.0
    assert mcnemar_exact(5, 5)["p_value"] == pytest.approx(1.0)
    assert "does not replace" in r["note"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_37b_vectorised_bootstrap_matches_weighted_rates_exactly():
    """The fast path must be arithmetically identical to the reference loop."""
    import numpy as np
    from collections import Counter
    from research.statistics import weighted_rates

    rng = np.random.default_rng(11)
    trials = []
    for i in range(40):
        pid = f"ID{i % 9}"
        trials.append(Trial(f"g{i}", 1, float(rng.uniform(0.2, 0.9)), "clean",
                            50.0, pid, pid, i % 13 != 0, "test"))
    for i in range(60):
        a, b = f"ID{i % 9}", f"ID{(i + 4) % 9}"
        if a == b:
            continue
        trials.append(Trial(f"i{i}", 0, float(rng.uniform(0.0, 0.7)), "clean",
                            50.0, a, b, i % 11 != 0, "test"))

    strat = {"global": lambda t: t.score >= 0.5,
             "quality_conditioned": lambda t: t.score >= 0.4}

    for e2e in (True, False):
        res = identity_bootstrap(trials, strat, n_replicates=25, seed=99,
                                 end_to_end=e2e)
        # replay the identical RNG stream and use the reference implementation
        ids = sorted({t.ref_identity for t in trials} |
                     {t.probe_identity for t in trials})
        rng2 = np.random.default_rng(99)
        expected = []
        for _ in range(25):
            drawn = rng2.choice(len(ids), size=len(ids), replace=True)
            w = Counter(ids[i] for i in drawn)
            rec = {}
            skip = False
            for name, d in strat.items():
                r = weighted_rates(trials, d, w, end_to_end=e2e)
                if r["genuine_weight"] == 0 or r["impostor_weight"] == 0:
                    skip = True
                rec[f"{name}_FMR"] = r["FMR"]
                rec[f"{name}_FNMR"] = r["FNMR"]
            if not skip:
                expected.append(rec)

        assert len(res.replicates) == len(expected)
        for got, exp in zip(res.replicates, expected):
            for k in exp:
                assert got[k] == pytest.approx(exp[k], abs=1e-12), (e2e, k)
