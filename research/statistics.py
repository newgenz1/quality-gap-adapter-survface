"""Identity-aware paired bootstrap and multiple-comparison correction.

Why an identity-aware bootstrap
-------------------------------
Comparison trials are **not** independent: one identity contributes many
genuine pairs, and every impostor pair couples two identities. Resampling
*pairs* would understate the variance badly. This module resamples
**identities** with replacement and propagates the multiplicities:

* a genuine pair of identity *i* gets weight ``m_i``
* an impostor pair between *i* and *j* gets weight ``m_i * m_j``

All threshold strategies are evaluated **inside the same replicate** with the
**same weights**, so the paired differences are genuinely paired.

Scope
-----
Weighted FMR/FNMR, percentile confidence intervals, paired deltas, Holm
correction and an optional McNemar test. No ROC AUC, so no DeLong.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from research.calibration import Trial

__all__ = [
    "weighted_rates", "identity_bootstrap", "percentile_ci",
    "holm_correction", "mcnemar_exact",
]


# --------------------------------------------------------------------------- #
def weighted_rates(trials: Sequence[Trial], decide: Callable[[Trial], bool],
                   weights: dict[str, int], *, end_to_end: bool = True
                   ) -> dict[str, float]:
    """Weighted FMR/FNMR under identity multiplicities *weights*.

    ``decide(trial)`` returns True when the strategy accepts the comparison.
    A genuine trial that did not process is counted as rejected under
    ``end_to_end``; impostor failures are excluded from the impostor
    denominator and counted separately.
    """
    gen_w = gen_bad = 0.0
    imp_w = imp_bad = 0.0
    imp_failed_w = 0.0

    for t in trials:
        wi = weights.get(t.ref_identity, 0)
        wj = weights.get(t.probe_identity, 0)
        if t.label == 1:
            w = wi  # both sides are the same identity
            if w == 0:
                continue
            processed = t.processed and not math.isnan(t.score)
            if not processed:
                if end_to_end:
                    gen_w += w
                    gen_bad += w
                continue
            gen_w += w
            if not decide(t):
                gen_bad += w
        else:
            w = wi * wj
            if w == 0:
                continue
            if (not t.processed) or math.isnan(t.score):
                imp_failed_w += w
                continue
            imp_w += w
            if decide(t):
                imp_bad += w

    return {
        "FMR": (imp_bad / imp_w) if imp_w else float("nan"),
        "FNMR": (gen_bad / gen_w) if gen_w else float("nan"),
        "genuine_weight": gen_w,
        "impostor_weight": imp_w,
        "impostor_failed_weight": imp_failed_w,
    }


# --------------------------------------------------------------------------- #
@dataclass
class BootstrapResult:
    replicates: list[dict[str, float]]
    degenerate: list[dict[str, Any]]
    n_requested: int
    n_valid: int
    seed: int

    def series(self, key: str) -> np.ndarray:
        return np.asarray([r[key] for r in self.replicates if not math.isnan(r.get(key, float("nan")))])


def identity_bootstrap(trials: Sequence[Trial],
                       strategies: dict[str, Callable[[Trial], bool]],
                       *, n_replicates: int = 1000, seed: int = 20260727,
                       end_to_end: bool = True) -> BootstrapResult:
    """Paired identity-level bootstrap over *strategies*.

    Every strategy sees the **same** replicate weights, so ``delta`` series are
    correctly paired. Degenerate replicates (zero genuine or zero impostor
    weight) are recorded, never dropped silently.

    Implementation note
    -------------------
    ``decide(trial)`` is a fixed function of the trial: it does not depend on
    the replicate weights. Each strategy's accept/reject vector is therefore
    evaluated **once**, and each replicate only re-weights it. This is
    arithmetically identical to calling :func:`weighted_rates` per replicate
    (asserted in the test suite) but does not re-run the decision rule millions
    of times. The RNG stream is unchanged, so results stay reproducible.
    """
    identities = sorted({t.ref_identity for t in trials} |
                        {t.probe_identity for t in trials})
    if len(identities) < 2:
        raise ValueError("identity bootstrap needs at least 2 identities")

    index = {name: i for i, name in enumerate(identities)}
    n_id = len(identities)

    ref_i = np.fromiter((index[t.ref_identity] for t in trials), dtype=np.intp,
                        count=len(trials))
    prb_i = np.fromiter((index[t.probe_identity] for t in trials), dtype=np.intp,
                        count=len(trials))
    is_gen = np.fromiter((t.label == 1 for t in trials), dtype=bool, count=len(trials))
    ok = np.fromiter((t.processed and not math.isnan(t.score) for t in trials),
                     dtype=bool, count=len(trials))

    # accept vector per strategy; an unprocessed trial is never an acceptance
    accept = {name: np.fromiter((bool(decide(t)) if o else False
                                 for t, o in zip(trials, ok)),
                                dtype=bool, count=len(trials))
              for name, decide in strategies.items()}

    gen_all = is_gen                      # genuine, processed or not
    gen_ok = is_gen & ok
    gen_bad_fixed = is_gen & ~ok          # genuine failures (end-to-end only)
    imp_ok = (~is_gen) & ok

    rng = np.random.default_rng(seed)
    reps: list[dict[str, float]] = []
    degenerate: list[dict[str, Any]] = []
    last_name = list(strategies)[-1]

    for b in range(n_replicates):
        drawn = rng.choice(n_id, size=n_id, replace=True)
        m = np.bincount(drawn, minlength=n_id).astype(np.float64)

        w_gen = m[ref_i]                  # genuine: one identity on both sides
        w_imp = w_gen * m[prb_i]          # impostor: product of the two

        gen_sel = gen_all if end_to_end else gen_ok
        gen_w = float(w_gen[gen_sel].sum())
        imp_w = float(w_imp[imp_ok].sum())

        if gen_w == 0.0 or imp_w == 0.0:
            degenerate.append({
                "replicate": b,
                "reason": (f"{last_name}: genuine_weight={gen_w}, "
                           f"impostor_weight={imp_w}"),
            })
            continue

        rec: dict[str, float] = {}
        for name in strategies:
            acc = accept[name]
            # false non-match: genuine, processed, rejected  (+ failures if e2e)
            gen_bad = float(w_gen[gen_ok & ~acc].sum())
            if end_to_end:
                gen_bad += float(w_gen[gen_bad_fixed].sum())
            imp_bad = float(w_imp[imp_ok & acc].sum())
            rec[f"{name}_FMR"] = imp_bad / imp_w
            rec[f"{name}_FNMR"] = gen_bad / gen_w

        names = list(strategies)
        if "quality_conditioned" in names and "global" in names:
            rec["delta_FNMR_quality_minus_global"] = (
                rec["quality_conditioned_FNMR"] - rec["global_FNMR"])
            rec["delta_FMR_quality_minus_global"] = (
                rec["quality_conditioned_FMR"] - rec["global_FMR"])
        reps.append(rec)

    return BootstrapResult(reps, degenerate, n_replicates, len(reps), seed)


def percentile_ci(values: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Percentile confidence interval with finite-bound guarantees."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"n": 0, "point": float("nan"), "lo": float("nan"), "hi": float("nan")}
    a = (1.0 - level) / 2.0
    return {
        "n": int(v.size),
        "point": float(np.mean(v)),
        "median": float(np.median(v)),
        "lo": float(np.quantile(v, a)),
        "hi": float(np.quantile(v, 1.0 - a)),
        "level": level,
    }


# --------------------------------------------------------------------------- #
def holm_correction(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, Any]:
    """Holm-Bonferroni step-down correction.

    Adjusted p-values are made monotone non-decreasing in rank order, which is
    the standard presentation.
    """
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * p)
        running = max(running, val)  # enforce monotonicity
        adjusted[k] = running
    return {
        "method": "holm",
        "family_size": m,
        "alpha": alpha,
        "raw": dict(pvalues),
        "adjusted": adjusted,
        "reject": {k: bool(v <= alpha) for k, v in adjusted.items()},
    }


def mcnemar_exact(b: int, c: int) -> dict[str, Any]:
    """Exact two-sided McNemar test on discordant counts *b* and *c*.

    Supplementary only. It compares paired binary decisions and does **not**
    replace the FMR/FNMR confidence intervals.
    """
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n_discordant": 0, "p_value": 1.0,
                "note": "no discordant pairs"}
    k = min(b, c)
    # two-sided exact binomial with p = 0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return {
        "b": b, "c": c, "n_discordant": n,
        "p_value": float(min(1.0, 2.0 * tail)),
        "test": "exact binomial (two-sided), p=0.5",
        "note": "supplementary; does not replace FMR/FNMR confidence intervals",
    }
