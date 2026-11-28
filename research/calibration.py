"""Threshold calibration: global, quality-conditioned, and oracle.

Decision rule (fixed for the whole package)
-------------------------------------------
    accept as same identity  <=>  similarity_score >= threshold

Higher score means more similar. Every function here uses ``>=``.

Error rates
-----------
    FMR(t)  = accepted impostor comparisons / valid impostor comparisons
    FNMR(t) = rejected genuine comparisons  / genuine comparisons

Under the **end-to-end** failure policy a genuine comparison whose reference or
probe failed to process counts as *rejected* (it enters the FNMR numerator and
denominator). Impostor processing failures are **never** silently converted into
successful non-matches: they are excluded from the impostor denominator and
reported separately.

Leakage rules enforced here
---------------------------
* Every function in this module takes **development** trials only.
* :func:`assert_no_test_data` raises if a caller passes rows whose ``split``
  column is not ``dev``.
* Quality-bin edges are fitted from **unique development probe observations**,
  never from repeated pair rows, and are then frozen.

Nothing in this module reads a test score file.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, asdict, field
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = [
    "Trial", "CalibrationError", "assert_no_test_data",
    "fmr_at", "fnmr_at", "candidate_thresholds", "select_threshold",
    "calibrate_global", "fit_quality_bins", "assign_bin",
    "calibrate_quality_conditioned", "calibrate_oracle",
    "REJECT_ALL", "TIE_RULE",
]

# A threshold strictly above any achievable cosine score rejects everything.
# Cosine similarity of L2-normalised vectors is bounded by 1.0.
REJECT_ALL = float(np.nextafter(1.0, 2.0))

TIE_RULE = (
    "among thresholds achieving the minimum feasible FNMR, choose the HIGHEST "
    "threshold (conservative: fewer accepts, never more)"
)


class CalibrationError(RuntimeError):
    """Raised on leakage, insufficient capacity, or an infeasible constraint."""


@dataclass(frozen=True)
class Trial:
    """One comparison used for calibration or evaluation.

    ``processed`` is False when the reference or probe could not be processed.
    ``quality`` is the observable operational indicator of the **probe**.
    """

    pair_id: str
    label: int              # 1 genuine, 0 impostor
    score: float            # NaN when not processed
    condition: str
    quality: float          # NaN when not measurable
    ref_identity: str
    probe_identity: str
    processed: bool = True
    split: str = "dev"


# --------------------------------------------------------------------------- #
# leakage guard
# --------------------------------------------------------------------------- #
def assert_no_test_data(trials: Sequence[Trial], where: str = "calibration") -> None:
    """Refuse to calibrate on anything not marked ``split == 'dev'``."""
    bad = sorted({t.split for t in trials if t.split != "dev"})
    if bad:
        raise CalibrationError(
            f"LEAKAGE GUARD: {where} received trials from split(s) {bad}. "
            "Calibration may only use development data."
        )


# --------------------------------------------------------------------------- #
# error rates
# --------------------------------------------------------------------------- #
def _split_trials(trials: Sequence[Trial], end_to_end: bool):
    genuine = [t for t in trials if t.label == 1]
    impostor = [t for t in trials if t.label == 0]
    imp_ok = [t for t in impostor if t.processed and not math.isnan(t.score)]
    imp_failed = len(impostor) - len(imp_ok)
    if end_to_end:
        gen_used = genuine                      # failures count as rejected
    else:
        gen_used = [t for t in genuine if t.processed and not math.isnan(t.score)]
    return gen_used, imp_ok, imp_failed


def fmr_at(trials: Sequence[Trial], t: float) -> tuple[float, int, int]:
    """Return ``(FMR, false_matches, impostor_trials)`` at threshold *t*."""
    _, imp, _ = _split_trials(trials, end_to_end=False)
    if not imp:
        return float("nan"), 0, 0
    fm = sum(1 for x in imp if x.score >= t)
    return fm / len(imp), fm, len(imp)


def fnmr_at(trials: Sequence[Trial], t: float, *, end_to_end: bool = True
            ) -> tuple[float, int, int]:
    """Return ``(FNMR, false_non_matches, genuine_trials)`` at threshold *t*.

    With ``end_to_end=True`` an unprocessed genuine comparison counts as a
    false non-match, which is the operationally honest treatment.
    """
    gen, _, _ = _split_trials(trials, end_to_end)
    if not gen:
        return float("nan"), 0, 0
    fnm = sum(
        1 for x in gen
        if (not x.processed) or math.isnan(x.score) or x.score < t
    )
    return fnm / len(gen), fnm, len(gen)


def candidate_thresholds(trials: Sequence[Trial]) -> list[float]:
    """Every observed score, plus a reject-all threshold.

    Using observed values (not a fixed grid) guarantees the optimum on the
    development set is reachable. ``REJECT_ALL`` guarantees the FMR constraint
    is always satisfiable.
    """
    vals = {round(float(t.score), 12) for t in trials
            if t.processed and not math.isnan(t.score)}
    return sorted(vals) + [REJECT_ALL]


def select_threshold(trials: Sequence[Trial], alpha: float, *,
                     end_to_end: bool = True) -> dict[str, Any]:
    """Minimise FNMR subject to ``FMR <= alpha`` on *trials*.

    Ties on FNMR are broken by taking the **highest** threshold (conservative).
    """
    cands = candidate_thresholds(trials)
    feasible: list[tuple[float, float]] = []
    for t in cands:
        f, _, n_imp = fmr_at(trials, t)
        if n_imp == 0 or math.isnan(f):
            continue
        if f <= alpha + 1e-12:
            fn, _, _ = fnmr_at(trials, t, end_to_end=end_to_end)
            feasible.append((t, fn))

    if not feasible:
        raise CalibrationError(
            f"No threshold satisfies FMR <= {alpha} (impostor trials="
            f"{fmr_at(trials, REJECT_ALL)[2]}). REJECT_ALL should always be "
            "feasible, so this indicates zero valid impostor comparisons."
        )

    best_fnmr = min(fn for _, fn in feasible)
    # conservative tie-break: highest threshold among the minimisers
    t_star = max(t for t, fn in feasible if fn <= best_fnmr + 1e-15)

    fmr, fm, n_imp = fmr_at(trials, t_star)
    fnmr, fnm, n_gen = fnmr_at(trials, t_star, end_to_end=end_to_end)
    return {
        "alpha": alpha,
        "selected_threshold": float(t_star),
        "development_FMR": float(fmr),
        "development_FNMR": float(fnmr),
        "development_TAR": float(1.0 - fnmr) if not math.isnan(fnmr) else float("nan"),
        "genuine_trials": n_gen,
        "impostor_trials": n_imp,
        "false_matches": fm,
        "false_non_matches": fnm,
        "candidate_count": len(cands),
        "tie_rule": TIE_RULE,
        "failure_policy": ("end_to_end: unprocessed genuine counts as false non-match; "
                           "impostor failures excluded from the impostor denominator "
                           "and reported separately"
                           if end_to_end else "recognition_only: unprocessed rows excluded"),
        "reject_all_threshold": REJECT_ALL,
        "is_reject_all": bool(t_star >= REJECT_ALL),
    }


def _hash_trials(trials: Sequence[Trial]) -> str:
    h = hashlib.sha256()
    for t in sorted(trials, key=lambda x: (x.pair_id, x.condition)):
        h.update(f"{t.pair_id}|{t.condition}|{t.label}|{t.score:.12g}|{t.processed}".encode())
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Phase 4 - global
# --------------------------------------------------------------------------- #
def calibrate_global(dev_trials: Sequence[Trial], alphas: Iterable[float], *,
                     end_to_end: bool = True) -> dict[str, Any]:
    """One threshold per alpha, fitted on pooled development conditions."""
    assert_no_test_data(dev_trials, "calibrate_global")
    out: dict[str, Any] = {
        "strategy": "global",
        "pooled_conditions": sorted({t.condition for t in dev_trials}),
        "calibration_data_sha256": _hash_trials(dev_trials),
        "per_alpha": {},
    }
    for a in alphas:
        out["per_alpha"][str(a)] = select_threshold(dev_trials, a, end_to_end=end_to_end)
    return out


# --------------------------------------------------------------------------- #
# Phase 5 - quality-conditioned
# --------------------------------------------------------------------------- #
@dataclass
class QualityBins:
    """Frozen bin definition. Fitted on dev, applied unchanged to test."""

    feature: str
    edges: list[float]                 # inner edges; k bins => k-1 inner edges
    labels: list[str]
    initial_bin_count: int
    final_bin_count: int
    quantile_method: str
    initial_edges: list[float]
    merge_history: list[str] = field(default_factory=list)
    fitting_source: str = "unique development probe observations"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def assign_bin(value: float, bins: QualityBins) -> str:
    """Assign an observed quality value to a frozen bin. Never refits."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "unknown"
    idx = int(np.searchsorted(np.asarray(bins.edges, dtype=float), float(value),
                              side="right"))
    idx = max(0, min(idx, len(bins.labels) - 1))
    return bins.labels[idx]


def fit_quality_bins(dev_trials: Sequence[Trial], *, feature: str = "probe_blur_score",
                     n_bins: int = 3, alpha: float = 0.01,
                     min_impostor_per_bin: int | None = None) -> QualityBins:
    """Fit quantile bin edges on **unique development probe observations**.

    Critically, quantiles are computed over unique ``(probe_pair_id -> quality)``
    observations, not over repeated pair rows, so an image appearing in many
    pairs cannot skew the distribution.
    """
    assert_no_test_data(dev_trials, "fit_quality_bins")

    # unique probe observations, keyed by pair_id+condition to avoid row repetition
    seen: dict[tuple[str, str], float] = {}
    for t in dev_trials:
        if not math.isnan(t.quality):
            seen.setdefault((t.pair_id, t.condition), t.quality)
    vals = np.asarray(sorted(seen.values()), dtype=float)
    if vals.size == 0:
        raise CalibrationError("No usable development quality observations.")

    if min_impostor_per_bin is None:
        min_impostor_per_bin = int(math.ceil(10.0 / alpha))

    labels_for = {1: ["all"], 2: ["low", "high"], 3: ["low", "medium", "high"]}

    def _edges(k: int) -> list[float]:
        qs = [i / k for i in range(1, k)]
        e = [float(x) for x in np.quantile(vals, qs, method="linear")]
        return sorted(set(e))  # collapse duplicate quantile edges

    merge_history: list[str] = []
    initial_edges = _edges(n_bins)
    k = n_bins
    edges = initial_edges
    if len(edges) < k - 1:
        merge_history.append(
            f"duplicate quantile edges collapsed: requested {k} bins, "
            f"only {len(edges) + 1} distinct edges available"
        )
        k = len(edges) + 1

    # shrink until every bin has enough development impostor capacity
    while k > 1:
        bins = QualityBins(feature, edges, labels_for[k], n_bins, k,
                           "numpy.quantile(method='linear')", initial_edges,
                           list(merge_history))
        counts = {lab: 0 for lab in bins.labels}
        for t in dev_trials:
            if t.label == 0 and t.processed and not math.isnan(t.quality):
                counts[assign_bin(t.quality, bins)] = counts.get(
                    assign_bin(t.quality, bins), 0) + 1
        weak = [lab for lab, c in counts.items() if c < min_impostor_per_bin]
        if not weak:
            return bins
        merge_history.append(
            f"{k} bins rejected: bin(s) {weak} have < {min_impostor_per_bin} dev "
            f"impostor trials (counts={counts}); merging to {k - 1} bins"
        )
        k -= 1
        edges = _edges(k) if k > 1 else []

    raise CalibrationError(
        f"Quality-conditioned calibration UNAVAILABLE: even 2 bins cannot reach "
        f"{min_impostor_per_bin} development impostor trials per bin "
        f"(required for alpha={alpha}). Merge history: {merge_history}"
    )


def calibrate_quality_conditioned(dev_trials: Sequence[Trial], bins: QualityBins,
                                  alphas: Iterable[float], *,
                                  end_to_end: bool = True) -> dict[str, Any]:
    """One threshold per (alpha, quality bin). Never uses the condition label."""
    assert_no_test_data(dev_trials, "calibrate_quality_conditioned")
    out: dict[str, Any] = {
        "strategy": "quality_conditioned",
        "quality_feature": bins.feature,
        "quality_feature_label": (
            "observable operational image-quality indicator (NOT a FIQA score)"
        ),
        "uses_condition_label": False,
        "bins": bins.as_dict(),
        "calibration_data_sha256": _hash_trials(dev_trials),
        "per_alpha": {},
    }
    for a in alphas:
        per_bin: dict[str, Any] = {}
        for lab in bins.labels:
            sub = [t for t in dev_trials
                   if (not math.isnan(t.quality)) and assign_bin(t.quality, bins) == lab]
            try:
                per_bin[lab] = select_threshold(sub, a, end_to_end=end_to_end)
            except CalibrationError as exc:
                per_bin[lab] = {"unavailable": str(exc)}
        out["per_alpha"][str(a)] = per_bin
    return out


# --------------------------------------------------------------------------- #
# Phase 6 - oracle
# --------------------------------------------------------------------------- #
def calibrate_oracle(dev_trials: Sequence[Trial], alphas: Iterable[float], *,
                     end_to_end: bool = True) -> dict[str, Any]:
    """One threshold per true degradation condition.

    **Diagnostic upper-reference baseline only.** It consumes the ground-truth
    condition label, which a deployed system does not have. It is never
    described as a proposed method.
    """
    assert_no_test_data(dev_trials, "calibrate_oracle")
    conditions = sorted({t.condition for t in dev_trials})
    out: dict[str, Any] = {
        "strategy": "oracle",
        "status": ("DIAGNOSTIC UPPER-REFERENCE BASELINE - NOT DEPLOYABLE. "
                   "Uses the ground-truth degradation condition, which is "
                   "unavailable at inference time."),
        "uses_condition_label": True,
        "conditions": conditions,
        "calibration_data_sha256": _hash_trials(dev_trials),
        "per_alpha": {},
    }
    for a in alphas:
        per_cond: dict[str, Any] = {}
        for c in conditions:
            sub = [t for t in dev_trials if t.condition == c]
            try:
                per_cond[c] = select_threshold(sub, a, end_to_end=end_to_end)
            except CalibrationError as exc:
                per_cond[c] = {"unavailable": str(exc)}
        out["per_alpha"][str(a)] = per_cond
    return out
