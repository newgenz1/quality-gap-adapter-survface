"""Phase 12 - threshold-independent discriminability and matched-FMR comparison.

Why this module exists, and why it is *not* inside :mod:`research.evaluate`
--------------------------------------------------------------------------
``evaluate.py`` answers one question: *given a threshold that was frozen on the
development set, what happens on the test set?* Every number it writes is tied
to one operating point.

Two questions cannot be answered that way.

**1. Is a bad result caused by the threshold, or by the embedding?**
    A cross-domain FMR of 45% is consistent with two very different worlds: the
    threshold is simply in the wrong place (recalibration would fix it), or the
    genuine and impostor score distributions overlap so badly that *no*
    threshold works. AUC, EER and d' separate those cases because none of them
    depends on where the threshold sits.

**2. Are two threshold strategies actually being compared fairly?**
    ``global`` and ``quality_conditioned`` do not land on the same test FMR, so
    comparing their FNMR directly compares two different operating points. The
    honest comparison holds FMR fixed and reads off FNMR. See
    :func:`matched_fmr_comparison`.

Both are reporting tools, not calibration tools. Nothing here selects a
threshold that is later used to produce a headline result, and nothing here
writes into the locked calibration artefacts.

Disclosure required when reporting
----------------------------------
:func:`matched_fmr_comparison` reads the **test** impostor scores in order to
place every strategy at the same test FMR. That is a legitimate and standard
way to compare operating characteristics, but it is *not* a deployable
procedure - a fielded system cannot know its test FMR in advance. Every row it
writes carries ``diagnostic_only=True`` and the manifest repeats the reason, in
the same spirit as the oracle strategy elsewhere in this package.

Definitions used here
---------------------
Consistent with :mod:`research.calibration`: accept iff ``score >= threshold``.

* ``AUC``  - probability that a random genuine comparison scores above a random
  impostor comparison, ties counted as one half. Computed from mid-ranks
  (Mann-Whitney U), so it is exact under ties rather than approximate.
* ``EER``  - the threshold sweep point where FMR and FNMR are closest; reported
  as their mean, together with the achieved gap so a reader can see how tight
  the crossing is.
* ``d'``   - ``(mean_g - mean_i) / sqrt((var_g + var_i) / 2)``. A shape summary
  only: cosine scores are not Gaussian, so d' is reported as descriptive and is
  never used to derive an operating point.

Failure policy matches the rest of the package: an unprocessed comparison can
never be an acceptance. Threshold-independent statistics are computed on
processed comparisons only (an unprocessed pair has no score to rank), which is
the ``recognition_only`` view; the count that was excluded is reported next to
every figure so the exclusion is visible rather than silent.

Usage::

    python -m research.discriminability --scores research/outputs/main_experiment/test_scores.csv
    python -m research.experiment --out-dir <dir> --alpha 0.01 discriminability
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.calibration import Trial  # noqa: E402

CODE_VERSION = "discriminability.py/1.0.0"

DISCRIMINABILITY_FIELDS = [
    "condition", "genuine_trials", "impostor_trials",
    "genuine_unprocessed", "impostor_unprocessed",
    "auc", "eer", "eer_threshold", "eer_gap", "d_prime",
    "genuine_mean", "genuine_sd", "impostor_mean", "impostor_sd",
    "tar_at_fmr_target", "threshold_at_fmr_target", "achieved_fmr_at_target",
    "fmr_target", "evaluation_mode",
]

MATCHED_FMR_FIELDS = [
    "strategy", "condition", "fmr_target",
    "threshold_offset", "achieved_FMR", "FNMR_at_matched_FMR",
    "TAR_at_matched_FMR", "false_matches", "false_non_matches",
    "genuine_trials", "impostor_trials", "evaluation_mode",
    "diagnostic_only", "note",
]

MATCHED_FMR_NOTE = (
    "Operating point placed using TEST impostor scores so that every strategy "
    "is read at the same FMR. Diagnostic comparison only - not a deployable "
    "calibration procedure and not a substitute for the frozen-threshold "
    "results in test_metrics.csv."
)

__all__ = [
    "DiscriminabilityError", "ScoreArrays", "split_scores",
    "roc_auc", "equal_error_rate", "d_prime", "operating_point_at_fmr",
    "describe", "analyse_by_condition", "matched_fmr_comparison", "sweep_rates",
    "DISCRIMINABILITY_FIELDS", "MATCHED_FMR_FIELDS", "MATCHED_FMR_NOTE",
]


class DiscriminabilityError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ScoreArrays:
    """Processed genuine/impostor scores plus the counts that were excluded."""

    genuine: np.ndarray
    impostor: np.ndarray
    genuine_unprocessed: int
    impostor_unprocessed: int

    def __post_init__(self) -> None:
        if self.genuine.size == 0 or self.impostor.size == 0:
            raise DiscriminabilityError(
                "threshold-independent statistics need at least one processed "
                f"genuine and one processed impostor comparison; got "
                f"{self.genuine.size} genuine and {self.impostor.size} impostor"
            )


def split_scores(trials: Sequence[Trial]) -> ScoreArrays:
    """Split trials into processed genuine and impostor score arrays."""
    gen: list[float] = []
    imp: list[float] = []
    gen_bad = imp_bad = 0
    for t in trials:
        ok = t.processed and not math.isnan(t.score)
        target, = (gen,) if t.label == 1 else (imp,)
        if ok:
            target.append(float(t.score))
        elif t.label == 1:
            gen_bad += 1
        else:
            imp_bad += 1
    return ScoreArrays(np.asarray(gen, dtype=float), np.asarray(imp, dtype=float),
                       gen_bad, imp_bad)


# --------------------------------------------------------------------------- #
# threshold-independent statistics
# --------------------------------------------------------------------------- #
def _mid_ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), ties sharing their mean rank.

    Written out rather than imported from SciPy: this package deliberately
    depends on NumPy only, and the tie handling is the whole point - cosine
    scores rounded to float32 produce exact ties often enough to matter.
    """
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    ranks = np.empty(values.size, dtype=float)

    start = 0
    for stop in range(1, values.size + 1):
        if stop == values.size or ordered[stop] != ordered[start]:
            ranks[order[start:stop]] = (start + stop + 1) / 2.0
            start = stop
    return ranks


def roc_auc(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """Mann-Whitney AUC. Ties contribute one half, exactly."""
    n_g, n_i = genuine.size, impostor.size
    if n_g == 0 or n_i == 0:
        return float("nan")
    ranks = _mid_ranks(np.concatenate([genuine, impostor]))
    rank_sum_genuine = float(ranks[:n_g].sum())
    return (rank_sum_genuine - n_g * (n_g + 1) / 2.0) / (n_g * n_i)


def sweep_rates(genuine: np.ndarray, impostor: np.ndarray
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FMR and FNMR at every candidate threshold, vectorised.

    Candidates are the observed scores themselves, matching
    :func:`research.calibration.candidate_thresholds`, so the sweep can reach
    the same operating points the calibrator can.
    """
    g = np.sort(genuine)
    i = np.sort(impostor)
    t = np.unique(np.concatenate([g, i]))
    # accept iff score >= t  =>  FMR(t) = P(impostor >= t)
    fmr = 1.0 - np.searchsorted(i, t, side="left") / i.size
    fnmr = np.searchsorted(g, t, side="left") / g.size
    return t, fmr, fnmr


def equal_error_rate(genuine: np.ndarray, impostor: np.ndarray
                     ) -> dict[str, float]:
    """EER over the exact candidate sweep.

    Returns the mean of FMR and FNMR at the closest crossing, the threshold
    there, and the residual gap ``|FMR - FNMR|`` so a reader can judge how well
    defined the crossing is on this sample size.
    """
    t, fmr, fnmr = sweep_rates(genuine, impostor)
    k = int(np.argmin(np.abs(fmr - fnmr)))
    return {
        "eer": float((fmr[k] + fnmr[k]) / 2.0),
        "eer_threshold": float(t[k]),
        "eer_gap": float(abs(fmr[k] - fnmr[k])),
    }


def d_prime(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """Descriptive separation index. Not a basis for any operating point."""
    if genuine.size < 2 or impostor.size < 2:
        return float("nan")
    pooled = (genuine.var(ddof=1) + impostor.var(ddof=1)) / 2.0
    if pooled <= 0.0:
        return float("nan")
    return float((genuine.mean() - impostor.mean()) / math.sqrt(pooled))


def operating_point_at_fmr(genuine: np.ndarray, impostor: np.ndarray,
                           target: float) -> dict[str, float]:
    """Best achievable TAR subject to ``FMR <= target`` on *these* scores.

    This is the in-domain reference point: it answers "if the threshold were
    chosen perfectly for this dataset, how well could the system do?" It is
    therefore an upper reference, not a result - it is fitted and measured on
    the same scores.
    """
    t, fmr, fnmr = sweep_rates(genuine, impostor)
    feasible = np.flatnonzero(fmr <= target + 1e-12)
    if feasible.size == 0:
        # Rejecting everything always satisfies the constraint; report it as
        # such rather than pretending the target is unreachable.
        return {"threshold": float("inf"), "achieved_fmr": 0.0,
                "fnmr": 1.0, "tar": 0.0}
    k = int(feasible[np.argmin(fnmr[feasible])])
    return {"threshold": float(t[k]), "achieved_fmr": float(fmr[k]),
            "fnmr": float(fnmr[k]), "tar": float(1.0 - fnmr[k])}


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def describe(arrays: ScoreArrays, condition: str, fmr_target: float
             ) -> dict[str, Any]:
    """One row of ``score_discriminability.csv``."""
    g, i = arrays.genuine, arrays.impostor
    op = operating_point_at_fmr(g, i, fmr_target)
    return {
        "condition": condition,
        "genuine_trials": int(g.size),
        "impostor_trials": int(i.size),
        "genuine_unprocessed": arrays.genuine_unprocessed,
        "impostor_unprocessed": arrays.impostor_unprocessed,
        "auc": round(roc_auc(g, i), 6),
        **{k: round(v, 6) for k, v in equal_error_rate(g, i).items()},
        "d_prime": round(d_prime(g, i), 6),
        "genuine_mean": round(float(g.mean()), 6),
        "genuine_sd": round(float(g.std(ddof=1)), 6) if g.size > 1 else "",
        "impostor_mean": round(float(i.mean()), 6),
        "impostor_sd": round(float(i.std(ddof=1)), 6) if i.size > 1 else "",
        "tar_at_fmr_target": round(op["tar"], 6),
        "threshold_at_fmr_target": round(op["threshold"], 8)
                                   if math.isfinite(op["threshold"]) else "",
        "achieved_fmr_at_target": round(op["achieved_fmr"], 8),
        "fmr_target": fmr_target,
        "evaluation_mode": "recognition_only",
    }


def analyse_by_condition(trials: Sequence[Trial], fmr_target: float = 0.01
                         ) -> list[dict[str, Any]]:
    """One row per condition plus a POOLED row, mirroring ``test_metrics.csv``."""
    conditions = sorted({t.condition for t in trials})
    rows: list[dict[str, Any]] = []
    for cond in [*conditions, "POOLED"]:
        subset = trials if cond == "POOLED" else [t for t in trials
                                                  if t.condition == cond]
        try:
            rows.append(describe(split_scores(subset), cond, fmr_target))
        except DiscriminabilityError as exc:
            rows.append({"condition": cond, "auc": "", "eer": "",
                         "d_prime": "", "evaluation_mode": "recognition_only",
                         "fmr_target": fmr_target,
                         "genuine_trials": sum(1 for t in subset if t.label == 1),
                         "impostor_trials": sum(1 for t in subset if t.label == 0),
                         "note": str(exc)})
    return rows


# --------------------------------------------------------------------------- #
# matched-FMR comparison
# --------------------------------------------------------------------------- #
def matched_fmr_comparison(trials: Sequence[Trial],
                           threshold_of: dict[str, Callable[[Trial], float]],
                           fmr_target: float = 0.01, *,
                           end_to_end: bool = True) -> list[dict[str, Any]]:
    """FNMR of every strategy read at the *same* achieved test FMR.

    A per-strategy scalar offset is added to every threshold that strategy
    would use, and the offset is swept until the achieved test FMR is as high
    as it can be without exceeding *fmr_target*. Because the offset is a single
    scalar, the strategy's internal structure is preserved: a
    quality-conditioned rule keeps the *relative* spacing between its bin
    thresholds and is simply slid as a whole.

    The comparison is therefore "same FMR, whose FNMR is lower", which is the
    question ``delta_FNMR`` in the bootstrap summary is often mistaken for.

    Diagnostic only - see the module docstring.
    """
    rows: list[dict[str, Any]] = []
    conditions = sorted({t.condition for t in trials})

    for name, fn in threshold_of.items():
        for cond in [*conditions, "POOLED"]:
            subset = trials if cond == "POOLED" else [t for t in trials
                                                      if t.condition == cond]
            gen = [t for t in subset if t.label == 1]
            imp = [t for t in subset if t.label == 0]
            imp_ok = [t for t in imp if t.processed and not math.isnan(t.score)]
            gen_ok = [t for t in gen if t.processed and not math.isnan(t.score)]
            if not imp_ok or not gen_ok:
                continue

            # margin = score - threshold this strategy would apply to the trial
            imp_margin = np.sort(np.asarray(
                [t.score - fn(t) for t in imp_ok], dtype=float))
            gen_margin = np.asarray([t.score - fn(t) for t in gen_ok], dtype=float)

            # accept iff margin >= offset; sweep offsets over observed margins
            cands = np.unique(np.concatenate([imp_margin, gen_margin]))
            fmr = 1.0 - np.searchsorted(imp_margin, cands, side="left") / imp_margin.size
            feasible = np.flatnonzero(fmr <= fmr_target + 1e-12)

            if feasible.size == 0:
                offset, achieved, fm = float("inf"), 0.0, 0
                accepted_gen = 0
            else:
                # among feasible offsets take the lowest: most accepts allowed
                k = int(feasible[np.argmin(cands[feasible])])
                offset, achieved = float(cands[k]), float(fmr[k])
                fm = int((imp_margin >= offset).sum())
                accepted_gen = int((gen_margin >= offset).sum())

            gen_used = len(gen) if end_to_end else len(gen_ok)
            fnm = gen_used - accepted_gen
            rows.append({
                "strategy": name,
                "condition": cond,
                "fmr_target": fmr_target,
                "threshold_offset": round(offset, 8) if math.isfinite(offset) else "",
                "achieved_FMR": round(achieved, 8),
                "FNMR_at_matched_FMR": round(fnm / gen_used, 8) if gen_used else "",
                "TAR_at_matched_FMR": round(1.0 - fnm / gen_used, 8) if gen_used else "",
                "false_matches": fm,
                "false_non_matches": fnm,
                "genuine_trials": gen_used,
                "impostor_trials": len(imp_ok),
                "evaluation_mode": "end_to_end" if end_to_end else "recognition_only",
                "diagnostic_only": True,
                "note": MATCHED_FMR_NOTE,
            })
    return rows


# --------------------------------------------------------------------------- #
# artefact writing
# --------------------------------------------------------------------------- #
def write_outputs(out_dir: Path, discriminability: list[dict[str, Any]],
                  matched: list[dict[str, Any]] | None,
                  extra: dict[str, Any]) -> dict[str, Any]:
    """Write the CSVs and the manifest. Never touches locked artefacts."""
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "score_discriminability.csv").open(
            "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=DISCRIMINABILITY_FIELDS,
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(discriminability)

    written = ["score_discriminability.csv", "discriminability_manifest.json"]
    if matched:
        with (out_dir / "matched_fmr_comparison.csv").open(
                "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=MATCHED_FMR_FIELDS,
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(matched)
        written.insert(1, "matched_fmr_comparison.csv")

    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "auc_method": "Mann-Whitney U from mid-ranks; ties contribute one half",
        "eer_method": ("exact sweep over observed scores; reported as the mean "
                       "of FMR and FNMR at the closest crossing, with the "
                       "residual gap"),
        "d_prime_status": ("DESCRIPTIVE ONLY - cosine scores are not Gaussian; "
                           "d' is never used to derive an operating point"),
        "failure_policy": ("threshold-independent statistics use processed "
                           "comparisons only (recognition_only); the excluded "
                           "counts are reported in every row"),
        "in_domain_operating_point_status": (
            "tar_at_fmr_target is fitted and measured on the same scores. It is "
            "an in-domain UPPER REFERENCE, not a result, and must never be "
            "reported as achieved performance of a calibrated system."),
        "matched_fmr_status": MATCHED_FMR_NOTE if matched else "not computed",
        **extra,
        "outputs": written,
    }
    (out_dir / "discriminability_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    """Threshold-free half of the analysis; needs a score file and nothing else.

    The matched-FMR half needs the frozen thresholds and therefore lives behind
    ``python -m research.experiment ... discriminability``, which verifies the
    experiment lock first.
    """
    from research.evaluate import load_trials

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", type=Path, required=True,
                    help="path to a *_scores.csv produced by research.features")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="directory for the artefacts (default: alongside --scores)")
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--fmr-target", type=float, default=0.01)
    ap.add_argument("--quality-column", default="probe_blur_score")
    args = ap.parse_args(argv)

    out_dir = args.out_dir or args.scores.parent
    trials = load_trials(args.scores, args.split, args.quality_column)
    rows = analyse_by_condition(trials, args.fmr_target)
    manifest = write_outputs(out_dir, rows, None, {
        "source_scores": args.scores.name,
        "split": args.split,
        "matched_fmr_status": ("not computed - run via research.experiment to "
                               "include it, which verifies the experiment lock"),
    })
    print(json.dumps({"out_dir": str(out_dir), "rows": len(rows),
                      "outputs": manifest["outputs"],
                      "pooled": next((r for r in rows
                                      if r["condition"] == "POOLED"), None)},
                     indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
