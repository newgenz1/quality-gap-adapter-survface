"""Phase 7 - evaluation on the untouched test set.

Runs only after :mod:`research.lock` verifies that every calibration artefact is
byte-identical to what was frozen. Thresholds are read from disk and applied
**unchanged**; nothing here can modify them.

Reported for every strategy and alpha
-------------------------------------
observed test FMR / FNMR / TAR, false-match and false-non-match counts, genuine
and impostor trial counts, processing failures, **recognition-only and
end-to-end separately**, and **per-condition plus pooled**.

The observed test FMR is reported exactly as measured, including when it exceeds
alpha. A method is never described as meeting alpha on the strength of its
development result.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from research.calibration import QualityBins, Trial, assign_bin, fmr_at, fnmr_at

CODE_VERSION = "evaluate.py/1.0.0"

DECISION_FIELDS = [
    "pair_id", "condition", "label", "score", "quality_value", "quality_bin",
    "global_threshold", "global_decision",
    "quality_threshold", "quality_decision",
    "oracle_threshold", "oracle_decision",
    "processing_success", "failure_policy_applied",
]

METRIC_FIELDS = [
    "strategy", "alpha", "condition", "evaluation_mode",
    "observed_FMR", "observed_FNMR", "observed_TAR",
    "false_matches", "false_non_matches",
    "genuine_trials", "impostor_trials",
    "processing_failures_genuine", "processing_failures_impostor",
    "meets_alpha_on_test", "threshold_source",
]

__all__ = ["EvaluationError", "load_trials", "evaluate_all", "DECISION_FIELDS",
           "METRIC_FIELDS"]


class EvaluationError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
def load_trials(scores_csv: Path, split: str,
                quality_column: str = "probe_blur_score") -> list[Trial]:
    """Read a score file into :class:`Trial` objects."""
    if not scores_csv.is_file():
        raise EvaluationError(f"{scores_csv} not found")
    out: list[Trial] = []
    with scores_csv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ok = r["processing_success"] == "1"
            def _f(v: str) -> float:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return float("nan")
            out.append(Trial(
                pair_id=r["pair_id"], label=int(r["label"]),
                score=_f(r["similarity_score"]) if ok else float("nan"),
                condition=r["condition"], quality=_f(r.get(quality_column, "")),
                ref_identity=r["reference_identity"],
                probe_identity=r["probe_identity"],
                processed=ok, split=split,
            ))
    return out


# --------------------------------------------------------------------------- #
@dataclass
class Strategy:
    """A frozen decision rule loaded from disk."""

    name: str
    threshold_of: Callable[[Trial], float]
    source: str

    def decide(self, t: Trial) -> bool:
        if not t.processed or math.isnan(t.score):
            return False                      # cannot accept what did not process
        return t.score >= self.threshold_of(t)


def build_strategies(alpha: str, global_json: dict[str, Any],
                     quality_json: dict[str, Any], bins: QualityBins,
                     oracle_json: dict[str, Any]) -> dict[str, Strategy]:
    """Turn the saved threshold files into callable, frozen strategies."""
    g = global_json["per_alpha"][alpha]["selected_threshold"]

    qmap = {}
    for lab, rec in quality_json["per_alpha"][alpha].items():
        qmap[lab] = rec.get("selected_threshold", float("inf"))

    omap = {}
    for cond, rec in oracle_json["per_alpha"][alpha].items():
        omap[cond] = rec.get("selected_threshold", float("inf"))

    def q_of(t: Trial) -> float:
        # observable quality only - the condition label is NOT consulted
        return qmap.get(assign_bin(t.quality, bins), g)   # documented fallback: global

    return {
        "global": Strategy("global", lambda t: g, "global_thresholds.json"),
        "quality_conditioned": Strategy("quality_conditioned", q_of,
                                        "quality_conditioned_thresholds.json"),
        "oracle": Strategy("oracle", lambda t: omap.get(t.condition, g),
                           "oracle_thresholds.json (DIAGNOSTIC, NOT DEPLOYABLE)"),
    }


# --------------------------------------------------------------------------- #
def _metrics(trials: list[Trial], strat: Strategy, alpha: float, condition: str,
             end_to_end: bool) -> dict[str, Any]:
    """Compute observed rates for one (strategy, condition, mode) cell."""
    gen = [t for t in trials if t.label == 1]
    imp = [t for t in trials if t.label == 0]
    gen_fail = sum(1 for t in gen if not t.processed)
    imp_fail = sum(1 for t in imp if not t.processed)

    # FMR: impostor failures are excluded from the denominator, never counted as
    # a successful non-match.
    imp_ok = [t for t in imp if t.processed and not math.isnan(t.score)]
    fm = sum(1 for t in imp_ok if strat.decide(t))
    fmr = (fm / len(imp_ok)) if imp_ok else float("nan")

    gen_used = gen if end_to_end else [t for t in gen if t.processed]
    fnm = sum(1 for t in gen_used if not strat.decide(t))
    fnmr = (fnm / len(gen_used)) if gen_used else float("nan")

    return {
        "strategy": strat.name, "alpha": alpha, "condition": condition,
        "evaluation_mode": "end_to_end" if end_to_end else "recognition_only",
        "observed_FMR": round(fmr, 8) if not math.isnan(fmr) else "",
        "observed_FNMR": round(fnmr, 8) if not math.isnan(fnmr) else "",
        "observed_TAR": round(1.0 - fnmr, 8) if not math.isnan(fnmr) else "",
        "false_matches": fm, "false_non_matches": fnm,
        "genuine_trials": len(gen_used), "impostor_trials": len(imp_ok),
        "processing_failures_genuine": gen_fail,
        "processing_failures_impostor": imp_fail,
        # reported honestly; a development guarantee is NOT a test guarantee
        "meets_alpha_on_test": (not math.isnan(fmr)) and fmr <= alpha,
        "threshold_source": strat.source,
    }


def evaluate_all(test_trials: list[Trial], strategies_by_alpha: dict[str, dict[str, Strategy]],
                 bins: QualityBins) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(metric_rows, decision_rows)``."""
    conditions = sorted({t.condition for t in test_trials})
    metrics: list[dict[str, Any]] = []

    for alpha_s, strategies in strategies_by_alpha.items():
        alpha = float(alpha_s)
        for strat in strategies.values():
            for cond in [*conditions, "POOLED"]:
                subset = test_trials if cond == "POOLED" else \
                    [t for t in test_trials if t.condition == cond]
                for e2e in (False, True):
                    metrics.append(_metrics(subset, strat, alpha, cond, e2e))

    # decision rows use the first alpha (the primary target)
    primary = sorted(strategies_by_alpha, key=float)[0]
    S = strategies_by_alpha[primary]
    decisions: list[dict[str, Any]] = []
    for t in test_trials:
        gt = S["global"].threshold_of(t)
        qt = S["quality_conditioned"].threshold_of(t)
        ot = S["oracle"].threshold_of(t)
        decisions.append({
            "pair_id": t.pair_id, "condition": t.condition, "label": t.label,
            "score": "" if math.isnan(t.score) else round(t.score, 8),
            "quality_value": "" if math.isnan(t.quality) else round(t.quality, 6),
            "quality_bin": assign_bin(t.quality, bins),
            "global_threshold": round(gt, 8),
            "global_decision": int(S["global"].decide(t)),
            "quality_threshold": round(qt, 8),
            "quality_decision": int(S["quality_conditioned"].decide(t)),
            "oracle_threshold": round(ot, 8),
            "oracle_decision": int(S["oracle"].decide(t)),
            "processing_success": int(t.processed),
            "failure_policy_applied": (
                "" if t.processed else
                ("genuine failure -> counted as false non-match in end_to_end; "
                 "excluded in recognition_only" if t.label == 1 else
                 "impostor failure -> excluded from impostor denominator, "
                 "reported separately")),
        })
    return metrics, decisions


def write_outputs(out_dir: Path, metrics: list[dict[str, Any]],
                  decisions: list[dict[str, Any]], lock_info: dict[str, Any],
                  extra: dict[str, Any]) -> dict[str, Any]:
    with (out_dir / "test_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=METRIC_FIELDS)
        w.writeheader()
        w.writerows(metrics)
    with (out_dir / "test_decisions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=DECISION_FIELDS)
        w.writeheader()
        w.writerows(decisions)

    manifest = {
        "code_version": CODE_VERSION,
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "lock_verification": lock_info,
        "strategies_evaluated": sorted({m["strategy"] for m in metrics}),
        "alphas": sorted({m["alpha"] for m in metrics}),
        "conditions": sorted({m["condition"] for m in metrics}),
        "evaluation_modes": ["recognition_only", "end_to_end"],
        "metric_rows": len(metrics),
        "decision_rows": len(decisions),
        "reporting_policy": (
            "Observed test FMR is reported exactly as measured, including when it "
            "exceeds alpha. 'meets_alpha_on_test' is a measurement, not a claim. "
            "No threshold was modified during evaluation. All strategies are "
            "preserved; none was selected using test data."
        ),
        "oracle_status": ("DIAGNOSTIC UPPER-REFERENCE BASELINE - uses the true "
                          "degradation condition and is NOT deployable"),
        **extra,
        "outputs": ["test_metrics.csv", "test_decisions.csv",
                    "evaluation_manifest.json"],
    }
    (out_dir / "evaluation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
