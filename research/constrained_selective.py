"""Constrained quality-aware selective thresholding.

This is the stronger proposed method:

    maximise development TAR
    subject to development FMR <= alpha
    and development coverage >= gamma

TAR, not FNMR, is the objective on purpose.  With a third outcome
(``inconclusive``) the identity ``TAR = 1 - FNMR`` no longer holds, so
minimising FNMR rewards a rule that merely *declines to reject* rather than one
that actually accepts genuine pairs: pushing the reject threshold down removes
false non-matches without accepting anybody.  Since the primary metric of this
work is TAR at a fixed FMR budget, the search maximises development TAR and
uses FNMR only as a tie-break.

Quality-aware means the decision score is learned from frozen face-verification
scores, compact pair-embedding statistics, observable probe-quality indicators,
and interactions between quality and similarity.  It does not use test labels
or oracle condition labels.  This module only chooses the accept/reject
thresholds for a selective decision rule:

    accept        if probability_same >= accept_threshold
    reject        if probability_same <  reject_threshold
    inconclusive  otherwise

Thresholds are fitted on development rows only, then frozen for test.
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
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.calibration import Trial, assert_no_test_data  # noqa: E402
from research.metric_adapter import (  # noqa: E402
    DEFAULT_TARGETS,
    OUTPUTS,
    MetricAdapter,
    MetricAdapterError,
    MetricRow,
    fit_metric_adapter,
    load_metric_rows,
)

CODE_VERSION = "constrained_selective.py/2.0.0"
MAX_THRESHOLD_GRID = 1201

METRIC_FIELDS = [
    "method", "calibration_source", "target_dataset", "condition",
    "evaluation_mode", "metric_scope", "alpha", "target_coverage",
    "accept_threshold", "reject_threshold", "observed_FMR",
    "observed_FNMR", "observed_TAR", "coverage", "inconclusive_rate",
    "false_matches", "false_non_matches", "true_accepts",
    "genuine_inconclusive", "genuine_trials",
    "impostor_trials", "decided_genuine_trials", "decided_impostor_trials",
    "processing_failures_genuine", "processing_failures_impostor",
    "meets_alpha", "threshold_source", "note",
]

DECISION_FIELDS = [
    "target_dataset", "target_coverage", "pair_id", "condition", "label",
    "probability_same", "decision", "accept_threshold", "reject_threshold",
    "processing_success", "score",
]


class ConstrainedSelectiveError(RuntimeError):
    pass


@dataclass(frozen=True)
class ConstrainedRule:
    target_coverage: float
    accept_threshold: float
    reject_threshold: float
    development_FMR: float
    development_FNMR: float
    development_TAR: float
    development_coverage: float
    development_inconclusive_rate: float
    false_matches: int
    false_non_matches: int
    true_accepts: int
    genuine_trials: int
    impostor_trials: int
    decided_genuine_trials: int
    decided_impostor_trials: int


def _trials_for_guard(rows: Sequence[MetricRow]) -> list[Trial]:
    return [
        Trial(r.pair_id, r.label, r.score, r.condition,
              r.features.get("probe_blur_score", float("nan")),
              r.ref_identity, r.probe_identity, r.processed, r.split)
        for r in rows
    ]


def _threshold_grid(probs: np.ndarray) -> list[float]:
    vals = np.asarray(sorted({round(float(x), 12) for x in probs}), dtype=np.float64)
    if vals.size > MAX_THRESHOLD_GRID:
        qs = np.linspace(0.0, 1.0, MAX_THRESHOLD_GRID)
        vals = np.asarray(sorted({round(float(x), 12)
                                  for x in np.quantile(vals, qs, method="linear")}),
                          dtype=np.float64)
    return [float(x) for x in vals]


def _candidate_accept_thresholds(probs: np.ndarray) -> list[float]:
    return _threshold_grid(probs) + [float(np.nextafter(1.0, 2.0))]


def _candidate_reject_thresholds(probs: np.ndarray, accept_threshold: float) -> list[float]:
    vals = [float(np.nextafter(0.0, -1.0))]
    vals.extend(v for v in _threshold_grid(probs) if v <= accept_threshold)
    if accept_threshold not in vals:
        vals.append(accept_threshold)
    return sorted(vals)


def _counts(rows: Sequence[MetricRow], probs: np.ndarray, *,
            accept_threshold: float, reject_threshold: float,
            end_to_end: bool, metric_scope: str) -> dict[str, Any]:
    gen = [i for i, r in enumerate(rows) if r.label == 1]
    imp = [i for i, r in enumerate(rows) if r.label == 0]
    gen_fail = sum(1 for i in gen if not rows[i].processed)
    imp_fail = sum(1 for i in imp if not rows[i].processed)
    imp_ok = [i for i in imp if rows[i].processed and not math.isnan(float(probs[i]))]
    gen_used = gen if end_to_end else [
        i for i in gen if rows[i].processed and not math.isnan(float(probs[i]))
    ]

    def decision(i: int) -> str:
        r = rows[i]
        if not r.processed or math.isnan(float(probs[i])):
            return "reject" if metric_scope == "forced" else "inconclusive"
        p = float(probs[i])
        if p >= accept_threshold:
            return "accept"
        if p < reject_threshold:
            return "reject"
        return "inconclusive"

    decided_imp = [i for i in imp_ok if decision(i) != "inconclusive"]
    decided_gen = [i for i in gen_used if decision(i) != "inconclusive"]
    fm = sum(1 for i in imp_ok if decision(i) == "accept")
    fnm = sum(1 for i in gen_used if decision(i) == "reject")
    ta = sum(1 for i in gen_used if decision(i) == "accept")

    if metric_scope == "decided_conditional":
        fmr_denom = len(decided_imp)
        fnmr_denom = len(decided_gen)
    elif metric_scope == "operational_all":
        fmr_denom = len(imp_ok)
        fnmr_denom = len(gen_used)
    else:
        raise ConstrainedSelectiveError(f"unknown metric_scope {metric_scope!r}")

    eligible = len(imp_ok) + len(gen_used)
    decided = len(decided_imp) + len(decided_gen)
    fmr = fm / fmr_denom if fmr_denom else float("nan")
    fnmr = fnm / fnmr_denom if fnmr_denom else float("nan")
    # TAR must share FNMR's denominator.  With a third outcome the identity
    # TAR = 1 - FNMR is false: genuine pairs can also end up inconclusive.
    tar = ta / fnmr_denom if fnmr_denom else float("nan")
    coverage = decided / eligible if eligible else float("nan")
    return {
        "fmr": fmr,
        "fnmr": fnmr,
        "tar": tar,
        "coverage": coverage,
        "false_matches": fm,
        "false_non_matches": fnm,
        "true_accepts": ta,
        "genuine_inconclusive": len(gen_used) - len(decided_gen),
        "genuine_trials": len(gen_used),
        "impostor_trials": len(imp_ok),
        "decided_genuine_trials": len(decided_gen),
        "decided_impostor_trials": len(decided_imp),
        "processing_failures_genuine": gen_fail,
        "processing_failures_impostor": imp_fail,
    }


def calibrate_rules(dev_rows: Sequence[MetricRow], adapter: MetricAdapter, *,
                    alpha: float = 0.01,
                    coverage_levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
                    end_to_end: bool = True,
                    metric_scope: str = "operational_all") -> dict[str, ConstrainedRule]:
    assert_no_test_data(_trials_for_guard(dev_rows), "constrained_selective.calibrate_rules")
    probs = adapter.predict_proba(dev_rows)
    usable_probs = np.asarray([
        float(p) for r, p in zip(dev_rows, probs)
        if r.processed and not math.isnan(float(p))
    ], dtype=np.float64)
    if usable_probs.size == 0:
        raise ConstrainedSelectiveError("no usable development probabilities")

    if metric_scope != "operational_all":
        raise ConstrainedSelectiveError(
            "constrained calibration currently optimises operational_all metrics"
        )

    y = np.asarray([r.label for r in dev_rows], dtype=np.int8)
    processed = np.asarray([
        r.processed and not math.isnan(float(p))
        for r, p in zip(dev_rows, probs)
    ], dtype=bool)
    gen = y == 1
    imp_ok = (y == 0) & processed
    gen_used = gen if end_to_end else gen & processed
    eligible = imp_ok | gen_used
    n_imp = int(imp_ok.sum())
    n_gen = int(gen_used.sum())
    n_eligible = int(eligible.sum())
    if n_imp == 0 or n_gen == 0 or n_eligible == 0:
        raise ConstrainedSelectiveError("development rows must contain usable genuine and impostor trials")

    accept_thresholds = _candidate_accept_thresholds(usable_probs)
    reject_thresholds_all = _threshold_grid(usable_probs)
    reject_thresholds_all = [float(np.nextafter(0.0, -1.0)), *reject_thresholds_all]

    accept_stats: list[tuple[float, int, int, int]] = []
    for threshold in accept_thresholds:
        accept = processed & (probs >= threshold)
        accept_stats.append((
            threshold,
            int((accept & imp_ok).sum()),
            int((accept & eligible).sum()),
            int((accept & gen_used).sum()),
        ))

    reject_stats: list[tuple[float, int, int]] = []
    for threshold in reject_thresholds_all:
        reject = processed & (probs < threshold)
        reject_stats.append((
            threshold,
            int((reject & gen_used).sum()),
            int((reject & eligible).sum()),
        ))

    rules: dict[str, ConstrainedRule] = {}
    for gamma in coverage_levels:
        target_coverage = float(gamma)
        best: tuple[float, float, float, float, float, dict[str, Any]] | None = None
        for accept_threshold, accept_imp, accept_count, accept_gen in accept_stats:
            fmr = accept_imp / n_imp
            if fmr > alpha + 1e-12:
                continue
            tar = accept_gen / n_gen
            for reject_threshold, reject_gen, reject_count in reject_stats:
                if reject_threshold > accept_threshold:
                    break
                coverage = (accept_count + reject_count) / n_eligible
                if coverage + 1e-12 < target_coverage:
                    continue
                fnmr = reject_gen / n_gen
                # Primary: maximise TAR.  Ties broken by fewer false
                # non-matches, then by landing close to the coverage target.
                objective = (-tar, fnmr, abs(coverage - target_coverage),
                             -coverage, accept_threshold - reject_threshold)
                if best is None or objective < best[:5]:
                    best_accept = accept_threshold
                    best_reject = reject_threshold
                    c = {
                        "fmr": fmr,
                        "fnmr": fnmr,
                        "coverage": coverage,
                        "false_matches": accept_imp,
                        "false_non_matches": reject_gen,
                        "true_accepts": accept_gen,
                        "genuine_trials": n_gen,
                        "impostor_trials": n_imp,
                        "decided_genuine_trials": int(((processed & ((probs >= accept_threshold) | (probs < reject_threshold))) & gen_used).sum()),
                        "decided_impostor_trials": int(((processed & ((probs >= accept_threshold) | (probs < reject_threshold))) & imp_ok).sum()),
                    }
                    best = (*objective, c)

        if best is None:
            raise ConstrainedSelectiveError(
                f"no feasible thresholds for coverage>={target_coverage} and FMR<={alpha}"
            )
        c = best[5]
        rules[str(target_coverage)] = ConstrainedRule(
            target_coverage=target_coverage,
            accept_threshold=float(best_accept),
            reject_threshold=float(best_reject),
            development_FMR=float(c["fmr"]),
            development_FNMR=float(c["fnmr"]),
            development_TAR=float(c["true_accepts"] / c["genuine_trials"])
            if c["genuine_trials"] else float("nan"),
            development_coverage=float(c["coverage"]),
            development_inconclusive_rate=float(1.0 - c["coverage"]),
            false_matches=int(c["false_matches"]),
            false_non_matches=int(c["false_non_matches"]),
            true_accepts=int(c["true_accepts"]),
            genuine_trials=int(c["genuine_trials"]),
            impostor_trials=int(c["impostor_trials"]),
            decided_genuine_trials=int(c["decided_genuine_trials"]),
            decided_impostor_trials=int(c["decided_impostor_trials"]),
        )
    return rules


def _decision(row: MetricRow, prob: float, rule: ConstrainedRule) -> str:
    if not row.processed or math.isnan(prob):
        return "inconclusive"
    if prob >= rule.accept_threshold:
        return "accept"
    if prob < rule.reject_threshold:
        return "reject"
    return "inconclusive"


def evaluate_rule(rows: Sequence[MetricRow], probs: np.ndarray, rule: ConstrainedRule,
                  *, calibration_source: str, target: str, condition: str,
                  alpha: float, metric_scope: str,
                  end_to_end: bool = True) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    subset = list(rows) if condition == "POOLED" else [r for r in rows if r.condition == condition]
    prob_by_id = {id(r): float(p) for r, p in zip(rows, probs)}
    local_probs = np.asarray([prob_by_id[id(r)] for r in subset], dtype=np.float64)
    c = _counts(subset, local_probs, accept_threshold=rule.accept_threshold,
                reject_threshold=rule.reject_threshold, end_to_end=end_to_end,
                metric_scope=metric_scope)

    decisions: list[dict[str, Any]] = []
    for r in subset:
        p = prob_by_id.get(id(r), float("nan"))
        decisions.append({
            "target_dataset": target,
            "target_coverage": rule.target_coverage,
            "pair_id": r.pair_id,
            "condition": r.condition,
            "label": r.label,
            "probability_same": "" if math.isnan(p) else round(p, 8),
            "decision": _decision(r, p, rule),
            "accept_threshold": round(rule.accept_threshold, 8),
            "reject_threshold": round(rule.reject_threshold, 8),
            "processing_success": int(r.processed),
            "score": "" if math.isnan(r.score) else round(r.score, 8),
        })

    fmr = c["fmr"]
    fnmr = c["fnmr"]
    tar = c["tar"]
    coverage = c["coverage"]
    metric = {
        "method": "constrained_metric_selective",
        "calibration_source": calibration_source,
        "target_dataset": target,
        "condition": condition,
        "evaluation_mode": "end_to_end" if end_to_end else "recognition_only",
        "metric_scope": metric_scope,
        "alpha": alpha,
        "target_coverage": rule.target_coverage,
        "accept_threshold": round(rule.accept_threshold, 8),
        "reject_threshold": round(rule.reject_threshold, 8),
        "observed_FMR": round(fmr, 8) if not math.isnan(fmr) else "",
        "observed_FNMR": round(fnmr, 8) if not math.isnan(fnmr) else "",
        "observed_TAR": round(tar, 8) if not math.isnan(tar) else "",
        "coverage": round(coverage, 8) if not math.isnan(coverage) else "",
        "inconclusive_rate": round(1.0 - coverage, 8) if not math.isnan(coverage) else "",
        "false_matches": c["false_matches"],
        "false_non_matches": c["false_non_matches"],
        "true_accepts": c["true_accepts"],
        "genuine_inconclusive": c["genuine_inconclusive"],
        "genuine_trials": c["genuine_trials"],
        "impostor_trials": c["impostor_trials"],
        "decided_genuine_trials": c["decided_genuine_trials"],
        "decided_impostor_trials": c["decided_impostor_trials"],
        "processing_failures_genuine": c["processing_failures_genuine"],
        "processing_failures_impostor": c["processing_failures_impostor"],
        "meets_alpha": (not math.isnan(fmr)) and fmr <= alpha,
        "threshold_source": "constrained_selective_thresholds.json",
        "note": (
            "thresholds selected on dev by maximising TAR subject to FMR<=alpha "
            "and coverage>=target_coverage; labels are not used at test time. "
            "observed_TAR = true_accepts / (same denominator as FNMR); it is NOT "
            "1-FNMR, because genuine pairs may also be inconclusive"
        ),
    }
    return metric, decisions


def evaluate_targets(adapter: MetricAdapter, rules: dict[str, ConstrainedRule],
                     targets: dict[str, Sequence[MetricRow]], *,
                     calibration_source: str, alpha: float,
                     metric_scope: str = "operational_all",
                     end_to_end: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for label, rows in targets.items():
        probs = adapter.predict_proba(rows)
        conditions = sorted({r.condition for r in rows})
        for key in sorted(rules, key=float):
            rule = rules[key]
            for cond in [*conditions, "POOLED"]:
                m, d = evaluate_rule(
                    rows, probs, rule, calibration_source=calibration_source,
                    target=label, condition=cond, alpha=alpha,
                    metric_scope=metric_scope, end_to_end=end_to_end)
                metrics.append(m)
                if cond == "POOLED":
                    decisions.extend(d)
    return metrics, decisions


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _render_html(path: Path, metrics: Sequence[dict[str, Any]]) -> None:
    def pct(v: Any) -> str:
        if v == "" or v is None:
            return ""
        return f"{float(v) * 100:.2f}%"

    pooled = [m for m in metrics if m["condition"] == "POOLED"]
    html = [
        "<!doctype html><meta charset='utf-8'><title>Constrained Selective Method</title>",
        "<style>body{font-family:Arial,sans-serif;margin:28px;line-height:1.45;color:#13202e}"
        "table{border-collapse:collapse;width:100%;font-size:14px}"
        "th,td{border:1px solid #ccd3dc;padding:8px;text-align:left}"
        "th{background:#eaf1f8}.pass{color:#0a7a2f;font-weight:700}"
        ".fail{color:#b42318;font-weight:700}.note{color:#52606d}</style>",
        "<h1>Proposed v2: Constrained Quality-Aware Selective Thresholding</h1>",
        "<p>เลือก accept/reject thresholds บน dev เพื่อ maximise TAR ภายใต้ FMR<=alpha "
        "และ coverage>=gamma แล้วนำ thresholds ที่ freeze แล้วไปวัดบน test</p>",
        "<table><thead><tr><th>Dataset</th><th>Target coverage</th><th>Actual coverage</th>"
        "<th>FMR</th><th>FNMR</th><th>TAR (รับ genuine จริง)</th>"
        "<th>Inconclusive</th><th>คุม FMR≤1%</th></tr></thead><tbody>",
    ]
    for r in pooled:
        ok = str(r["meets_alpha"]).lower() == "true"
        html.append(
            f"<tr><td>{r['target_dataset']}</td>"
            f"<td>{pct(r['target_coverage'])}</td>"
            f"<td>{pct(r['coverage'])}</td>"
            f"<td>{pct(r['observed_FMR'])}</td>"
            f"<td>{pct(r['observed_FNMR'])}</td>"
            f"<td>{pct(r['observed_TAR'])}</td>"
            f"<td>{pct(r['inconclusive_rate'])}</td>"
            f"<td class={'pass' if ok else 'fail'}>{'ผ่าน' if ok else 'ไม่ผ่าน'}</td></tr>"
        )
    html.append("</tbody></table>")
    html.append("<p class=note>metric_scope = operational_all: FMR/FNMR/TAR คิดบน eligible trials ทั้งหมด "
                "และรายงาน inconclusive แยก · TAR = คู่ genuine ที่ถูก accept จริง หารด้วย genuine ทั้งหมด "
                "(ไม่ใช่ 1-FNMR เพราะ genuine บางคู่จบที่ inconclusive)</p>")
    path.write_text("\n".join(html), encoding="utf-8")


def run(train_dir: Path, target_dirs: Sequence[str], out_dir: Path, *,
        outputs: Path = OUTPUTS, alpha: float = 0.01,
        coverage_levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
        lr: float = 0.05, l2: float = 1e-3, max_iter: int = 1600,
        seed: int = 20260727) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = load_metric_rows(train_dir, "dev")
    adapter = fit_metric_adapter(dev, lr=lr, l2=l2, max_iter=max_iter, seed=seed)
    rules = calibrate_rules(dev, adapter, alpha=alpha,
                            coverage_levels=coverage_levels,
                            metric_scope="operational_all")
    targets = {d: load_metric_rows(outputs / d, "test") for d in target_dirs}
    metrics, decisions = evaluate_targets(
        adapter, rules, targets, calibration_source=train_dir.name,
        alpha=alpha, metric_scope="operational_all")

    _write_csv(out_dir / "constrained_selective_metrics.csv", metrics, METRIC_FIELDS)
    _write_csv(out_dir / "constrained_selective_decisions.csv", decisions, DECISION_FIELDS)
    thresholds = {
        "strategy": "constrained_quality_aware_selective_thresholding",
        "alpha": alpha,
        "coverage_levels": list(coverage_levels),
        "quality_aware_definition": (
            "The learned probability score uses frozen similarity, compact "
            "pair-embedding statistics, observable probe-quality indicators "
            "(blur, brightness, contrast, face area, detector score), and "
            "quality-score interaction terms. It does not use oracle condition "
            "labels or test labels."
        ),
        "objective": "maximise development TAR subject to development FMR<=alpha and coverage>=gamma",
        "objective_rationale": (
            "TAR is the primary metric of this work. With an inconclusive "
            "outcome TAR != 1-FNMR, so minimising FNMR would reward declining "
            "to reject rather than accepting genuine pairs."
        ),
        "metric_scope": "operational_all",
        "rules": {k: rule.__dict__ for k, rule in rules.items()},
    }
    (out_dir / "constrained_selective_thresholds.json").write_text(
        json.dumps(thresholds, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "constrained_selective_model.json").write_text(
        json.dumps(adapter.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    _render_html(out_dir / "constrained_selective_report.html", metrics)

    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "additive proposed-v2 experiment; no main artefact overwritten",
        "train_dir": str(train_dir),
        "target_dirs": list(target_dirs),
        "alpha": alpha,
        "coverage_levels": list(coverage_levels),
        "outputs": [
            "constrained_selective_model.json",
            "constrained_selective_thresholds.json",
            "constrained_selective_metrics.csv",
            "constrained_selective_decisions.csv",
            "constrained_selective_report.html",
            "constrained_selective_manifest.json",
        ],
    }
    (out_dir / "constrained_selective_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=OUTPUTS)
    parser.add_argument("--train-dir", type=Path, default=OUTPUTS / "survface_calib")
    parser.add_argument("--out-dir", type=Path,
                        default=OUTPUTS / "constrained_selective_survcalib")
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    parser.add_argument("--coverage-levels", default="0.2,0.4,0.6,0.8")
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--max-iter", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=20260727)
    args = parser.parse_args(argv)
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    coverage_levels = [float(x.strip()) for x in args.coverage_levels.split(",") if x.strip()]
    manifest = run(args.train_dir, targets, args.out_dir, outputs=args.outputs,
                   alpha=args.alpha, coverage_levels=coverage_levels,
                   lr=args.lr, l2=args.l2, max_iter=args.max_iter,
                   seed=args.seed)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
