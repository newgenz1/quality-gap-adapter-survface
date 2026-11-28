"""Fair coverage-controlled comparison for selective face verification.

Baseline strategies normally make a forced decision for every processed pair,
while ``metric_selective`` may abstain.  This report gives every method the
same abstention mechanism for a fair diagnostic comparison: keep only the most
confident comparisons at each target coverage, where confidence is the absolute
margin from that method's frozen threshold.

No labels are used for selecting the retained pairs.  Labels are used only
afterward to measure FMR/FNMR.

Calibration source matters.  ``baseline_dirs`` chooses which directory each
target's baseline decisions are read from.  The default reads the target's own
experiment directory, whose frozen thresholds come from the LFW development
split; comparing those against an adapter trained on SurvFace development data
confounds *method* with *calibration source*.  ``SURVCALIB_BASELINES`` maps each
target onto the matching SurvFace-calibrated run so the baselines and the
proposed method share one calibration source.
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

CODE_VERSION = "fair_selective_comparison.py/1.1.0"

# Which denominator the thesis reports as its primary result.
#
# operational_all  - FMR/FNMR/TAR over every eligible comparison, with
#                    inconclusive reported separately.  Chosen as PRIMARY:
#                    the pass criterion of this work is a security constraint
#                    (FMR <= alpha), and the operationally meaningful question
#                    is "of all impostor attempts the system sees, what
#                    fraction are accepted?".  An abstention is not an accept,
#                    so it belongs in the denominator.  These rates are also
#                    comparable across methods with different coverage, and
#                    they never flatter an abstaining method.
# decided_conditional - the selective-classification convention (risk measured
#                    on the accepted subset).  Reported in the appendix only:
#                    it is not comparable across methods whose coverage
#                    differs, and it can report an alarming FMR for a method
#                    that is in fact abstaining safely.
PRIMARY_METRIC_SCOPE = "operational_all"
APPENDIX_METRIC_SCOPE = "decided_conditional"
OUTPUTS = REPO_ROOT / "research" / "outputs"
DEFAULT_TARGETS = (
    "main_experiment",
    "xqlfw_experiment",
    "survface_experiment",
)
DEFAULT_METHODS = ("global", "quality_conditioned", "oracle", "metric_adapter")

# Baselines calibrated on the same development data as the proposed adapter
# (research/outputs/survface_calib), so the comparison isolates the method.
SURVCALIB_BASELINES = {
    "main_experiment": "lfw_survcalib",
    "xqlfw_experiment": "xqlfw_survcalib",
    "survface_experiment": "survface_survcalib",
}

FIELDS = [
    "method", "target_dataset", "baseline_dir", "target_coverage",
    "actual_coverage",
    "evaluation_mode", "metric_scope", "selection_rule", "alpha", "observed_FMR",
    "observed_FNMR", "observed_TAR", "inconclusive_rate", "false_matches",
    "false_non_matches", "true_accepts", "genuine_trials", "impostor_trials",
    "scope_role",
    "decided_genuine_trials", "decided_impostor_trials",
    "processing_failures_genuine", "processing_failures_impostor",
    "meets_alpha_on_decided", "note",
]


class FairComparisonError(RuntimeError):
    pass


@dataclass(frozen=True)
class DecisionRow:
    pair_id: str
    condition: str
    label: int
    processed: bool
    score: float
    threshold: float
    method: str
    target_dataset: str

    @property
    def margin(self) -> float:
        if not self.processed or math.isnan(self.score) or math.isnan(self.threshold):
            return float("nan")
        return abs(self.score - self.threshold)

    @property
    def accepted(self) -> bool:
        return self.processed and not math.isnan(self.score) and self.score >= self.threshold


def _float(v: str | None) -> float:
    if v is None or v == "":
        return float("nan")
    try:
        return float(v)
    except ValueError:
        return float("nan")


def load_baseline_rows(target_dir: Path, target_dataset: str,
                       methods: Sequence[str] = ("global", "quality_conditioned", "oracle")
                       ) -> list[DecisionRow]:
    path = target_dir / "test_decisions.csv"
    if not path.is_file():
        raise FairComparisonError(f"{path} not found")
    threshold_columns = {
        "global": "global_threshold",
        "quality_conditioned": "quality_threshold",
        "oracle": "oracle_threshold",
    }
    rows: list[DecisionRow] = []
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            for method in methods:
                rows.append(DecisionRow(
                    pair_id=r["pair_id"],
                    condition=r.get("condition", "unknown"),
                    label=int(r["label"]),
                    processed=r.get("processing_success") == "1",
                    score=_float(r.get("score")),
                    threshold=_float(r.get(threshold_columns[method])),
                    method=method,
                    target_dataset=target_dataset,
                ))
    return rows


def load_metric_adapter_rows(decisions_csv: Path, target_dataset: str) -> list[DecisionRow]:
    if not decisions_csv.is_file():
        raise FairComparisonError(f"{decisions_csv} not found")
    rows: list[DecisionRow] = []
    with decisions_csv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("target_dataset") != target_dataset:
                continue
            if r.get("method") != "metric_adapter":
                continue
            rows.append(DecisionRow(
                pair_id=r["pair_id"],
                condition=r.get("condition", "unknown"),
                label=int(r["label"]),
                processed=r.get("processing_success") == "1",
                score=_float(r.get("probability_same")),
                threshold=_float(r.get("calibration_threshold")),
                method="proposed_metric_adapter",
                target_dataset=target_dataset,
            ))
    if not rows:
        raise FairComparisonError(
            f"no metric_adapter rows for {target_dataset} in {decisions_csv}"
        )
    return rows


def _selected_pair_ids(rows: Sequence[DecisionRow], target_coverage: float,
                       end_to_end: bool) -> set[str]:
    genuine = [r for r in rows if r.label == 1]
    impostor_ok = [r for r in rows if r.label == 0 and r.processed]
    eligible_count = len(genuine if end_to_end else [r for r in genuine if r.processed])
    eligible_count += len(impostor_ok)
    if eligible_count == 0:
        return set()
    if target_coverage >= 1.0:
        return {r.pair_id for r in rows if r.processed}

    candidates = [r for r in rows if r.processed and not math.isnan(r.margin)]
    keep_n = int(math.ceil(max(0.0, min(1.0, target_coverage)) * eligible_count))
    keep_n = max(0, min(keep_n, len(candidates)))
    ordered = sorted(candidates, key=lambda r: (-r.margin, r.pair_id))
    return {r.pair_id for r in ordered[:keep_n]}


def evaluate_method(rows: Sequence[DecisionRow], *, target_coverage: float,
                    alpha: float = 0.01, end_to_end: bool = True,
                    metric_scope: str = "decided_conditional",
                    baseline_dir: str = "") -> dict[str, Any]:
    if not rows:
        raise FairComparisonError("cannot evaluate empty rows")
    selected = _selected_pair_ids(rows, target_coverage, end_to_end)
    method = rows[0].method
    target = rows[0].target_dataset

    genuine = [r for r in rows if r.label == 1]
    impostor = [r for r in rows if r.label == 0]
    gen_fail = sum(1 for r in genuine if not r.processed)
    imp_fail = sum(1 for r in impostor if not r.processed)
    imp_ok = [r for r in impostor if r.processed]
    gen_used = genuine if end_to_end else [r for r in genuine if r.processed]

    def decided(r: DecisionRow) -> bool:
        if target_coverage >= 1.0:
            return r.processed
        return r.pair_id in selected

    def accepted(r: DecisionRow) -> bool:
        return decided(r) and r.accepted

    decided_imp = [r for r in imp_ok if decided(r)]
    decided_gen = [r for r in gen_used if decided(r)]
    decided_gen_denom = len(decided_gen)
    if target_coverage >= 1.0 and end_to_end:
        decided_gen_denom += gen_fail
    fm = sum(1 for r in imp_ok if accepted(r))
    fnm = sum(1 for r in gen_used if decided(r) and not accepted(r))
    ta = sum(1 for r in gen_used if accepted(r))
    if target_coverage >= 1.0 and end_to_end:
        fnm += sum(1 for r in gen_used if not r.processed)

    if metric_scope == "decided_conditional":
        fmr = fm / len(decided_imp) if decided_imp else float("nan")
        fnmr = fnm / decided_gen_denom if decided_gen_denom else float("nan")
        tar = ta / decided_gen_denom if decided_gen_denom else float("nan")
        scope_note = "FMR/FNMR/TAR denominators are decided comparisons only"
    elif metric_scope == "operational_all":
        fmr = fm / len(imp_ok) if imp_ok else float("nan")
        fnmr = fnm / len(gen_used) if gen_used else float("nan")
        tar = ta / len(gen_used) if gen_used else float("nan")
        scope_note = "FMR/FNMR/TAR denominators are all eligible comparisons; inconclusive rows are reported separately"
    else:
        raise FairComparisonError(f"unknown metric_scope {metric_scope!r}")
    eligible = len(imp_ok) + len(gen_used)
    decided_count = len(decided_imp) + len(decided_gen)
    if target_coverage >= 1.0 and end_to_end:
        decided_count += gen_fail
    coverage = decided_count / eligible if eligible else float("nan")
    return {
        "method": method,
        "target_dataset": target,
        "baseline_dir": baseline_dir,
        "target_coverage": round(target_coverage, 4),
        "actual_coverage": round(coverage, 8) if not math.isnan(coverage) else "",
        "evaluation_mode": "end_to_end" if end_to_end else "recognition_only",
        "metric_scope": metric_scope,
        "scope_role": ("primary" if metric_scope == PRIMARY_METRIC_SCOPE
                       else "appendix"),
        "selection_rule": "top absolute margin from each method's frozen threshold; labels not used for selection",
        "alpha": alpha,
        "observed_FMR": round(fmr, 8) if not math.isnan(fmr) else "",
        "observed_FNMR": round(fnmr, 8) if not math.isnan(fnmr) else "",
        "observed_TAR": round(tar, 8) if not math.isnan(tar) else "",
        "inconclusive_rate": round(1.0 - coverage, 8) if not math.isnan(coverage) else "",
        "false_matches": fm,
        "false_non_matches": fnm,
        "true_accepts": ta,
        "genuine_trials": len(gen_used),
        "impostor_trials": len(imp_ok),
        "decided_genuine_trials": decided_gen_denom,
        "decided_impostor_trials": len(decided_imp),
        "processing_failures_genuine": gen_fail,
        "processing_failures_impostor": imp_fail,
        "meets_alpha_on_decided": (not math.isnan(fmr)) and fmr <= alpha,
        "note": (
            "fair selective diagnostic; all methods get the same abstention budget; "
            f"{scope_note}; TAR is accepted genuine over that same denominator, not 1-FNMR"
        ),
    }


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _render_html(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    def pct(v: Any) -> str:
        if v == "" or v is None:
            return ""
        return f"{float(v) * 100:.2f}%"

    html = [
        "<!doctype html><meta charset='utf-8'><title>Fair Selective Comparison</title>",
        "<style>body{font-family:Arial,sans-serif;margin:28px;line-height:1.45;color:#13202e}"
        "table{border-collapse:collapse;width:100%;font-size:14px;margin-top:12px}"
        "th,td{border:1px solid #ccd3dc;padding:8px;text-align:left}"
        "th{background:#eaf1f8}.pass{color:#0a7a2f;font-weight:700}"
        ".fail{color:#b42318;font-weight:700}.note{color:#52606d}</style>",
        "<h1>Fair Coverage-Controlled Selective Comparison</h1>",
        "<p>ทุก method ถูกให้สิทธิ์งดตัดสินใจที่ coverage เดียวกัน โดยเลือกคู่ที่ margin "
        "ห่างจาก threshold มากที่สุดของ method นั้นเอง และไม่ใช้ label ตอนเลือกคู่</p>",
    ]
    for target in sorted({r["target_dataset"] for r in rows}):
        html.append(f"<h2>{target}</h2>")
        html.append("<table><thead><tr><th>Method</th><th>Calibration source</th>"
                    "<th>Target coverage</th>"
                    "<th>Scope</th><th>Actual coverage</th><th>FMR</th><th>FNMR</th>"
                    "<th>TAR (รับ genuine จริง)</th>"
                    "<th>Inconclusive</th><th>คุม FMR≤1%</th></tr></thead><tbody>")
        for r in [x for x in rows if x["target_dataset"] == target]:
            ok = str(r["meets_alpha_on_decided"]).lower() == "true"
            html.append(
                f"<tr><td>{r['method']}</td>"
                f"<td>{r['baseline_dir']}</td>"
                f"<td>{pct(r['target_coverage'])}</td>"
                f"<td>{r['metric_scope']}</td>"
                f"<td>{pct(r['actual_coverage'])}</td>"
                f"<td>{pct(r['observed_FMR'])}</td>"
                f"<td>{pct(r['observed_FNMR'])}</td>"
                f"<td>{pct(r['observed_TAR'])}</td>"
                f"<td>{pct(r['inconclusive_rate'])}</td>"
                f"<td class={'pass' if ok else 'fail'}>{'ผ่าน' if ok else 'ไม่ผ่าน'}</td></tr>"
            )
        html.append("</tbody></table>")
    html.append(f"<p class=note><b>Primary scope ของงานนี้คือ {PRIMARY_METRIC_SCOPE}</b> "
                f"ส่วน {APPENDIX_METRIC_SCOPE} เก็บไว้เป็น appendix เพราะเทียบข้าม method "
                "ที่ coverage ต่างกันไม่ได้ · "
                "TAR = คู่ genuine ที่ถูก accept จริง หารด้วย denominator เดียวกับ FNMR (ไม่ใช่ 1-FNMR) · "
                "ดูคอลัมน์ Calibration source ก่อนเทียบ ถ้าคนละ source แปลว่ายังมี confound</p>")
    path.write_text("\n".join(html), encoding="utf-8")


def run(out_dir: Path, *, outputs: Path = OUTPUTS,
        metric_decisions: Path | None = None,
        target_dirs: Sequence[str] = DEFAULT_TARGETS,
        baseline_dirs: dict[str, str] | None = None,
        coverage_levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0),
        alpha: float = 0.01) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if metric_decisions is None:
        metric_decisions = outputs / "metric_adapter_survcalib" / "metric_adapter_decisions.csv"
    baseline_dirs = dict(baseline_dirs or {})

    rows: list[dict[str, Any]] = []
    for target in target_dirs:
        baseline_dir = baseline_dirs.get(target, target)
        grouped: dict[str, list[DecisionRow]] = {}
        for row in load_baseline_rows(outputs / baseline_dir, target):
            grouped.setdefault(row.method, []).append(row)
        metric_rows = load_metric_adapter_rows(metric_decisions, target)
        grouped["proposed_metric_adapter"] = metric_rows
        for method in DEFAULT_METHODS:
            key = "proposed_metric_adapter" if method == "metric_adapter" else method
            source = (metric_decisions.parent.name
                      if key == "proposed_metric_adapter" else baseline_dir)
            for coverage in coverage_levels:
                for scope in (PRIMARY_METRIC_SCOPE, APPENDIX_METRIC_SCOPE):
                    rows.append(evaluate_method(
                        grouped[key], target_coverage=coverage,
                        alpha=alpha, end_to_end=True, metric_scope=scope,
                        baseline_dir=source))

    _write_csv(out_dir / "fair_selective_comparison.csv", rows)
    _render_html(out_dir / "fair_selective_comparison.html", rows)
    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "metric_decisions": str(metric_decisions),
        "target_dirs": list(target_dirs),
        "baseline_dirs": {t: baseline_dirs.get(t, t) for t in target_dirs},
        "coverage_levels": list(coverage_levels),
        "alpha": alpha,
        "primary_metric_scope": PRIMARY_METRIC_SCOPE,
        "appendix_metric_scope": APPENDIX_METRIC_SCOPE,
        "selection_rule": "top absolute margin from each method's frozen threshold; labels not used for selection",
        "outputs": [
            "fair_selective_comparison.csv",
            "fair_selective_comparison.html",
            "fair_selective_comparison_manifest.json",
        ],
    }
    (out_dir / "fair_selective_comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=OUTPUTS)
    parser.add_argument("--out-dir", type=Path,
                        default=OUTPUTS / "fair_selective_comparison")
    parser.add_argument("--metric-decisions", type=Path, default=None)
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    parser.add_argument(
        "--baselines", default="target",
        help="'target' reads each target's own experiment directory (LFW-calibrated "
             "thresholds); 'survcalib' reads the SurvFace-calibrated run so baselines "
             "and the proposed adapter share one calibration source; or pass an "
             "explicit 'target=dir,target=dir' map.")
    parser.add_argument("--coverage-levels", default="0.2,0.4,0.6,0.8,1.0")
    parser.add_argument("--alpha", type=float, default=0.01)
    args = parser.parse_args(argv)
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    coverage_levels = [float(x.strip()) for x in args.coverage_levels.split(",") if x.strip()]
    if args.baselines == "target":
        baseline_dirs: dict[str, str] = {}
    elif args.baselines == "survcalib":
        baseline_dirs = dict(SURVCALIB_BASELINES)
    else:
        baseline_dirs = dict(
            pair.split("=", 1) for pair in args.baselines.split(",") if "=" in pair
        )
    manifest = run(args.out_dir, outputs=args.outputs,
                   metric_decisions=args.metric_decisions,
                   target_dirs=targets, baseline_dirs=baseline_dirs,
                   coverage_levels=coverage_levels,
                   alpha=args.alpha)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
