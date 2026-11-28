"""Threshold sensitivity analysis for the proposed constrained method.

This report answers a practical research question: how sensitive are the
results to the operating point?  It sweeps ``alpha`` and target coverage,
calibrates constrained selective thresholds on development data, freezes them,
and evaluates the frozen rules on each test benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.constrained_selective import calibrate_rules, evaluate_targets  # noqa: E402
from research.metric_adapter import (  # noqa: E402
    DEFAULT_TARGETS,
    OUTPUTS,
    MetricAdapter,
    MetricRow,
    fit_metric_adapter,
    load_metric_rows,
)

CODE_VERSION = "threshold_sensitivity.py/1.0.0"

FIELDS = [
    "alpha", "target_coverage", "calibration_source", "target_dataset",
    "actual_coverage", "observed_FMR", "observed_FNMR", "observed_TAR",
    "inconclusive_rate", "accept_threshold", "reject_threshold",
    "meets_alpha", "false_matches", "false_non_matches", "true_accepts",
    "genuine_trials", "impostor_trials", "note",
]


class ThresholdSensitivityError(RuntimeError):
    pass


def collect_sensitivity(adapter: MetricAdapter, dev_rows: Sequence[MetricRow],
                        targets: dict[str, Sequence[MetricRow]], *,
                        calibration_source: str,
                        alphas: Sequence[float],
                        coverage_levels: Sequence[float]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for alpha in alphas:
        rules = calibrate_rules(
            dev_rows, adapter, alpha=float(alpha),
            coverage_levels=coverage_levels,
            metric_scope="operational_all",
        )
        metrics, _decisions = evaluate_targets(
            adapter, rules, targets, calibration_source=calibration_source,
            alpha=float(alpha), metric_scope="operational_all")
        for m in metrics:
            if m["condition"] != "POOLED":
                continue
            rows.append({
                "alpha": float(alpha),
                "target_coverage": m["target_coverage"],
                "calibration_source": calibration_source,
                "target_dataset": m["target_dataset"],
                "actual_coverage": m["coverage"],
                "observed_FMR": m["observed_FMR"],
                "observed_FNMR": m["observed_FNMR"],
                "observed_TAR": m["observed_TAR"],
                "inconclusive_rate": m["inconclusive_rate"],
                "accept_threshold": m["accept_threshold"],
                "reject_threshold": m["reject_threshold"],
                "meets_alpha": m["meets_alpha"],
                "false_matches": m["false_matches"],
                "false_non_matches": m["false_non_matches"],
                "true_accepts": m["true_accepts"],
                "genuine_trials": m["genuine_trials"],
                "impostor_trials": m["impostor_trials"],
                "note": (
                    "alpha/coverage sensitivity for constrained selective "
                    "thresholds fitted on development data only"
                ),
            })
    return rows


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _fmt_pct(value: Any) -> str:
    if value == "" or value is None:
        return ""
    return f"{float(value) * 100:.2f}%"


def _fmt_num(value: Any) -> str:
    if value == "" or value is None:
        return ""
    return f"{float(value):.6f}"


def _best_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    best: list[dict[str, Any]] = []
    for target in sorted({r["target_dataset"] for r in rows}):
        candidates = [
            r for r in rows
            if r["target_dataset"] == target and str(r["meets_alpha"]).lower() == "true"
        ]
        if not candidates:
            continue
        candidates.sort(key=lambda r: (float(r["observed_FNMR"]),
                                       -float(r["actual_coverage"]),
                                       float(r["observed_FMR"])))
        best.append(candidates[0])
    return best


def _render_html(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    html = [
        "<!doctype html><html lang='th'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>Threshold Sensitivity Analysis</title>",
        "<style>body{font-family:Arial,'Leelawadee UI',sans-serif;margin:28px;line-height:1.5;color:#13202e;background:#f3f6f8}"
        "h1,h2{margin:0 0 10px}p{margin:0 0 14px;color:#44525c}"
        "table{border-collapse:collapse;width:100%;font-size:14px;background:white;margin:12px 0 22px}"
        "th,td{border:1px solid #ccd3dc;padding:8px;text-align:left;vertical-align:top}"
        "th{background:#eaf1f8;color:#53616a;font-size:12px;text-transform:uppercase}"
        ".n{text-align:right;font-variant-numeric:tabular-nums}.pass{color:#0a7a2f;font-weight:700}"
        ".fail{color:#b42318;font-weight:700}.good{background:#e1f0e7;color:#247145;font-weight:700}"
        ".bad{background:#f8e2df;color:#a33826;font-weight:700}.mid{background:#f7ecd4;color:#8a6410;font-weight:700}"
        ".note{color:#6b7780;font-size:13px}.box{background:white;border:1px solid #d5dde3;border-radius:8px;padding:16px;margin:0 0 16px}"
        "@media(max-width:900px){body{margin:14px}table{font-size:13px;display:block;overflow-x:auto;white-space:nowrap}}</style>",
        "</head><body>",
        "<h1>Threshold Sensitivity Analysis</h1>",
        "<p>วิเคราะห์ความไวของ proposed constrained selective method เมื่อเปลี่ยน "
        "<b>alpha</b> และ <b>target coverage</b>. Threshold ทุกชุดถูกเลือกจาก development set "
        "แล้ว freeze ไปวัดบน test set.</p>",
        "<div class='box'><h2>Best Operating Point by Dataset</h2>",
        "<table><thead><tr><th>Dataset</th><th>alpha</th><th>target coverage</th>"
        "<th>actual coverage</th><th>FMR</th><th>FNMR</th><th>TAR</th><th>accept threshold</th>"
        "<th>reject threshold</th></tr></thead><tbody>",
    ]
    for r in _best_rows(rows):
        html.append(
            f"<tr><td>{r['target_dataset']}</td>"
            f"<td class='n'>{_fmt_pct(r['alpha'])}</td>"
            f"<td class='n'>{_fmt_pct(r['target_coverage'])}</td>"
            f"<td class='n'>{_fmt_pct(r['actual_coverage'])}</td>"
            f"<td class='n good'>{_fmt_pct(r['observed_FMR'])}</td>"
            f"<td class='n'>{_fmt_pct(r['observed_FNMR'])}</td>"
            f"<td class='n'>{_fmt_pct(r['observed_TAR'])}</td>"
            f"<td class='n'>{_fmt_num(r['accept_threshold'])}</td>"
            f"<td class='n'>{_fmt_num(r['reject_threshold'])}</td></tr>"
        )
    html.append("</tbody></table></div>")

    for target in sorted({r["target_dataset"] for r in rows}):
        html.append(f"<div class='box'><h2>{target}</h2>")
        html.append(
            "<table><thead><tr><th>alpha</th><th>target coverage</th>"
            "<th>actual coverage</th><th>FMR</th><th>FNMR</th><th>TAR</th>"
            "<th>inconclusive</th><th>accept t</th><th>reject t</th><th>status</th>"
            "</tr></thead><tbody>"
        )
        target_rows = [r for r in rows if r["target_dataset"] == target]
        target_rows.sort(key=lambda r: (float(r["alpha"]), float(r["target_coverage"])))
        for r in target_rows:
            ok = str(r["meets_alpha"]).lower() == "true"
            fnmr = float(r["observed_FNMR"]) if r["observed_FNMR"] != "" else float("nan")
            cls = "good" if fnmr <= 0.05 else "mid" if fnmr <= 0.20 else "bad"
            html.append(
                f"<tr><td class='n'>{_fmt_pct(r['alpha'])}</td>"
                f"<td class='n'>{_fmt_pct(r['target_coverage'])}</td>"
                f"<td class='n'>{_fmt_pct(r['actual_coverage'])}</td>"
                f"<td class='n'>{_fmt_pct(r['observed_FMR'])}</td>"
                f"<td class='n {cls}'>{_fmt_pct(r['observed_FNMR'])}</td>"
                f"<td class='n'>{_fmt_pct(r['observed_TAR'])}</td>"
                f"<td class='n'>{_fmt_pct(r['inconclusive_rate'])}</td>"
                f"<td class='n'>{_fmt_num(r['accept_threshold'])}</td>"
                f"<td class='n'>{_fmt_num(r['reject_threshold'])}</td>"
                f"<td class={'pass' if ok else 'fail'}>{'ผ่าน' if ok else 'ไม่ผ่าน'}</td></tr>"
            )
        html.append("</tbody></table></div>")

    html.append(
        "<p class='note'>TAR = คู่ genuine ที่ถูก accept จริง / genuine ทั้งหมด (ไม่ใช่ 1-FNMR "
        "เพราะ genuine บางคู่จบที่ inconclusive). อ่านผล: alpha ต่ำลงแปลว่าคุม FMR เข้มขึ้น ส่วน coverage สูงขึ้นแปลว่าระบบต้องตัดสินใจมากขึ้น "
        "จึงมักแลกกับ FNMR หรือ FMR ที่สูงขึ้น. ตารางนี้ช่วยเลือก operating point ให้เหมาะกับ use case.</p>"
    )
    html.append("</body></html>")
    path.write_text("\n".join(html), encoding="utf-8")


def run(train_dir: Path, target_dirs: Sequence[str], out_dir: Path, *,
        outputs: Path = OUTPUTS,
        alphas: Sequence[float] = (0.005, 0.01, 0.02),
        coverage_levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
        lr: float = 0.05, l2: float = 1e-3, max_iter: int = 1600,
        seed: int = 20260727) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = load_metric_rows(train_dir, "dev")
    adapter = fit_metric_adapter(dev, lr=lr, l2=l2, max_iter=max_iter, seed=seed)
    targets = {d: load_metric_rows(outputs / d, "test") for d in target_dirs}
    rows = collect_sensitivity(
        adapter, dev, targets, calibration_source=train_dir.name,
        alphas=alphas, coverage_levels=coverage_levels)
    _write_csv(out_dir / "threshold_sensitivity.csv", rows)
    _render_html(out_dir / "threshold_sensitivity.html", rows)

    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "additive sensitivity analysis; no main artefact overwritten",
        "train_dir": str(train_dir),
        "target_dirs": list(target_dirs),
        "alphas": list(alphas),
        "coverage_levels": list(coverage_levels),
        "outputs": [
            "threshold_sensitivity.csv",
            "threshold_sensitivity.html",
            "threshold_sensitivity_manifest.json",
        ],
    }
    (out_dir / "threshold_sensitivity_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=OUTPUTS)
    parser.add_argument("--train-dir", type=Path, default=OUTPUTS / "survface_calib")
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS / "threshold_sensitivity")
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    parser.add_argument("--alphas", default="0.005,0.01,0.02")
    parser.add_argument("--coverage-levels", default="0.2,0.4,0.6,0.8")
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--max-iter", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=20260727)
    args = parser.parse_args(argv)
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]
    coverage_levels = [float(x.strip()) for x in args.coverage_levels.split(",") if x.strip()]
    manifest = run(args.train_dir, targets, args.out_dir, outputs=args.outputs,
                   alphas=alphas, coverage_levels=coverage_levels,
                   lr=args.lr, l2=args.l2, max_iter=args.max_iter,
                   seed=args.seed)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
