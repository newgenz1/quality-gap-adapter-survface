"""Ablation study for quality-aware metric features.

The proposed method uses compact pair-embedding statistics and observable
probe-quality features.  This module retrains the adapter under several feature
masks, then applies the same constrained selective calibration/evaluation
procedure.  It is additive and writes a separate report only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from research.constrained_selective import (  # noqa: E402
    METRIC_FIELDS as SELECTIVE_METRIC_FIELDS,
    calibrate_rules,
    evaluate_targets,
)
from research.metric_adapter import (  # noqa: E402
    OUTPUTS,
    PAIR_FEATURE_SPECS,
    QUALITY_SPECS,
    MetricRow,
    fit_metric_adapter,
    load_metric_rows,
)

CODE_VERSION = "quality_feature_ablation.py/1.0.0"

QUALITY_NAMES = {name for name, _ in QUALITY_SPECS}
PAIR_STAT_NAMES = {
    "embedding_l2_distance",
    "embedding_abs_diff_mean",
    "embedding_abs_diff_std",
    "embedding_abs_diff_max",
    "embedding_product_mean",
    "embedding_product_std",
}
INTERACTION_NAMES = {
    "similarity_x_log_blur",
    "similarity_x_log_face_area",
    "similarity_x_det_score",
    "l2_x_log_blur",
    "l2_x_log_face_area",
    "l2_x_det_score",
}

FEATURE_SETS = {
    # --- cumulative families ---
    "score_only": {"similarity_score"},
    "score_plus_pair_stats": {"similarity_score", *PAIR_STAT_NAMES},
    "score_plus_quality": {"similarity_score", *QUALITY_NAMES},
    "score_pair_quality_no_interactions": {
        "similarity_score", *PAIR_STAT_NAMES, *QUALITY_NAMES,
    },
    "all_quality_aware": {name for name, _ in PAIR_FEATURE_SPECS},
    # --- one quality indicator at a time, on top of the frozen score ---
    # These isolate which observable quality signal carries the useful
    # information.  Each is score + exactly one probe-quality feature, so the
    # difference from ``score_only`` is attributable to that feature alone.
    "score_plus_blur_only": {"similarity_score", "probe_blur_score"},
    "score_plus_brightness_only": {"similarity_score", "probe_brightness"},
    "score_plus_contrast_only": {"similarity_score", "probe_contrast"},
    "score_plus_face_area_only": {"similarity_score", "probe_face_area"},
    "score_plus_det_score_only": {"similarity_score", "probe_det_score"},
    # --- leave-one-out for the shortcut-suspect feature ---
    # probe_brightness is strongly clustered by acquisition session (see
    # brightness_shortcut_audit).  These two rows answer the question a
    # reviewer will ask: does the headline result survive without it?
    "all_quality_aware_minus_brightness": {
        name for name, _ in PAIR_FEATURE_SPECS if name != "probe_brightness"
    },
    "score_plus_quality_minus_brightness": {
        "similarity_score", *(QUALITY_NAMES - {"probe_brightness"})
    },
}

FIELDS = [
    "ablation", "n_enabled_features", "enabled_features",
    *SELECTIVE_METRIC_FIELDS,
]


class QualityAblationError(RuntimeError):
    pass


def _mask_rows(rows: Sequence[MetricRow], enabled: set[str]) -> list[MetricRow]:
    all_features = {name for name, _ in PAIR_FEATURE_SPECS}
    masked: list[MetricRow] = []
    for row in rows:
        features = dict(row.features)
        for name in all_features:
            if name not in enabled:
                features[name] = float("nan")
        masked.append(replace(row, features=features))
    return masked


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _render_html(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    def pct(v: Any) -> str:
        if v == "" or v is None:
            return ""
        return f"{float(v) * 100:.2f}%"

    pooled = [r for r in rows if r["condition"] == "POOLED"]
    html = [
        "<!doctype html><meta charset='utf-8'><title>Quality Feature Ablation</title>",
        "<style>body{font-family:Arial,sans-serif;margin:28px;line-height:1.45;color:#13202e}"
        "table{border-collapse:collapse;width:100%;font-size:14px;margin-top:12px}"
        "th,td{border:1px solid #ccd3dc;padding:8px;text-align:left}"
        "th{background:#eaf1f8}.pass{color:#0a7a2f;font-weight:700}"
        ".fail{color:#b42318;font-weight:700}.note{color:#52606d}</style>",
        "<h1>Quality Feature Ablation</h1>",
        "<p>Each row retrains the adapter with a different feature family, then fits constrained selective thresholds on development data only.</p>",
    ]
    for target in sorted({r["target_dataset"] for r in pooled}):
        html.append(f"<h2>{target}</h2>")
        html.append("<table><thead><tr><th>Ablation</th><th>Target coverage</th>"
                    "<th>Actual coverage</th><th>FMR</th><th>FNMR</th><th>TAR</th>"
                    "<th>Inconclusive</th><th>คุม FMR≤1%</th></tr></thead><tbody>")
        for r in [x for x in pooled if x["target_dataset"] == target]:
            ok = str(r["meets_alpha"]).lower() == "true"
            html.append(
                f"<tr><td>{r['ablation']}</td>"
                f"<td>{pct(r['target_coverage'])}</td>"
                f"<td>{pct(r['coverage'])}</td>"
                f"<td>{pct(r['observed_FMR'])}</td>"
                f"<td>{pct(r['observed_FNMR'])}</td>"
                f"<td>{pct(r['observed_TAR'])}</td>"
                f"<td>{pct(r['inconclusive_rate'])}</td>"
                f"<td class={'pass' if ok else 'fail'}>{'ผ่าน' if ok else 'ไม่ผ่าน'}</td></tr>"
            )
        html.append("</tbody></table>")
    html.append("<p class=note>Use this as supplementary evidence for the phrase quality-aware. The main result should still report the full method.</p>")
    path.write_text("\n".join(html), encoding="utf-8")


def run(train_dir: Path, target_dirs: Sequence[str], out_dir: Path, *,
        outputs: Path = OUTPUTS, alpha: float = 0.01,
        coverage_levels: Sequence[float] = (0.2,),
        lr: float = 0.05, l2: float = 1e-3,
        max_iter: int = 1600, seed: int = 20260727) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_full = load_metric_rows(train_dir, "dev")
    targets_full = {d: load_metric_rows(outputs / d, "test") for d in target_dirs}
    all_rows: list[dict[str, Any]] = []

    for ablation, enabled in FEATURE_SETS.items():
        dev = _mask_rows(dev_full, enabled)
        targets = {name: _mask_rows(rows, enabled) for name, rows in targets_full.items()}
        adapter = fit_metric_adapter(dev, lr=lr, l2=l2, max_iter=max_iter, seed=seed)
        rules = calibrate_rules(dev, adapter, alpha=alpha,
                                coverage_levels=coverage_levels,
                                metric_scope="operational_all")
        metrics, _ = evaluate_targets(
            adapter, rules, targets, calibration_source=train_dir.name,
            alpha=alpha, metric_scope="operational_all")
        for row in metrics:
            row = dict(row)
            row["ablation"] = ablation
            row["n_enabled_features"] = len(enabled)
            row["enabled_features"] = ";".join(sorted(enabled))
            all_rows.append(row)

    _write_csv(out_dir / "quality_feature_ablation.csv", all_rows)
    _render_html(out_dir / "quality_feature_ablation.html", all_rows)
    manifest = {
        "code_version": CODE_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "additive quality-feature ablation; no main artefact overwritten",
        "train_dir": str(train_dir),
        "target_dirs": list(target_dirs),
        "alpha": alpha,
        "coverage_levels": list(coverage_levels),
        "feature_sets": {k: sorted(v) for k, v in FEATURE_SETS.items()},
        "outputs": [
            "quality_feature_ablation.csv",
            "quality_feature_ablation.html",
            "quality_feature_ablation_manifest.json",
        ],
    }
    (out_dir / "quality_feature_ablation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=OUTPUTS)
    parser.add_argument("--train-dir", type=Path, default=OUTPUTS / "survface_calib")
    parser.add_argument("--out-dir", type=Path,
                        default=OUTPUTS / "quality_feature_ablation")
    parser.add_argument("--targets", default="survface_experiment")
    parser.add_argument("--coverage-levels", default="0.2")
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--max-iter", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=20260727)
    args = parser.parse_args(argv)
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    coverage_levels = [float(x.strip()) for x in args.coverage_levels.split(",") if x.strip()]
    if not targets:
        raise QualityAblationError("at least one target is required")
    manifest = run(args.train_dir, targets, args.out_dir, outputs=args.outputs,
                   alpha=args.alpha, coverage_levels=coverage_levels,
                   lr=args.lr, l2=args.l2, max_iter=args.max_iter,
                   seed=args.seed)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
