"""Compare frozen quality-gap adapter across SurvFace-calibrated operating points.

Thresholds are selected only on the existing identity-disjoint SurvFace
development calibration partition. Benchmark test labels do not select or
modify thresholds. This is retrospective because these benchmark outcomes and
earlier methods have already been inspected.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import reanalyze_frozen_quality_gap_benchmarks as analysis  # noqa: E402
from research import symmetric_quality_adapter_exploratory as mean_base  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap_base  # noqa: E402
from research.evaluate_survface_identity_validation import load_adapter  # noqa: E402
from research.metric_adapter import calibrate_metric_adapter, load_metric_rows  # noqa: E402


OUT = ROOT / "research/outputs/frozen_quality_gap_operating_points_v1"
CALIB_DIR = ROOT / "research/outputs/survface_calib"
ABLATION_LOCK = ROOT / "research/outputs/survface_ablation_validation_v1/protocol_lock.json"
OLD_MODEL = analysis.OLD_MODEL
MEAN_MODEL = analysis.MEAN_DIR / "symmetric_adapter_model.json"
GAP_MODEL = analysis.GAP_DIR / "symmetric_gap_adapter_model.json"
ALPHAS = (0.001, 0.005, 0.01, 0.02)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing output: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)

    old_adapter = load_adapter(OLD_MODEL)
    mean_adapter = load_adapter(MEAN_MODEL)
    gap_adapter = load_adapter(GAP_MODEL)
    adapters = {
        "original_adapter": old_adapter,
        "symmetric_pair_mean": mean_adapter,
        "symmetric_mean_plus_gap": gap_adapter,
    }
    calibration = {
        "global_cosine": load_metric_rows(CALIB_DIR, "test", split_override="dev"),
        "original_adapter": load_metric_rows(CALIB_DIR, "test", split_override="dev"),
        "symmetric_pair_mean": mean_base.prepare_rows(
            CALIB_DIR, "test", mode="pair_mean", split_override="dev"
        ),
        "symmetric_mean_plus_gap": gap_base.prepare_gap_rows(
            CALIB_DIR, "test", split_override="dev"
        ),
    }
    frozen = json.loads(ABLATION_LOCK.read_text(encoding="utf-8"))
    thresholds: dict[str, dict[str, float]] = {name: {} for name in (
        "global_cosine", "original_adapter", "symmetric_pair_mean", "symmetric_mean_plus_gap"
    )}
    threshold_rows: list[dict[str, Any]] = []
    for alpha in ALPHAS:
        alpha_label = f"{alpha * 100:.3f}%"
        for method in thresholds:
            if method == "global_cosine":
                entry = frozen["thresholds"]["global_cosine"][alpha_label]
                threshold = float(entry["threshold"])
                cal_fmr = float(entry["calibration_FMR"])
                cal_tar = float(entry["calibration_TAR"])
            elif method == "original_adapter":
                entry = frozen["thresholds"]["full_12"][alpha_label]
                threshold = float(entry["threshold"])
                cal_fmr = float(entry["calibration_FMR"])
                cal_tar = float(entry["calibration_TAR"])
            else:
                calibrated = calibrate_metric_adapter(
                    calibration[method], adapters[method], alpha=alpha
                )
                threshold = float(calibrated["accept_threshold"])
                cal_fmr = float(calibrated["development_FMR"])
                cal_tar = float(calibrated["development_TAR"])
            thresholds[method][alpha_label] = threshold
            threshold_rows.append({
                "development_fmr_target": alpha,
                "method": method,
                "selected_threshold": threshold,
                "development_fmr": cal_fmr,
                "development_tar_at_selected_threshold": cal_tar,
                "calibration_identity_count": len({
                    identity for row in calibration[method]
                    for identity in (row.ref_identity, row.probe_identity)
                }),
                "threshold_source": str(CALIB_DIR / "test"),
            })

    source_files = [
        Path(__file__),
        Path(analysis.__file__),
        Path(mean_base.__file__),
        Path(gap_base.__file__),
        ROOT / "research/metric_adapter.py",
        ROOT / "research/evaluate_survface_identity_validation.py",
        ABLATION_LOCK,
        OLD_MODEL,
        MEAN_MODEL,
        GAP_MODEL,
        CALIB_DIR / "test_scores.csv",
        CALIB_DIR / "test_image_features.csv",
        CALIB_DIR / "test_embeddings.npy",
        CALIB_DIR / "dev_scores.csv",
        CALIB_DIR / "dev_image_features.csv",
        CALIB_DIR / "dev_embeddings.npy",
    ]
    for directory in analysis.DATASETS.values():
        source_files.extend(directory / f"test_{suffix}" for suffix in (
            "scores.csv", "image_features.csv", "embeddings.npy", "pairs.csv"
        ))
    hashes = {str(path): analysis.sha256(path) for path in source_files}

    protocol = {
        "analysis_id": "frozen_quality_gap_operating_points_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "retrospective multi-operating-point benchmark reanalysis",
        "threshold_targets": list(ALPHAS),
        "primary_target": 0.01,
        "threshold_source": "existing identity-disjoint SurvFace development calibration identities; thresholds selected before applying to benchmark test scores",
        "threshold_rule": "maximize calibration TAR subject to empirical calibration FMR <= target; conservative highest-threshold tie rule inherited from the shared threshold selector",
        "frozen_models": {
            "original_adapter": str(OLD_MODEL),
            "symmetric_pair_mean": str(MEAN_MODEL),
            "symmetric_mean_plus_gap": str(GAP_MODEL),
        },
        "test_datasets": list(analysis.DATASETS),
        "processing_failure_policy": "failed genuine attempts count as non-accepts; failed impostor attempts are excluded from FMR denominator and reported",
        "uncertainty": {
            "method": "paired identity-cluster bootstrap; impostor pair weight is product of endpoint identity weights",
            "replicates": analysis.N_BOOTSTRAP,
            "seed": analysis.BOOTSTRAP_SEED,
        },
        "caveats": [
            "Benchmark results were previously inspected; this is not a confirmatory test.",
            "The quality-gap variant was selected after earlier exploratory comparisons.",
            "Cross-dataset fixed-threshold FMR/TAR quantify transfer from SurvFace development, not per-dataset calibration.",
            "Zero observed false accepts do not imply population FMR is zero; the nonparametric identity bootstrap is degenerate when no errors are observed.",
        ],
        "input_sha256": hashes,
    }
    analysis.write_json(OUT / "protocol_lock.json", protocol)
    write_csv(OUT / "frozen_thresholds.csv", threshold_rows)

    metrics: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for alpha in ALPHAS:
        alpha_label = f"{alpha * 100:.3f}%"
        point_thresholds = {
            method: by_alpha[alpha_label] for method, by_alpha in thresholds.items()
        }
        for dataset, directory in analysis.DATASETS.items():
            ds_metrics, ds_contrasts, ds_predictions = analysis.evaluate_dataset(
                dataset, directory, adapters, point_thresholds
            )
            for row in ds_metrics:
                row["development_fmr_target"] = alpha
            for row in ds_contrasts:
                row["development_fmr_target"] = alpha
            for row in ds_predictions:
                row["development_fmr_target"] = alpha
            metrics.extend(ds_metrics)
            contrasts.extend(ds_contrasts)
            predictions.extend(ds_predictions)

    changed = [str(path) for path, digest in hashes.items() if analysis.sha256(Path(path)) != digest]
    if changed:
        raise RuntimeError(f"An input changed during analysis: {changed}")

    write_csv(OUT / "benchmark_metrics.csv", metrics)
    write_csv(OUT / "paired_TAR_contrasts.csv", contrasts)
    write_csv(OUT / "pair_predictions.csv", predictions)

    lines = [
        "# Frozen quality-gap adapter: multi-operating-point reanalysis",
        "",
        "The adapter weights remain frozen. Thresholds at 0.10%, 0.50%, 1.00%, and 2.00% were selected using the identity-disjoint SurvFace development calibration partition, then applied unchanged to the existing LFW, XQLFW, and official QMUL-SurvFace test artifacts. No benchmark threshold was selected from test labels.",
        "",
        "This is retrospective, not confirmatory: these benchmark outcomes and earlier methods were already inspected, and the quality-gap variant was selected after exploratory comparisons. Cross-dataset metrics measure transfer of the SurvFace operating points. If zero false accepts are observed, the bootstrap interval is degenerate and must not be interpreted as a zero population FMR.",
        "",
        "Files: `frozen_thresholds.csv`, `benchmark_metrics.csv`, `paired_TAR_contrasts.csv`, and `pair_predictions.csv`.",
        "",
    ]
    primary = [row for row in metrics if row["development_fmr_target"] == 0.01]
    for dataset in analysis.DATASETS:
        lines.extend([f"## {dataset} — primary 1.00% development target", ""])
        for row in [r for r in primary if r["dataset"] == dataset]:
            lines.append(
                f"- {row['method']}: TAR {row['TAR']:.2%}, FMR {row['FMR']:.2%} "
                f"({row['false_accepts']}/{row['impostor_attempts']} false accepts), "
                f"AUC {row['AUC']:.4f}, TAR 95% CI "
                f"[{row['TAR_ci_low_95']:.2%}, {row['TAR_ci_high_95']:.2%}]."
            )
        primary_delta = [
            r for r in contrasts
            if r["dataset"] == dataset
            and r["development_fmr_target"] == 0.01
            and r["contrast"] == "symmetric_mean_plus_gap_minus_symmetric_pair_mean"
        ]
        if primary_delta:
            row = primary_delta[0]
            lines.append(
                f"- Mean-plus-gap minus pair-mean ΔTAR: {row['delta_TAR']:+.2%} pp "
                f"(95% CI [{row['delta_TAR_ci_low_95']:+.2%}, {row['delta_TAR_ci_high_95']:+.2%}])."
            )
        lines.append("")
    report_path = OUT / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    analysis.write_json(OUT / "manifest.json", {
        "analysis_id": protocol["analysis_id"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "output_files": [
            "frozen_thresholds.csv", "benchmark_metrics.csv",
            "paired_TAR_contrasts.csv", "pair_predictions.csv", "REPORT.md",
        ],
        "status": "completed retrospective analysis; earlier results preserved",
    })
    return {
        "output": str(OUT),
        "primary_1_percent": primary,
        "thresholds": threshold_rows,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
