"""Exploratory ablation of individual symmetric image-quality gap features."""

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
from research.metric_adapter import calibrate_metric_adapter, fit_metric_adapter  # noqa: E402


OUT = ROOT / "research/outputs/survface_quality_gap_feature_ablation_v1"
ALPHA = 0.005
BOOTSTRAPS = 5000
BOOTSTRAP_SEED = 20261108
GAP_FEATURES = {
    "blur_gap": ("pair_blur_abs_gap", "log1p"),
    "brightness_gap": ("pair_brightness_abs_gap", "raw"),
    "contrast_gap": ("pair_contrast_abs_gap", "raw"),
}
DATASETS = {
    "first_gap_validation": ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1",
    "second_gap_replication": ROOT / "research/outputs/survface_symmetric_quality_gap_replication_v1",
    "official_survface_test": ROOT / "research/outputs/survface_experiment",
}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite ablation output: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)

    fit_rows = gap_base.prepare_gap_rows(gap_base.FIT_DIR, "dev", split_override="dev")
    calibration_rows = gap_base.prepare_gap_rows(
        gap_base.FIT_DIR, "test", split_override="dev"
    )
    fit_ids = {identity for row in fit_rows for identity in (row.ref_identity, row.probe_identity)}
    calibration_ids = {
        identity for row in calibration_rows for identity in (row.ref_identity, row.probe_identity)
    }
    if fit_ids & calibration_ids:
        raise RuntimeError("Feature-ablation fitting and calibration identities overlap")

    pair_mean_model_path = gap_base.MEAN_OUT / "symmetric_adapter_model.json"
    pair_mean_threshold_path = gap_base.MEAN_OUT / "symmetric_adapter_threshold.json"
    pair_mean_model = load_adapter(pair_mean_model_path)
    pair_mean_threshold = float(json.loads(pair_mean_threshold_path.read_text(encoding="utf-8"))["selected_threshold"])
    frozen_gap_model_path = gap_base.OUT / "symmetric_gap_adapter_model.json"
    frozen_gap_threshold_path = gap_base.OUT / "symmetric_gap_adapter_threshold.json"
    frozen_gap_model = load_adapter(frozen_gap_model_path)
    frozen_gap_threshold = float(json.loads(frozen_gap_threshold_path.read_text(encoding="utf-8"))["selected_threshold"])

    variants: dict[str, tuple[Any, float, Path | None]] = {
        "pair_mean": (pair_mean_model, pair_mean_threshold, pair_mean_model_path),
    }
    threshold_rows: list[dict[str, Any]] = [{
        "method": "pair_mean",
        "development_fmr_target": ALPHA,
        "selected_threshold": pair_mean_threshold,
        "development_fmr": 0.005,
        "threshold_source": str(gap_base.FIT_DIR / "test"),
        "feature_names": ";".join(pair_mean_model.preprocessor.feature_names),
    }]
    for name, feature in GAP_FEATURES.items():
        specs = [*mean_base.SYMMETRIC_FEATURES, feature]
        model = fit_metric_adapter(fit_rows, seed=gap_base.FIT_SEED, feature_specs=specs)
        calibration = calibrate_metric_adapter(calibration_rows, model, alpha=ALPHA)
        model_path = OUT / f"pair_mean_plus_{name}_model.json"
        threshold_path = OUT / f"pair_mean_plus_{name}_threshold.json"
        mean_base.save_json(model_path, model.as_dict())
        mean_base.save_json(threshold_path, {
            "development_fmr_target": ALPHA,
            "selected_threshold": float(calibration["accept_threshold"]),
            "calibration_fmr": calibration["development_FMR"],
            "calibration_tar": calibration["development_TAR"],
            "threshold_policy": "maximize development TAR subject to development FMR <= target",
        })
        variants[f"pair_mean_plus_{name}"] = (model, float(calibration["accept_threshold"]), model_path)
        threshold_rows.append({
            "method": f"pair_mean_plus_{name}",
            "development_fmr_target": ALPHA,
            "selected_threshold": float(calibration["accept_threshold"]),
            "development_fmr": calibration["development_FMR"],
            "threshold_source": str(gap_base.FIT_DIR / "test"),
            "feature_names": ";".join(model.preprocessor.feature_names),
        })

    variants["pair_mean_plus_all_gaps"] = (
        frozen_gap_model, frozen_gap_threshold, frozen_gap_model_path
    )
    threshold_rows.append({
        "method": "pair_mean_plus_all_gaps",
        "development_fmr_target": ALPHA,
        "selected_threshold": frozen_gap_threshold,
        "development_fmr": 0.005,
        "threshold_source": str(gap_base.FIT_DIR / "test"),
        "feature_names": ";".join(frozen_gap_model.preprocessor.feature_names),
    })

    source_paths = [
        Path(__file__), Path(analysis.__file__), Path(mean_base.__file__), Path(gap_base.__file__),
        ROOT / "research/metric_adapter.py", ROOT / "research/evaluate_survface_identity_validation.py",
        pair_mean_model_path, pair_mean_threshold_path,
        frozen_gap_model_path, frozen_gap_threshold_path,
        gap_base.FIT_DIR / "dev_scores.csv", gap_base.FIT_DIR / "dev_image_features.csv",
        gap_base.FIT_DIR / "dev_embeddings.npy", gap_base.FIT_DIR / "test_scores.csv",
        gap_base.FIT_DIR / "test_image_features.csv", gap_base.FIT_DIR / "test_embeddings.npy",
    ]
    for directory in DATASETS.values():
        source_paths.extend(directory / f"test_{suffix}" for suffix in (
            "scores.csv", "image_features.csv", "embeddings.npy", "pairs.csv"
        ))
    source_hashes = {str(path): analysis.sha256(path) for path in source_paths}
    protocol = {
        "analysis_id": "survface_quality_gap_feature_ablation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "retrospective exploratory feature ablation; previous candidate outcomes were inspected",
        "research_scope": "1:1 face verification; existing QMUL-SurvFace; frozen recognition backbone",
        "operating_point": {
            "development_fmr_target": ALPHA,
            "threshold_rule": "maximize calibration TAR subject to empirical calibration FMR <= target",
            "calibration_partition": "existing 600-identity SurvFace threshold-calibration partition, disjoint from fitting",
        },
        "variants": ["pair_mean", "pair_mean_plus_blur_gap", "pair_mean_plus_brightness_gap", "pair_mean_plus_contrast_gap", "pair_mean_plus_all_gaps"],
        "fit_identity_count": len(fit_ids),
        "calibration_identity_count": len(calibration_ids),
        "fit_calibration_overlap": len(fit_ids & calibration_ids),
        "fit_seed": gap_base.FIT_SEED,
        "primary_comparison": "each gap-feature ablation and all-gaps variant versus pair_mean at the frozen 0.50% development-FMR operating point",
        "uncertainty": {
            "method": "paired identity-cluster bootstrap; impostor pair weight is product of endpoint identity weights",
            "replicates": BOOTSTRAPS,
            "seed": BOOTSTRAP_SEED,
        },
        "caveats": [
            "The evaluation cohorts and benchmark outcomes were previously inspected; all ablation results are exploratory.",
            "AUC is a ranking diagnostic; fixed-threshold TAR/FMR measure the frozen SurvFace operating point.",
            "No attribution of causal image quality is claimed from feature ablation alone.",
        ],
        "input_sha256": source_hashes,
        "thresholds": threshold_rows,
    }
    mean_base.save_json(OUT / "protocol_lock.json", protocol)
    write_csv(OUT / "frozen_thresholds.csv", threshold_rows)

    model_map = {name: value[0] for name, value in variants.items()}
    threshold_map = {name: value[1] for name, value in variants.items()}
    metrics: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for dataset, directory in DATASETS.items():
        original = mean_base.prepare_rows(directory, "test", mode="original", split_override="test")
        pair_mean_rows = mean_base.prepare_rows(directory, "test", mode="pair_mean", split_override="test")
        gap_rows = gap_base.prepare_gap_rows(directory, "test", split_override="test")
        if not (len(original) == len(pair_mean_rows) == len(gap_rows)):
            raise RuntimeError(f"Pair counts differ in {dataset}")
        probs = {"pair_mean": model_map["pair_mean"].predict_proba(pair_mean_rows)}
        for name in variants:
            if name == "pair_mean":
                continue
            probs[name] = model_map[name].predict_proba(gap_rows)
        processed = np.asarray([row.processed for row in original], dtype=bool)
        accepted = {
            name: (probs[name] >= threshold_map[name]) & processed
            for name in variants
        }
        intervals, paired = analysis.identity_cluster_bootstrap(
            original, accepted, seed=BOOTSTRAP_SEED
        )
        labels = np.asarray([row.label for row in original], dtype=int)
        for name in variants:
            valid = processed & np.isfinite(probs[name])
            point = analysis.point_metrics(original, accepted[name])
            point.update({
                "dataset": dataset,
                "method": name,
                "threshold": threshold_map[name],
                "AUC": analysis.auc_rank(labels[valid], probs[name][valid]),
                "total_pairs": len(original),
                "processed_pairs_for_AUC": int(valid.sum()),
                **intervals[name],
            })
            metrics.append(point)
            for index, row in enumerate(original):
                predictions.append({
                    "dataset": dataset,
                    "pair_id": row.pair_id,
                    "label": row.label,
                    "reference_identity": row.ref_identity,
                    "probe_identity": row.probe_identity,
                    "processed": row.processed,
                    "method": name,
                    "score": float(probs[name][index]),
                    "accept": bool(accepted[name][index]),
                })
        for name in variants:
            if name == "pair_mean":
                continue
            key = f"{name}_minus_pair_mean"
            contrasts.append({"dataset": dataset, "contrast": key, **paired[key]})

    changed = [path for path, digest in source_hashes.items() if analysis.sha256(Path(path)) != digest]
    if changed:
        raise RuntimeError(f"Input changed during ablation evaluation: {changed}")
    write_csv(OUT / "ablation_metrics.csv", metrics)
    write_csv(OUT / "paired_TAR_contrasts.csv", contrasts)
    write_csv(OUT / "pair_predictions.csv", predictions)

    lines = [
        "# SurvFace quality-gap feature ablation",
        "",
        "This retrospective exploratory analysis compares pair-mean quality features with individual blur, brightness, and contrast gaps, and with all three gaps together. Each model is fitted on the existing SurvFace fit identities, and thresholds are selected on the disjoint SurvFace development calibration identities at the 0.50% target. The evaluation outcomes were previously inspected; these ablations are not confirmatory.",
        "",
        "See `frozen_thresholds.csv`, `ablation_metrics.csv`, `paired_TAR_contrasts.csv`, and `pair_predictions.csv`.",
        "",
    ]
    for dataset in DATASETS:
        lines.extend([f"## {dataset}", ""])
        for row in [r for r in metrics if r["dataset"] == dataset]:
            lines.append(
                f"- {row['method']}: TAR {row['TAR']:.2%}, FMR {row['FMR']:.2%} "
                f"({row['false_accepts']}/{row['impostor_attempts']} false accepts), "
                f"AUC {row['AUC']:.4f}."
            )
        for row in [r for r in contrasts if r["dataset"] == dataset]:
            lines.append(
                f"- {row['contrast']}: ΔTAR {row['delta_TAR'] * 100:+.2f} pp "
                f"(95% CI [{row['delta_TAR_ci_low_95'] * 100:+.2f}, "
                f"{row['delta_TAR_ci_high_95'] * 100:+.2f}] pp)."
            )
        lines.append("")
    report_path = OUT / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    mean_base.save_json(OUT / "manifest.json", {
        "analysis_id": protocol["analysis_id"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed retrospective exploratory feature ablation",
        "outputs": ["protocol_lock.json", "frozen_thresholds.csv", "ablation_metrics.csv", "paired_TAR_contrasts.csv", "pair_predictions.csv", "REPORT.md"],
    })
    return {"metrics": metrics, "contrasts": contrasts}


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
