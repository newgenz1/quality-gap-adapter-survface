"""Exploratory feature-group ablation for the frozen 12-feature face adapter.

Fits each fixed feature variant on the existing 600-identity fitting split,
selects its threshold on the disjoint 600-identity calibration split, and
evaluates once on the already-used identity-disjoint SurvFace cohort. Because
the full-adapter validation result has already been inspected, every result
from this ablation is exploratory and must not be called independent
confirmation or used to claim a preregistered feature comparison.

The script writes only to a new output directory and refuses to overwrite it.
It does not modify any existing experiment artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.calibration import Trial, select_threshold
from research.metric_adapter import (
    DEFAULT_FEATURE_SPECS,
    FEATURE_PROFILES,
    PAIR_FEATURE_SPECS,
    MetricAdapter,
    MetricPreprocessor,
    fit_metric_adapter,
    load_metric_rows,
    calibrate_metric_adapter,
)

OUT_DEFAULT = ROOT / "research/outputs/adapter_feature_ablation_exploratory_v1"
FIT_DIR = ROOT / "research/outputs/survface_calib"
VALIDATION_DIR = ROOT / "research/outputs/survface_identity_validation_v1"
FROZEN_ADAPTER_PATH = (
    ROOT / "research/outputs/survface_holdout_adapter_split_v1/adapter/metric_adapter_model.json"
)
BACKBONE_PATH = ROOT / "models/buffalo_l/w600k_r50.onnx"

ALPHA = 0.005
N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 20261029
EXPECTED_GLOBAL_THRESHOLD = 0.592734336853
EXPECTED_FULL_ADAPTER_THRESHOLD = 0.902681002966
EXPECTED_VALIDATION_IDS = 600
EXPECTED_VALIDATION_PAIRS = 6500

PAIR_STATS = [
    "embedding_l2_distance",
    "embedding_abs_diff_mean",
    "embedding_abs_diff_std",
    "embedding_abs_diff_max",
    "embedding_product_mean",
    "embedding_product_std",
]
QUALITY_FEATURES = [
    "probe_blur_score",
    "probe_brightness",
    "probe_contrast",
]
SUPPORTED_SCHEMA = {name: transform for name, transform in DEFAULT_FEATURE_SPECS}

# All variants are specified before this script reads validation metrics.
VARIANTS: dict[str, list[str]] = {
    "cosine_only": ["similarity_score"],
    "cosine_plus_pair_statistics": ["similarity_score", *PAIR_STATS],
    "cosine_plus_quality": ["similarity_score", *QUALITY_FEATURES],
    "cosine_pair_quality_no_interactions": [
        "similarity_score", *PAIR_STATS, *QUALITY_FEATURES,
    ],
    "full_12": [name for name, _ in DEFAULT_FEATURE_SPECS],
}
CONTRASTS = {
    "full_12_minus_cosine_only": ("full_12", "cosine_only"),
    "full_12_minus_cosine_plus_pair_statistics": (
        "full_12", "cosine_plus_pair_statistics",
    ),
    "cosine_plus_quality_minus_cosine_only": (
        "cosine_plus_quality", "cosine_only",
    ),
    "no_interactions_minus_cosine_plus_pair_statistics": (
        "cosine_pair_quality_no_interactions", "cosine_plus_pair_statistics",
    ),
    "full_12_minus_no_interactions": (
        "full_12", "cosine_pair_quality_no_interactions",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def identity_digest(identities: set[str]) -> str:
    payload = "\n".join(sorted(identities)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def rows_to_trials(rows: Sequence[Any]) -> list[Trial]:
    return [
        Trial(
            pair_id=row.pair_id,
            label=row.label,
            score=row.score,
            condition=row.condition,
            quality=row.features.get("probe_blur_score", float("nan")),
            ref_identity=row.ref_identity,
            probe_identity=row.probe_identity,
            processed=row.processed,
            split="dev",
        )
        for row in rows
    ]


def load_saved_adapter(path: Path) -> MetricAdapter:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["preprocessor"] = MetricPreprocessor(**data["preprocessor"])
    for key in ("model_type", "output", "uses_condition_label", "feature_family"):
        data.pop(key, None)
    return MetricAdapter(**data)


def auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for tied scores."""
    valid = np.isfinite(scores)
    y = labels[valid]
    s = scores[valid]
    positives = int(y.sum())
    negatives = int(y.size - positives)
    if positives == 0 or negatives == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0) + 1, len(s)]
    ranks = np.empty(len(s), dtype=np.float64)
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        ranks[order[start:end]] = ((start + 1) + end) / 2.0
    positive_rank_sum = float(ranks[y == 1].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def validation_bootstrap(
    rows: Sequence[Any],
    accepted: dict[str, np.ndarray],
    *,
    replicates: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    identities = sorted({r.ref_identity for r in rows} | {r.probe_identity for r in rows})
    id_index = {identity: i for i, identity in enumerate(identities)}
    ref = np.fromiter((id_index[r.ref_identity] for r in rows), dtype=np.int32)
    probe = np.fromiter((id_index[r.probe_identity] for r in rows), dtype=np.int32)
    labels = np.fromiter((r.label for r in rows), dtype=np.int8)
    genuine = labels == 1
    impostor = (labels == 0) & np.fromiter((r.processed for r in rows), dtype=bool)
    genuine_processed = genuine & np.fromiter((r.processed for r in rows), dtype=bool)

    if not np.all(ref[genuine] == probe[genuine]):
        raise RuntimeError("A genuine validation pair has two different identity labels")
    if int(genuine.sum()) == 0 or int(impostor.sum()) == 0:
        raise RuntimeError("Validation data must contain scored genuine and impostor pairs")

    point: dict[str, dict[str, float]] = {}
    for name, decisions in accepted.items():
        point[name] = {
            "TAR": float((genuine_processed & decisions).sum() / genuine.sum()),
            "FMR": float((impostor & decisions).sum() / impostor.sum()),
            "false_accepts": int((impostor & decisions).sum()),
            "genuine_accepts": int((genuine_processed & decisions).sum()),
            "genuine_trials": int(genuine.sum()),
            "impostor_trials": int(impostor.sum()),
        }

    names = list(accepted)
    samples = {
        name: {metric: np.empty(replicates, dtype=np.float64) for metric in ("TAR", "FMR")}
        for name in names
    }
    delta_samples = {
        name: np.empty(replicates, dtype=np.float64) for name in CONTRASTS
    }
    rng = np.random.default_rng(seed)
    valid = 0
    for _ in range(replicates):
        draws = rng.integers(0, len(identities), size=len(identities))
        weights = np.bincount(draws, minlength=len(identities)).astype(np.float64)
        genuine_weights = weights[ref[genuine]]
        impostor_weights = weights[ref[impostor]] * weights[probe[impostor]]
        genuine_denominator = float(genuine_weights.sum())
        impostor_denominator = float(impostor_weights.sum())
        if genuine_denominator == 0 or impostor_denominator == 0:
            continue

        for name, decisions in accepted.items():
            samples[name]["TAR"][valid] = float(
                (genuine_weights * decisions[genuine]).sum() / genuine_denominator
            )
            samples[name]["FMR"][valid] = float(
                (impostor_weights * decisions[impostor]).sum() / impostor_denominator
            )
        for contrast, (left, right) in CONTRASTS.items():
            delta_samples[contrast][valid] = (
                samples[left]["TAR"][valid] - samples[right]["TAR"][valid]
            )
        valid += 1

    if valid < int(0.99 * replicates):
        raise RuntimeError(f"Too few valid bootstrap replicates: {valid}/{replicates}")

    intervals: dict[str, dict[str, float]] = {}
    for name in names:
        intervals[name] = {}
        for metric in ("TAR", "FMR"):
            values = samples[name][metric][:valid]
            lo, hi = np.quantile(values, [0.025, 0.975])
            intervals[name][f"{metric}_ci_low_95"] = float(lo)
            intervals[name][f"{metric}_ci_high_95"] = float(hi)
        intervals[name]["FMR_upper_95_one_sided"] = float(
            np.quantile(samples[name]["FMR"][:valid], 0.95)
        )

    contrast_intervals: dict[str, dict[str, float]] = {}
    for name, values in delta_samples.items():
        values = values[:valid]
        lo, hi = np.quantile(values, [0.025, 0.975])
        contrast_intervals[name] = {
            "delta_TAR": float(point[CONTRASTS[name][0]]["TAR"] - point[CONTRASTS[name][1]]["TAR"]),
            "ci_low_95": float(lo),
            "ci_high_95": float(hi),
            "bootstrap_replicates": valid,
        }
    return intervals, contrast_intervals


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out_dir: Path = OUT_DEFAULT) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty output directory: {out_dir}")

    fit_paths = [
        FIT_DIR / "dev_pairs.csv", FIT_DIR / "dev_scores.csv",
        FIT_DIR / "dev_image_features.csv", FIT_DIR / "dev_embeddings.npy",
        FIT_DIR / "dev_identities.csv", FIT_DIR / "test_pairs.csv",
        FIT_DIR / "test_scores.csv", FIT_DIR / "test_image_features.csv",
        FIT_DIR / "test_embeddings.npy", FIT_DIR / "test_identities.csv",
    ]
    validation_paths = [
        VALIDATION_DIR / name for name in (
            "test_pairs.csv", "test_scores.csv", "test_image_features.csv",
            "test_embeddings.npy", "test_identities.csv",
        )
    ]
    other_paths = [
        FROZEN_ADAPTER_PATH,
        ROOT / "research/outputs/survface_conservative_threshold_dev_v1/development_threshold_sweep.csv",
        BACKBONE_PATH,
        ROOT / "research/metric_adapter.py",
        ROOT / "research/calibration.py",
        Path(__file__).resolve(),
    ]
    input_paths = fit_paths + validation_paths + other_paths
    missing = [str(path) for path in input_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing ablation inputs:\n" + "\n".join(missing))

    variants = {
        name: [{"name": feature, "transform": SUPPORTED_SCHEMA[feature]} for feature in features]
        for name, features in VARIANTS.items()
    }
    lock = {
        "experiment_id": "adapter_feature_ablation_exploratory_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "exploratory; validation outcomes for the full adapter and global baseline were previously inspected",
        "purpose": "estimate the incremental contribution of pair-statistic, image-quality, and interaction feature groups in the current frozen-backbone 1:1 adapter",
        "research_scope": "1:1 face verification; frozen buffalo_l backbone; no change to the thesis topic or primary experiment",
        "validation_role": "previously evaluated internal identity-disjoint SurvFace cohort; ablation results are exploratory, not independent confirmation",
        "data_partitions": {
            "fit": "600 SurvFace training identities; existing fit split",
            "threshold_calibration": "600 disjoint SurvFace training identities; existing calibration split",
            "evaluation": "600 additional SurvFace training identities; existing internal validation cohort",
            "evaluation_identities_used_for_fit_or_threshold_selection": False,
        },
        "alpha": ALPHA,
        "threshold_policy": "select per-variant threshold on the same calibration identities to maximize TAR subject to calibration FMR <= alpha; report empirical validation FMR and TAR without recalibration",
        "variants": variants,
        "primary_contrast": "full_12_minus_cosine_plus_pair_statistics; this estimates the added value of image-quality measurements and their interactions over the original score and pair statistics",
        "secondary_contrasts": list(CONTRASTS),
        "uncertainty": {
            "method": "paired identity-cluster bootstrap; frozen models and thresholds",
            "replicates": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
            "intervals": "two-sided percentile 95% for TAR/FMR and paired TAR differences; one-sided 95% percentile upper bound for FMR",
            "multiplicity": "contrast intervals are exploratory and unadjusted for multiple comparisons",
        },
        "limits": [
            "The full adapter and global validation outcomes were inspected before this feature ablation was planned.",
            "The validation identities come from the same SurvFace training source; this is not external-domain confirmation.",
            "Do not select a final feature set from these validation results and then report the same cohort as independent confirmation.",
            "Bootstrap intervals condition on each fitted model and calibration threshold.",
        ],
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in input_paths},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "protocol_lock.json").write_text(
        json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fit_rows = load_metric_rows(FIT_DIR, "dev")
    calibration_rows = load_metric_rows(FIT_DIR, "test", split_override="dev")
    validation_rows = load_metric_rows(VALIDATION_DIR, "test", split_override="test")
    fit_ids = {identity for row in fit_rows for identity in (row.ref_identity, row.probe_identity)}
    calibration_ids = {
        identity for row in calibration_rows for identity in (row.ref_identity, row.probe_identity)
    }
    validation_ids = {
        identity for row in validation_rows for identity in (row.ref_identity, row.probe_identity)
    }
    for name, ids in (("fit", fit_ids), ("calibration", calibration_ids), ("validation", validation_ids)):
        if "" in ids:
            raise RuntimeError(f"Empty identity found in {name} rows")
    if fit_ids & calibration_ids or fit_ids & validation_ids or calibration_ids & validation_ids:
        raise RuntimeError("Identity overlap detected across fit, calibration, and validation splits")
    if len(validation_ids) != EXPECTED_VALIDATION_IDS:
        raise RuntimeError(f"Expected {EXPECTED_VALIDATION_IDS} validation identities; found {len(validation_ids)}")
    if len(validation_rows) != EXPECTED_VALIDATION_PAIRS:
        raise RuntimeError(f"Expected {EXPECTED_VALIDATION_PAIRS} validation pairs; found {len(validation_rows)}")

    official_ids: set[str] = set()
    for row in read_csv(FIT_DIR / "test_pairs.csv"):
        official_ids.update((row["reference_identity"], row["probe_identity"]))
    if validation_ids & official_ids:
        raise RuntimeError("Validation identities overlap the official SurvFace verification identities")

    if any(not row.processed for row in validation_rows):
        raise RuntimeError("This analysis protocol expects all internal validation pairs to be processed")

    calibration_trials = rows_to_trials(calibration_rows)
    global_cal = select_threshold(calibration_trials, ALPHA, end_to_end=True)
    if abs(global_cal["selected_threshold"] - EXPECTED_GLOBAL_THRESHOLD) > 1e-9:
        raise RuntimeError("Global threshold no longer matches the frozen 0.50% candidate")

    models: dict[str, MetricAdapter] = {}
    thresholds: dict[str, dict[str, Any]] = {}
    probabilities: dict[str, np.ndarray] = {}
    for name, features in VARIANTS.items():
        specs = [(feature, SUPPORTED_SCHEMA[feature]) for feature in features]
        model = fit_metric_adapter(fit_rows, feature_specs=specs)
        calibration = calibrate_metric_adapter(
            calibration_rows, model, alpha=ALPHA, end_to_end=True,
        )
        models[name] = model
        thresholds[name] = calibration
        probabilities[name] = model.predict_proba(validation_rows)

    full_calibration_threshold = thresholds["full_12"]["accept_threshold"]
    if abs(full_calibration_threshold - EXPECTED_FULL_ADAPTER_THRESHOLD) > 1e-9:
        raise RuntimeError("Full 12-feature threshold no longer matches the frozen candidate")

    frozen_model = load_saved_adapter(FROZEN_ADAPTER_PATH)
    frozen_probabilities = frozen_model.predict_proba(validation_rows)
    full_probability_reproduction_error = float(
        np.max(np.abs(frozen_probabilities - probabilities["full_12"]))
    )
    if full_probability_reproduction_error > 1e-9:
        raise RuntimeError(
            "Re-fitted full_12 variant does not reproduce the frozen model; "
            f"max probability difference={full_probability_reproduction_error}"
        )

    labels = np.fromiter((row.label for row in validation_rows), dtype=np.int8)
    global_scores = np.fromiter((row.score for row in validation_rows), dtype=np.float64)
    global_threshold = float(global_cal["selected_threshold"])
    accepted: dict[str, np.ndarray] = {
        "global_cosine": global_scores >= global_threshold,
    }
    evaluation_scores: dict[str, np.ndarray] = {
        "global_cosine": global_scores,
    }
    for name in VARIANTS:
        threshold = float(thresholds[name]["accept_threshold"])
        accepted[name] = probabilities[name] >= threshold
        evaluation_scores[name] = probabilities[name]

    intervals, contrast_intervals = validation_bootstrap(validation_rows, accepted)
    table_rows: list[dict[str, Any]] = []
    for name in accepted:
        if name == "global_cosine":
            feature_count = 1
            threshold = global_threshold
            calibration_fmr = global_cal["development_FMR"]
            calibration_tar = global_cal["development_TAR"]
        else:
            feature_count = len(VARIANTS[name])
            threshold = float(thresholds[name]["accept_threshold"])
            calibration_fmr = float(thresholds[name]["development_FMR"])
            calibration_tar = float(thresholds[name]["development_TAR"])
        point = validation_bootstrap_point(validation_rows, accepted[name])
        ci = intervals[name]
        table_rows.append({
            "variant": name,
            "feature_count": feature_count,
            "calibration_threshold": threshold,
            "calibration_FMR": calibration_fmr,
            "calibration_TAR": calibration_tar,
            "validation_AUC": auc_score(labels, evaluation_scores[name]),
            "validation_TAR": point["TAR"],
            "validation_TAR_CI_low_95": ci["TAR_ci_low_95"],
            "validation_TAR_CI_high_95": ci["TAR_ci_high_95"],
            "validation_FMR": point["FMR"],
            "validation_FMR_CI_low_95": ci["FMR_ci_low_95"],
            "validation_FMR_CI_high_95": ci["FMR_ci_high_95"],
            "validation_FMR_upper_95_one_sided": ci["FMR_upper_95_one_sided"],
            "false_accepts": point["false_accepts"],
            "genuine_accepts": point["genuine_accepts"],
        })

    contrast_rows = [
        {"contrast": name, **result}
        for name, result in contrast_intervals.items()
    ]
    write_csv(out_dir / "ablation_metrics.csv", table_rows)
    write_csv(out_dir / "paired_TAR_contrasts.csv", contrast_rows)

    result = {
        "experiment_id": "adapter_feature_ablation_exploratory_v1",
        "status": "completed; exploratory only",
        "validation_identity_count": len(validation_ids),
        "validation_pair_count": len(validation_rows),
        "fit_identity_count": len(fit_ids),
        "calibration_identity_count": len(calibration_ids),
        "fit_calibration_validation_overlap": 0,
        "global_threshold": global_threshold,
        "alpha": ALPHA,
        "full_12_threshold": full_calibration_threshold,
        "full_model_max_probability_reproduction_error": full_probability_reproduction_error,
        "bootstrap_replicates": N_BOOTSTRAP,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "variants": table_rows,
        "paired_TAR_contrasts": contrast_rows,
        "interpretation_guardrail": (
            "These are exploratory feature-group comparisons on a cohort whose full-adapter results "
            "were previously inspected. Do not use them to select a final model and then describe "
            "this cohort as independent confirmation."
        ),
    }
    (out_dir / "ablation_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_report(out_dir / "README.md", result)
    return result


def validation_bootstrap_point(rows: Sequence[Any], accepted: np.ndarray) -> dict[str, float]:
    labels = np.fromiter((row.label for row in rows), dtype=np.int8)
    processed = np.fromiter((row.processed for row in rows), dtype=bool)
    genuine = labels == 1
    impostor = (labels == 0) & processed
    genuine_accepted = genuine & processed & accepted
    false_accepted = impostor & accepted
    return {
        "TAR": float(genuine_accepted.sum() / genuine.sum()),
        "FMR": float(false_accepted.sum() / impostor.sum()),
        "false_accepts": int(false_accepted.sum()),
        "genuine_accepts": int(genuine_accepted.sum()),
    }


def write_report(path: Path, result: dict[str, Any]) -> None:
    lines = [
        "# Exploratory feature ablation for the 12-feature adapter",
        "",
        "This report compares fixed feature groups for the current frozen-backbone 1:1 adapter. "
        "It fits on 600 SurvFace training identities, calibrates on a disjoint 600 identities "
        "at development FMR target 0.50%, and evaluates on 600 additional identity-disjoint "
        "SurvFace training identities.",
        "",
        "**Interpretation limit:** the full-adapter and global-baseline results on this validation "
        "cohort had already been inspected before this feature ablation was planned. Treat all "
        "ablation results as exploratory. They are not independent confirmation and must not be "
        "used to select a final feature set while claiming the same cohort is untouched.",
        "",
        "All model variants use the same fitting identities, calibration identities, logistic "
        "regression settings, and threshold-selection rule. Validation thresholds are frozen; "
        "no validation recalibration is performed. Confidence intervals use paired "
        "identity-cluster bootstrap with frozen models and thresholds. The contrast intervals "
        "are unadjusted for multiple comparisons.",
        "",
        f"Full-model probability reproduction error versus the saved 12-feature adapter: "
        f"`{result['full_model_max_probability_reproduction_error']:.3g}`.",
        "",
        "## Validation results",
        "",
        "| Variant | Features | Threshold | Calibration FMR | TAR (95% CI) | FMR | One-sided 95% FMR upper | AUC | False accepts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["variants"]:
        lines.append(
            f"| {row['variant']} | {row['feature_count']} | {row['calibration_threshold']:.6f} "
            f"| {row['calibration_FMR']:.3%} "
            f"| {row['validation_TAR']:.3%} "
            f"[{row['validation_TAR_CI_low_95']:.3%}, {row['validation_TAR_CI_high_95']:.3%}] "
            f"| {row['validation_FMR']:.3%} | {row['validation_FMR_upper_95_one_sided']:.3%} "
            f"| {row['validation_AUC']:.4f} | {row['false_accepts']} |"
        )
    lines.extend([
        "",
        "TAR/FMR values are empirical validation estimates at thresholds selected on the "
        "calibration identities. The listed upper bound is a one-sided 95% identity-cluster "
        "bootstrap percentile bound.",
        "",
        "## Paired TAR contrasts (percentage points)",
        "",
        "| Contrast | Difference | 95% CI |",
        "|---|---:|---:|",
    ])
    for row in result["paired_TAR_contrasts"]:
        lines.append(
            f"| {row['contrast']} | {row['delta_TAR'] * 100:+.3f} "
            f"| [{row['ci_low_95'] * 100:+.3f}, {row['ci_high_95'] * 100:+.3f}] |"
        )
    lines.extend([
        "",
        "The primary descriptive contrast is `full_12_minus_cosine_plus_pair_statistics`; it "
        "estimates the incremental value of the image-quality measurements and their interactions "
        "over cosine similarity and pair statistics. A positive result on this cohort is not, by "
        "itself, proof of a general quality-feature benefit.",
        "",
        "See `protocol_lock.json` for the pre-analysis variant list, thresholds, seeds, and input "
        "hashes; see `ablation_results.json` and the CSV files for machine-readable outputs.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    result = run(args.out_dir)
    print(json.dumps({
        "status": result["status"],
        "out_dir": str(args.out_dir.resolve()),
        "validation_identity_count": result["validation_identity_count"],
        "validation_pair_count": result["validation_pair_count"],
        "full_model_max_probability_reproduction_error": result[
            "full_model_max_probability_reproduction_error"
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
