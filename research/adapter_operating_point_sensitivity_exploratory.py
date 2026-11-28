"""Exploratory fixed-threshold sensitivity analysis for 1:1 face verification.

This evaluates the existing adapter ablation variants at four frozen FMR
operating points. Each threshold is selected on the existing SurvFace
calibration identities, then applied to the already-used identity-disjoint
internal validation cohort. Results are retrospective sensitivity evidence,
not independent confirmation.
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

from research import adapter_feature_ablation_exploratory as ablation  # noqa: E402
from research.calibration import select_threshold  # noqa: E402
from research.metric_adapter import (  # noqa: E402
    calibrate_metric_adapter,
    fit_metric_adapter,
    load_metric_rows,
)

FIT_DIR = ROOT / "research/outputs/survface_calib"
VALIDATION_DIR = ROOT / "research/outputs/survface_identity_validation_v1"
OFFICIAL_DIR = ROOT / "research/outputs/survface_experiment"
OLD_ABLATION_CSV = ROOT / "research/outputs/adapter_feature_ablation_exploratory_v1/ablation_metrics.csv"
FROZEN_ADAPTER_PATH = (
    ROOT / "research/outputs/survface_holdout_adapter_split_v1/adapter/metric_adapter_model.json"
)
OUT_DEFAULT = ROOT / "research/outputs/adapter_operating_point_sensitivity_exploratory_v1"

ALPHAS = (0.001, 0.005, 0.01, 0.02)
N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 20261030
EXPECTED_IDENTITIES = 600
EXPECTED_PAIRS = 6500
EXPECTED_GENUINE = 1500
EXPECTED_IMPOSTOR = 5000
CODE_VERSION = "adapter_operating_point_sensitivity_exploratory.py/1.0.0"

CONTRASTS = {
    "full_12_minus_global_cosine": ("full_12", "global_cosine"),
    "full_12_minus_cosine_plus_pair_statistics": (
        "full_12", "cosine_plus_pair_statistics",
    ),
    "cosine_plus_quality_minus_cosine_only": (
        "cosine_plus_quality", "cosine_only",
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


def identity_set(rows: Sequence[Any]) -> set[str]:
    return {
        identity
        for row in rows
        for identity in (row.ref_identity, row.probe_identity)
        if identity
    }


def point_metrics(rows: Sequence[Any], decisions: np.ndarray) -> dict[str, Any]:
    labels = np.fromiter((row.label for row in rows), dtype=np.int8)
    processed = np.fromiter((row.processed for row in rows), dtype=bool)
    genuine = labels == 1
    impostor_scored = (labels == 0) & processed
    genuine_accepts = genuine & processed & decisions
    false_accepts = impostor_scored & decisions
    return {
        "validation_TAR": float(genuine_accepts.sum() / genuine.sum()),
        "validation_FMR": float(false_accepts.sum() / impostor_scored.sum()),
        "true_accepts": int(genuine_accepts.sum()),
        "genuine_trials": int(genuine.sum()),
        "false_accepts": int(false_accepts.sum()),
        "impostor_trials": int(impostor_scored.sum()),
        "genuine_processing_failures": int((genuine & ~processed).sum()),
        "impostor_processing_failures": int(((labels == 0) & ~processed).sum()),
    }


def cluster_bootstrap(
    rows: Sequence[Any],
    decision_matrix: np.ndarray,
    record_keys: Sequence[tuple[float, str]],
    *,
    replicates: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[dict[tuple[float, str], dict[str, float]], list[dict[str, Any]]]:
    identities = sorted(identity_set(rows))
    id_index = {identity: index for index, identity in enumerate(identities)}
    ref = np.fromiter((id_index[row.ref_identity] for row in rows), dtype=np.int32)
    probe = np.fromiter((id_index[row.probe_identity] for row in rows), dtype=np.int32)
    labels = np.fromiter((row.label for row in rows), dtype=np.int8)
    processed = np.fromiter((row.processed for row in rows), dtype=bool)
    genuine = labels == 1
    impostor_scored = (labels == 0) & processed

    if not np.all(ref[genuine] == probe[genuine]):
        raise RuntimeError("A genuine validation pair has inconsistent identities")
    if int(genuine.sum()) == 0 or int(impostor_scored.sum()) == 0:
        raise RuntimeError("Validation requires genuine and scored impostor pairs")
    if decision_matrix.shape != (len(record_keys), len(rows)):
        raise RuntimeError("Decision matrix dimensions do not match records and pairs")

    decision_float = decision_matrix.astype(np.float64, copy=False)
    genuine_decisions = decision_float[:, genuine]
    impostor_decisions = decision_float[:, impostor_scored]
    tar_samples = np.empty((len(record_keys), replicates), dtype=np.float64)
    fmr_samples = np.empty((len(record_keys), replicates), dtype=np.float64)
    rng = np.random.default_rng(seed)
    valid = 0
    identity_probabilities = np.full(len(identities), 1.0 / len(identities))
    batch_size = 256

    # A multinomial count vector is equivalent to drawing n identities with
    # replacement and counting each identity's multiplicity. Batch matrix
    # multiplication keeps the 5,000 paired bootstrap replicates practical.
    for start in range(0, replicates, batch_size):
        size = min(batch_size, replicates - start)
        sampled_weights = rng.multinomial(
            len(identities), identity_probabilities, size=size
        )
        genuine_weights = sampled_weights[:, ref[genuine]]
        impostor_weights = (
            sampled_weights[:, ref[impostor_scored]]
            * sampled_weights[:, probe[impostor_scored]]
        )
        genuine_denominators = genuine_weights.sum(axis=1, dtype=np.float64)
        impostor_denominators = impostor_weights.sum(axis=1, dtype=np.float64)
        usable = (genuine_denominators > 0) & (impostor_denominators > 0)
        if not np.any(usable):
            continue
        tar_batch = genuine_weights[usable] @ genuine_decisions.T
        tar_batch /= genuine_denominators[usable, None]
        fmr_batch = impostor_weights[usable] @ impostor_decisions.T
        fmr_batch /= impostor_denominators[usable, None]
        next_valid = valid + int(usable.sum())
        tar_samples[:, valid:next_valid] = tar_batch.T
        fmr_samples[:, valid:next_valid] = fmr_batch.T
        valid = next_valid

    if valid < int(0.99 * replicates):
        raise RuntimeError(f"Too few valid bootstrap replicates: {valid}/{replicates}")
    tar_samples = tar_samples[:, :valid]
    fmr_samples = fmr_samples[:, :valid]

    intervals: dict[tuple[float, str], dict[str, float]] = {}
    key_index = {key: index for index, key in enumerate(record_keys)}
    for key, index in key_index.items():
        tar_low, tar_high = np.quantile(tar_samples[index], [0.025, 0.975])
        fmr_low, fmr_high = np.quantile(fmr_samples[index], [0.025, 0.975])
        intervals[key] = {
            "TAR_ci_low_95": float(tar_low),
            "TAR_ci_high_95": float(tar_high),
            "FMR_ci_low_95": float(fmr_low),
            "FMR_ci_high_95": float(fmr_high),
            "FMR_upper_95_one_sided": float(np.quantile(fmr_samples[index], 0.95)),
            "bootstrap_replicates": valid,
        }

    contrast_rows: list[dict[str, Any]] = []
    for alpha in ALPHAS:
        for name, (left, right) in CONTRASTS.items():
            left_index = key_index[(alpha, left)]
            right_index = key_index[(alpha, right)]
            delta_samples = tar_samples[left_index] - tar_samples[right_index]
            low, high = np.quantile(delta_samples, [0.025, 0.975])
            left_point = point_metrics(rows, decision_matrix[left_index])
            right_point = point_metrics(rows, decision_matrix[right_index])
            contrast_rows.append({
                "alpha_target": alpha,
                "contrast": name,
                "delta_TAR": left_point["validation_TAR"] - right_point["validation_TAR"],
                "delta_TAR_ci_low_95": float(low),
                "delta_TAR_ci_high_95": float(high),
                "bootstrap_replicates": valid,
                "multiplicity_adjusted": False,
            })
    return intervals, contrast_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write an empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out_dir: Path = OUT_DEFAULT) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty directory: {out_dir}")

    fit_paths = [
        FIT_DIR / name for name in (
            "dev_pairs.csv", "dev_scores.csv", "dev_image_features.csv",
            "dev_embeddings.npy", "dev_identities.csv", "test_pairs.csv",
            "test_scores.csv", "test_image_features.csv", "test_embeddings.npy",
            "test_identities.csv",
        )
    ]
    validation_paths = [
        VALIDATION_DIR / name for name in (
            "test_pairs.csv", "test_scores.csv", "test_image_features.csv",
            "test_embeddings.npy", "test_identities.csv", "protocol_lock.json",
        )
    ]
    input_paths = fit_paths + validation_paths + [
        OFFICIAL_DIR / "test_pairs.csv",
        OLD_ABLATION_CSV,
        FROZEN_ADAPTER_PATH,
        ROOT / "research/metric_adapter.py",
        ROOT / "research/calibration.py",
        ROOT / "research/adapter_feature_ablation_exploratory.py",
        Path(__file__).resolve(),
    ]
    missing = [str(path) for path in input_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing sensitivity-analysis inputs:\n" + "\n".join(missing))

    fit_rows = load_metric_rows(FIT_DIR, "dev")
    calibration_rows = load_metric_rows(FIT_DIR, "test", split_override="dev")
    validation_rows = load_metric_rows(VALIDATION_DIR, "test", split_override="test")
    fit_ids = identity_set(fit_rows)
    calibration_ids = identity_set(calibration_rows)
    validation_ids = identity_set(validation_rows)
    if len(fit_ids) != EXPECTED_IDENTITIES or len(calibration_ids) != EXPECTED_IDENTITIES:
        raise RuntimeError("Expected 600 identities in both fitting and calibration partitions")
    if len(validation_ids) != EXPECTED_IDENTITIES:
        raise RuntimeError(f"Expected 600 validation identities; found {len(validation_ids)}")
    if fit_ids & calibration_ids or fit_ids & validation_ids or calibration_ids & validation_ids:
        raise RuntimeError("Identity overlap found across fit, calibration, and validation")
    if len(validation_rows) != EXPECTED_PAIRS:
        raise RuntimeError(f"Expected {EXPECTED_PAIRS} validation pairs; found {len(validation_rows)}")
    if sum(row.label == 1 for row in validation_rows) != EXPECTED_GENUINE:
        raise RuntimeError("Validation genuine-pair count differs from the locked protocol")
    if sum(row.label == 0 for row in validation_rows) != EXPECTED_IMPOSTOR:
        raise RuntimeError("Validation impostor-pair count differs from the locked protocol")
    if any(row.split != "dev" for row in fit_rows + calibration_rows):
        raise RuntimeError("Fit and threshold selection must use development rows")

    validation_lock = json.loads((VALIDATION_DIR / "protocol_lock.json").read_text(encoding="utf-8"))
    if validation_lock.get("threshold_selection_used_new_validation_scores") is not False:
        raise RuntimeError("Validation protocol lock does not confirm score-blind selection")
    if validation_lock.get("pair_protocol", {}).get("pair_report", {}).get("validated") is not True:
        raise RuntimeError("Validation pair protocol is not marked as validated")
    official_ids = {
        identity
        for row in read_csv(OFFICIAL_DIR / "test_pairs.csv")
        for identity in (row["reference_identity"], row["probe_identity"])
    }
    if validation_ids & official_ids:
        raise RuntimeError("Internal validation identities overlap the official SurvFace test set")

    old_ablation = {
        row["variant"]: float(row["calibration_threshold"])
        for row in read_csv(OLD_ABLATION_CSV)
    }
    global_trials = ablation.rows_to_trials(calibration_rows)
    global_scores = np.fromiter((row.score for row in validation_rows), dtype=np.float64)
    labels = np.fromiter((row.label for row in validation_rows), dtype=np.int8)
    validation_scores: dict[str, np.ndarray] = {"global_cosine": global_scores}
    calibrations: dict[tuple[float, str], dict[str, Any]] = {}
    models: dict[str, Any] = {}

    for variant, features in ablation.VARIANTS.items():
        feature_specs = [(name, ablation.SUPPORTED_SCHEMA[name]) for name in features]
        model = fit_metric_adapter(fit_rows, feature_specs=feature_specs)
        models[variant] = model
        validation_scores[variant] = model.predict_proba(validation_rows)

    for alpha in ALPHAS:
        global_result = select_threshold(global_trials, alpha, end_to_end=True)
        calibrations[(alpha, "global_cosine")] = global_result
        for variant, model in models.items():
            calibrations[(alpha, variant)] = calibrate_metric_adapter(
                calibration_rows, model, alpha=alpha, end_to_end=True,
            )

    expected_global_005 = float(
        validation_lock["predeclared_thresholds"]["global_cosine"]
    )
    if abs(calibrations[(0.005, "global_cosine")]["selected_threshold"] - expected_global_005) > 1e-9:
        raise RuntimeError("Recomputed global 0.5% threshold differs from the validation protocol lock")

    frozen_full = ablation.load_saved_adapter(FROZEN_ADAPTER_PATH)
    full_reproduction_error = float(np.max(np.abs(
        frozen_full.predict_proba(validation_rows) - validation_scores["full_12"]
    )))
    if full_reproduction_error > 1e-9:
        raise RuntimeError(
            "Refitted full_12 model does not reproduce the saved frozen adapter: "
            f"max probability error={full_reproduction_error}"
        )
    for variant in ablation.VARIANTS:
        if abs(calibrations[(0.005, variant)]["accept_threshold"] - old_ablation[variant]) > 1e-9:
            raise RuntimeError(f"0.5% threshold changed for existing ablation variant {variant}")

    records: list[dict[str, Any]] = []
    record_keys: list[tuple[float, str]] = []
    decisions: list[np.ndarray] = []
    for alpha in ALPHAS:
        for variant in ("global_cosine", *ablation.VARIANTS.keys()):
            calibration = calibrations[(alpha, variant)]
            threshold = float(
                calibration["selected_threshold"]
                if variant == "global_cosine"
                else calibration["accept_threshold"]
            )
            scores = validation_scores[variant]
            processed = np.fromiter((row.processed for row in validation_rows), dtype=bool)
            accepted = processed & np.isfinite(scores) & (scores >= threshold)
            point = point_metrics(validation_rows, accepted)
            if variant == "global_cosine":
                calibration_fmr = float(calibration["development_FMR"])
                calibration_tar = float(calibration["development_TAR"])
                feature_count = 1
            else:
                calibration_fmr = float(calibration["development_FMR"])
                calibration_tar = float(calibration["development_TAR"])
                feature_count = len(ablation.VARIANTS[variant])
            key = (alpha, variant)
            record_keys.append(key)
            decisions.append(accepted)
            records.append({
                "alpha_target": alpha,
                "variant": variant,
                "feature_count": feature_count,
                "frozen_threshold": threshold,
                "calibration_FMR": calibration_fmr,
                "calibration_TAR": calibration_tar,
                "validation_AUC": ablation.auc_score(labels, scores),
                **point,
                "validation_TAR_ci_low_95": "",
                "validation_TAR_ci_high_95": "",
                "validation_FMR_ci_low_95": "",
                "validation_FMR_ci_high_95": "",
                "validation_FMR_upper_95_one_sided": "",
            })

    decision_matrix = np.vstack(decisions)
    intervals, contrasts = cluster_bootstrap(validation_rows, decision_matrix, record_keys)
    for record, key in zip(records, record_keys):
        confidence = intervals[key]
        record["validation_TAR_ci_low_95"] = confidence["TAR_ci_low_95"]
        record["validation_TAR_ci_high_95"] = confidence["TAR_ci_high_95"]
        record["validation_FMR_ci_low_95"] = confidence["FMR_ci_low_95"]
        record["validation_FMR_ci_high_95"] = confidence["FMR_ci_high_95"]
        record["validation_FMR_upper_95_one_sided"] = confidence["FMR_upper_95_one_sided"]

    lock = {
        "experiment_id": "adapter_operating_point_sensitivity_exploratory_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code_version": CODE_VERSION,
        "status": "exploratory retrospective sensitivity analysis",
        "research_scope": "1:1 face verification; existing frozen-backbone adapter and fixed feature variants",
        "purpose": "measure how TAR and FMR change across four source-calibrated operating points using existing SurvFace data",
        "partitions": {
            "fit": "existing 600-identity SurvFace fitting split",
            "threshold_calibration": "existing disjoint 600-identity SurvFace calibration split",
            "evaluation": "existing 600-identity identity-disjoint internal validation cohort",
            "fit_calibration_validation_overlap": 0,
            "evaluation_source": "QMUL-SurvFace training source; not external validation",
        },
        "alpha_targets": [{"alpha": alpha, "label": f"{alpha * 100:g}%"} for alpha in ALPHAS],
        "primary_operating_point": "1.0% source calibration FMR target",
        "candidate_operating_point": "0.5% source calibration FMR target",
        "sensitivity_operating_points": ["0.1%", "2.0%"],
        "variants": {
            "global_cosine": ["cosine similarity"],
            **{name: names for name, names in ablation.VARIANTS.items()},
        },
        "threshold_rule": "maximize source-calibration TAR subject to empirical source-calibration FMR <= alpha; conservative highest-threshold tie rule",
        "evaluation_rule": "accept iff processed score >= frozen threshold; failed genuine trials count as non-accepts for TAR; failed impostor trials are excluded from FMR denominator and counted separately",
        "uncertainty": {
            "method": "paired identity-cluster bootstrap conditioning on fitted models and source-calibration thresholds",
            "replicates": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
            "intervals": "two-sided percentile 95% for TAR/FMR and paired TAR deltas; one-sided percentile 95% upper bound for FMR",
            "multiplicity_adjustment": "none; contrasts are exploratory",
        },
        "retrospective_limit": "The internal validation cohort and the 0.5% global/full-adapter results were previously evaluated. This sweep is not an untouched confirmatory test, does not select a final variant, and does not establish external generalization.",
        "full_12_saved_model_max_probability_difference": full_reproduction_error,
        "validation_processing_failures": {
            "genuine": sum(row.label == 1 and not row.processed for row in validation_rows),
            "impostor": sum(row.label == 0 and not row.processed for row in validation_rows),
        },
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in input_paths},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "operating_point_metrics.csv", records)
    write_csv(out_dir / "paired_TAR_contrasts.csv", contrasts)
    (out_dir / "protocol_lock.json").write_text(
        json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = {
        "experiment_id": lock["experiment_id"],
        "status": "completed; exploratory retrospective sensitivity analysis",
        "scope": lock["research_scope"],
        "operating_points": len(ALPHAS),
        "variants_including_global": 1 + len(ablation.VARIANTS),
        "metric_rows": len(records),
        "paired_contrast_rows": len(contrasts),
        "validation_identities": len(validation_ids),
        "validation_pairs": len(validation_rows),
        "bootstrap_replicates": N_BOOTSTRAP,
        "external_dataset_added": False,
        "outputs": ["operating_point_metrics.csv", "paired_TAR_contrasts.csv", "protocol_lock.json", "README.md", "summary.json"],
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_readme(out_dir / "README.md", records, contrasts, lock)
    return {**summary, "out_dir": str(out_dir)}


def write_readme(
    path: Path,
    records: Sequence[dict[str, Any]],
    contrasts: Sequence[dict[str, Any]],
    lock: dict[str, Any],
) -> None:
    lines = [
        "# 1:1 adapter operating-point sensitivity (exploratory)",
        "",
        "This analysis evaluates the existing adapter variants as forced-decision 1:1 face verification. Thresholds are selected on the existing SurvFace calibration identities and frozen before applying them to the existing identity-disjoint internal validation cohort.",
        "",
        "**Interpretation limit:** the validation cohort and the 0.5% global/full-adapter result were inspected earlier. This is retrospective sensitivity evidence, not independent confirmation. It does not add a benchmark, change the thesis topic, or select a final feature variant.",
        "",
        "The 1.0% target is the primary operating point in this sweep; 0.5% is the existing candidate point. The 0.1% and 2.0% rows are sensitivity points. FMR on the validation cohort may differ from the source calibration target; thresholds were not adjusted using validation outcomes.",
        "",
        "## Fixed-threshold results",
        "",
        "| Alpha target | Variant | Threshold | Calibration FMR | Validation TAR (95% CI) | Validation FMR (95% CI) | FMR upper 95% | AUC | FA / impostor trials |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        lines.append(
            f"| {row['alpha_target']:.1%} | {row['variant']} | {row['frozen_threshold']:.9f} "
            f"| {row['calibration_FMR']:.3%} "
            f"| {row['validation_TAR']:.3%} [{row['validation_TAR_ci_low_95']:.3%}, {row['validation_TAR_ci_high_95']:.3%}] "
            f"| {row['validation_FMR']:.3%} [{row['validation_FMR_ci_low_95']:.3%}, {row['validation_FMR_ci_high_95']:.3%}] "
            f"| {row['validation_FMR_upper_95_one_sided']:.3%} "
            f"| {row['validation_AUC']:.4f} | {row['false_accepts']} / {row['impostor_trials']} |"
        )
    lines.extend([
        "",
        "## Paired TAR contrasts",
        "",
        "Positive values favor the first method in the contrast. Confidence intervals are paired by identity-cluster bootstrap, conditional on fitted models and frozen thresholds; intervals are unadjusted across comparisons.",
        "",
        "| Alpha target | Contrast | Δ TAR | 95% CI |",
        "|---:|---|---:|---:|",
    ])
    for row in contrasts:
        lines.append(
            f"| {row['alpha_target']:.1%} | {row['contrast']} | {row['delta_TAR']:+.3%} "
            f"| [{row['delta_TAR_ci_low_95']:+.3%}, {row['delta_TAR_ci_high_95']:+.3%}] |"
        )
    lines.extend([
        "",
        "## Protocol notes",
        "",
        f"- Validation pair protocol: {EXPECTED_GENUINE} genuine and {EXPECTED_IMPOSTOR} impostor attempts ({EXPECTED_PAIRS} total). Processing failures, if any, are subsets of these attempts.",
        "- Genuine processing failures remain in the TAR denominator and count as non-accepts. Failed impostor processing is excluded from the FMR denominator and reported in the lock file.",
        f"- Bootstrap: {N_BOOTSTRAP:,} identity-cluster replicates, seed {BOOTSTRAP_SEED}; intervals condition on each fitted model and calibration threshold.",
        "- Input hashes and the frozen selection rule are recorded in `protocol_lock.json`.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    result = run(args.out_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
