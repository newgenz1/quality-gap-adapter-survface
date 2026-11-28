"""Exploratory symmetric-quality adapter comparison on frozen SurvFace cohorts.

This is a new experiment version. It does not modify the existing adapter or
result folders. Existing internal validation outcomes were previously viewed,
so this run is exploratory rather than confirmatory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.evaluate_survface_identity_validation import bootstrap, load_adapter
from research.metric_adapter import (
    MetricAdapter,
    calibrate_metric_adapter,
    fit_metric_adapter,
    load_metric_rows,
)


OUT = ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2"
FIT_DIR = ROOT / "research/outputs/survface_calib"
OLD_MODEL_PATH = ROOT / (
    "research/outputs/survface_holdout_adapter_split_v1/adapter/"
    "metric_adapter_model.json"
)
FIRST_COHORT = ROOT / "research/outputs/survface_identity_validation_v1"
SECOND_COHORT = ROOT / "research/outputs/survface_ablation_validation_v1"
ALPHA = 0.005
FMR_LIMIT = 0.01
BOOTSTRAPS = 5000
BOOTSTRAP_SEED = 20261028
FIT_SEED = 20260727

SYMMETRIC_FEATURES = [
    ("similarity_score", "raw"),
    ("embedding_l2_distance", "raw"),
    ("embedding_abs_diff_mean", "raw"),
    ("embedding_abs_diff_std", "raw"),
    ("embedding_abs_diff_max", "raw"),
    ("embedding_product_mean", "raw"),
    ("embedding_product_std", "raw"),
    ("similarity_x_log_pair_blur_mean", "raw"),
    ("l2_x_log_pair_blur_mean", "raw"),
    ("pair_blur_mean", "log1p"),
    ("pair_brightness_mean", "raw"),
    ("pair_contrast_mean", "raw"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def as_float(value: str | None) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def pair_mean(left: float, right: float) -> float:
    valid = [value for value in (left, right) if math.isfinite(value)]
    return float(np.mean(valid)) if valid else float("nan")


def prepare_rows(
    directory: Path,
    split: str,
    *,
    mode: str,
    split_override: str | None = None,
) -> list[Any]:
    """Add pair-mean quality, or reverse probe quality for a swap diagnostic."""
    rows = load_metric_rows(directory, split, split_override=split_override)
    scores = {row["pair_id"]: row for row in read_csv(directory / f"{split}_scores.csv")}
    images = {
        row["feature_id"]: row
        for row in read_csv(directory / f"{split}_image_features.csv")
    }
    output = []
    for row in rows:
        score_row = scores[row.pair_id]
        ref = images[score_row["reference_feature_id"]]
        probe = images[score_row["probe_feature_id"]]
        ref_q = tuple(as_float(ref[name]) for name in ("blur_score", "brightness", "contrast"))
        probe_q = tuple(as_float(probe[name]) for name in ("blur_score", "brightness", "contrast"))
        features = dict(row.features)

        if mode in {"pair_mean", "pair_mean_reverse"}:
            if mode == "pair_mean_reverse":
                ref_q, probe_q = probe_q, ref_q
            blur, brightness, contrast = (
                pair_mean(ref_q[i], probe_q[i]) for i in range(3)
            )
            features["pair_blur_mean"] = blur
            features["pair_brightness_mean"] = brightness
            features["pair_contrast_mean"] = contrast
            log_blur = math.log1p(max(blur, 0.0)) if math.isfinite(blur) else float("nan")
            features["similarity_x_log_pair_blur_mean"] = row.score * log_blur
            l2 = features.get("embedding_l2_distance", float("nan"))
            features["l2_x_log_pair_blur_mean"] = l2 * log_blur
        elif mode == "reverse_probe":
            blur, brightness, contrast = ref_q
            features["probe_blur_score"] = blur
            features["probe_brightness"] = brightness
            features["probe_contrast"] = contrast
            log_blur = math.log1p(max(blur, 0.0)) if math.isfinite(blur) else float("nan")
            features["similarity_x_log_blur"] = row.score * log_blur
            l2 = features.get("embedding_l2_distance", float("nan"))
            features["l2_x_log_blur"] = l2 * log_blur
        elif mode != "original":
            raise ValueError(f"Unknown feature mode: {mode}")

        output.append(replace(row, features=features))
    return output


def point_metrics(rows: list[Any], accepted: np.ndarray) -> dict[str, float | int]:
    genuine = np.asarray([row.label == 1 for row in rows], dtype=bool)
    impostor = np.asarray([row.label == 0 and row.processed for row in rows], dtype=bool)
    processed_genuine = np.asarray(
        [row.label == 1 and row.processed for row in rows], dtype=bool
    )
    genuine_n = int(genuine.sum())
    impostor_n = int(impostor.sum())
    genuine_accepts = int((genuine & processed_genuine & accepted).sum())
    false_accepts = int((impostor & accepted).sum())
    return {
        "TAR": genuine_accepts / genuine_n if genuine_n else float("nan"),
        "FMR": false_accepts / impostor_n if impostor_n else float("nan"),
        "genuine_accepts": genuine_accepts,
        "genuine_attempts": genuine_n,
        "false_accepts": false_accepts,
        "impostor_attempts": impostor_n,
    }


def compare_variant(
    rows: list[Any],
    global_accept: np.ndarray,
    candidate_accept: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    intervals, paired = bootstrap(
        rows,
        {"global": global_accept, "adapter": candidate_accept},
        n_replicates=BOOTSTRAPS,
        seed=BOOTSTRAP_SEED,
    )
    global_point = point_metrics(rows, global_accept)
    candidate_point = point_metrics(rows, candidate_accept)
    results = {
        "global": {**global_point, **intervals["global"]},
        "adapter": {**candidate_point, **intervals["adapter"]},
        "paired_delta": paired,
    }
    results["adapter"]["passes_fmr_rule"] = bool(
        candidate_point["FMR"] <= FMR_LIMIT
        and intervals["adapter"]["FMR_upper_95_one_sided"] <= FMR_LIMIT
    )
    return results, intervals


def save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def run() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing experiment directory: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)

    # Fit and calibrate only with the existing identity-disjoint development sets.
    fit_rows = prepare_rows(FIT_DIR, "dev", mode="pair_mean", split_override="dev")
    calibration_rows = prepare_rows(
        FIT_DIR, "test", mode="pair_mean", split_override="dev"
    )
    fit_ids = {identity for row in fit_rows for identity in (row.ref_identity, row.probe_identity)}
    calibration_ids = {
        identity for row in calibration_rows for identity in (row.ref_identity, row.probe_identity)
    }
    if fit_ids & calibration_ids:
        raise RuntimeError("Fit and threshold-calibration identities overlap")
    adapter = fit_metric_adapter(
        fit_rows, seed=FIT_SEED, feature_specs=SYMMETRIC_FEATURES
    )
    calibration = calibrate_metric_adapter(calibration_rows, adapter, alpha=ALPHA)
    symmetric_threshold = float(calibration["accept_threshold"])

    first_lock = json.loads((FIRST_COHORT / "protocol_lock.json").read_text(encoding="utf-8"))
    global_threshold = float(first_lock["predeclared_thresholds"]["global_cosine"])
    old_threshold = float(first_lock["predeclared_thresholds"]["quality_aware_metric_adapter"])
    old_adapter = load_adapter(OLD_MODEL_PATH)

    model_path = OUT / "symmetric_adapter_model.json"
    threshold_path = OUT / "symmetric_adapter_threshold.json"
    save_json(model_path, adapter.as_dict())
    save_json(threshold_path, {
        "development_fmr_target": ALPHA,
        "selected_threshold": symmetric_threshold,
        "calibration_fmr": calibration.get("development_FMR"),
        "calibration_tAR": calibration.get("development_TAR"),
        "threshold_policy": "maximize development TAR subject to development FMR <= target",
    })

    input_paths = [
        Path(__file__),
        ROOT / "research/metric_adapter.py",
        ROOT / "research/evaluate_survface_identity_validation.py",
        OLD_MODEL_PATH,
        FIT_DIR / "dev_scores.csv",
        FIT_DIR / "dev_image_features.csv",
        FIT_DIR / "dev_embeddings.npy",
        FIT_DIR / "test_scores.csv",
        FIT_DIR / "test_image_features.csv",
        FIT_DIR / "test_embeddings.npy",
        FIRST_COHORT / "protocol_lock.json",
        SECOND_COHORT / "protocol_lock.json",
    ]
    for folder in (FIRST_COHORT, SECOND_COHORT):
        input_paths.extend(
            folder / name
            for name in (
                "test_scores.csv", "test_image_features.csv", "test_embeddings.npy",
                "test_pairs.csv", "test_identities.csv",
            )
        )
    hashes = {str(path): sha256(path) for path in input_paths}
    lock = {
        "experiment_id": "survface_symmetric_adapter_exploratory_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "exploratory; validation cohort results were inspected in earlier experiments",
        "research_scope": "1:1 face verification; frozen backbone; new symmetric 12-feature adapter variant",
        "feature_definition": "same seven symmetric pair embedding features; pair-mean blur, brightness, and contrast; similarity and L2 interactions with pair-mean blur",
        "fitting_identity_count": 600,
        "threshold_calibration_identity_count": 600,
        "development_fmr_target": ALPHA,
        "symmetric_adapter_threshold": symmetric_threshold,
        "global_cosine_threshold": global_threshold,
        "original_adapter_threshold": old_threshold,
        "validation_cohorts": [FIRST_COHORT.name, SECOND_COHORT.name],
        "criterion": "report TAR and identity-cluster bootstrap intervals; candidate meets FMR rule only if point FMR and one-sided 95% upper bound are both <= 1%",
        "bootstrap": {"replicates": BOOTSTRAPS, "seed": BOOTSTRAP_SEED, "unit": "identity cluster"},
        "selection_caveat": "This is a model-form sensitivity analysis on previously inspected internal cohorts. It is not confirmatory or external validation.",
        "input_sha256": hashes,
        "frozen_outputs": [str(model_path), str(threshold_path)],
    }
    lock_path = OUT / "protocol_lock.json"
    save_json(lock_path, lock)

    # Only now load validation feature rows and score the frozen variant.
    metrics: list[dict[str, Any]] = []
    order_rows: list[dict[str, Any]] = []
    pairwise_rows: list[dict[str, Any]] = []
    cohort_dirs = {FIRST_COHORT.name: FIRST_COHORT, SECOND_COHORT.name: SECOND_COHORT}
    for cohort_name, directory in cohort_dirs.items():
        rows = prepare_rows(directory, "test", mode="original", split_override="test")
        symmetric_rows = prepare_rows(directory, "test", mode="pair_mean", split_override="test")
        symmetric_reverse_rows = prepare_rows(
            directory, "test", mode="pair_mean_reverse", split_override="test"
        )
        reverse_rows = prepare_rows(directory, "test", mode="reverse_probe", split_override="test")
        processed = np.asarray([row.processed for row in rows], dtype=bool)
        global_accept = np.asarray([row.score >= global_threshold for row in rows]) & processed
        old_probs = old_adapter.predict_proba(rows)
        old_accept = (old_probs >= old_threshold) & processed
        symmetric_probs = adapter.predict_proba(symmetric_rows)
        symmetric_reverse_probs = adapter.predict_proba(symmetric_reverse_rows)
        symmetric_accept = (symmetric_probs >= symmetric_threshold) & processed

        for name, decisions in (("original_adapter", old_accept), ("symmetric_adapter", symmetric_accept)):
            comparison, _ = compare_variant(rows, global_accept, decisions)
            for method in ("global", "adapter"):
                result = comparison[method]
                row = {
                    "cohort": cohort_name,
                    "method": "global_cosine" if method == "global" else name,
                    "TAR": result["TAR"],
                    "TAR_ci_low_95": result["TAR_ci_low_95_two_sided"],
                    "TAR_ci_high_95": result["TAR_ci_high_95_two_sided"],
                    "FMR": result["FMR"],
                    "FMR_upper_95_one_sided": result["FMR_upper_95_one_sided"],
                    "genuine_accepts": result["genuine_accepts"],
                    "genuine_attempts": result["genuine_attempts"],
                    "false_accepts": result["false_accepts"],
                    "impostor_attempts": result["impostor_attempts"],
                    "passes_FMR_rule": result.get("passes_fmr_rule", ""),
                    "threshold": global_threshold if method == "global" else (
                        old_threshold if name == "original_adapter" else symmetric_threshold
                    ),
                }
                if method == "adapter":
                    row.update({
                        "delta_TAR_vs_global": comparison["paired_delta"][
                            "paired_TAR_delta_adapter_minus_global"
                        ],
                        "delta_TAR_ci_low_95": comparison["paired_delta"][
                            "paired_TAR_delta_ci_low_95_two_sided"
                        ],
                        "delta_TAR_ci_high_95": comparison["paired_delta"][
                            "paired_TAR_delta_ci_high_95_two_sided"
                        ],
                    })
                metrics.append(row)

        _, original_vs_symmetric = bootstrap(
            rows,
            {"global": old_accept, "adapter": symmetric_accept},
            n_replicates=BOOTSTRAPS,
            seed=BOOTSTRAP_SEED,
        )
        pairwise_rows.append({
            "cohort": cohort_name,
            "contrast": "symmetric_adapter_minus_original_adapter",
            "delta_TAR": point_metrics(rows, symmetric_accept)["TAR"]
            - point_metrics(rows, old_accept)["TAR"],
            "delta_TAR_ci_low_95": original_vs_symmetric[
                "paired_TAR_delta_ci_low_95_two_sided"
            ],
            "delta_TAR_ci_high_95": original_vs_symmetric[
                "paired_TAR_delta_ci_high_95_two_sided"
            ],
            "bootstrap_replicates": original_vs_symmetric["valid_replicates"],
        })

        reverse_probs = old_adapter.predict_proba(reverse_rows)
        probability_delta = np.abs(old_probs - reverse_probs)
        flips = (old_probs >= old_threshold) != (reverse_probs >= old_threshold)
        order_rows.append({
            "cohort": cohort_name,
            "pairs": len(rows),
            "decision_flips_after_reversal": int(flips.sum()),
            "median_absolute_probability_change": float(np.median(probability_delta)),
            "p95_absolute_probability_change": float(np.quantile(probability_delta, 0.95)),
            "max_absolute_probability_change": float(np.max(probability_delta)),
            "symmetric_variant_max_probability_change_after_reversal": float(
                np.max(np.abs(symmetric_probs - symmetric_reverse_probs))
            ),
        })

    metrics_path = OUT / "validation_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        fields = list(dict.fromkeys(key for row in metrics for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(metrics)
    order_path = OUT / "pair_order_sensitivity.csv"
    with order_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(order_rows[0]))
        writer.writeheader()
        writer.writerows(order_rows)
    pairwise_path = OUT / "adapter_pairwise_contrasts.csv"
    with pairwise_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairwise_rows[0]))
        writer.writeheader()
        writer.writerows(pairwise_rows)

    changed_inputs = [path for path, digest in hashes.items() if sha256(Path(path)) != digest]
    if changed_inputs:
        raise RuntimeError(f"Inputs changed during evaluation: {changed_inputs}")

    report_path = OUT / "REPORT.md"
    report_path.write_text(
        "# Symmetric-quality adapter exploratory comparison\n\n"
        "The new adapter replaces probe-only quality measurements with the mean quality of both images and uses pair-mean blur in the interaction terms. It was fitted on the existing fitting identities and calibrated on the separate development identities. The two validation cohorts were previously inspected, so this is a sensitivity analysis, not confirmation.\n\n"
        "The report compares the original adapter, the symmetric variant, and global cosine at the frozen 0.50% development-FMR operating point. See `validation_metrics.csv` for point estimates and identity-cluster bootstrap intervals, `adapter_pairwise_contrasts.csv` for the direct paired comparison, and `pair_order_sensitivity.csv` for the order-swap diagnostic.\n",
        encoding="utf-8",
    )
    manifest = {
        "experiment_id": lock["experiment_id"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_lock": str(lock_path),
        "model": str(model_path),
        "threshold": str(threshold_path),
        "metrics": str(metrics_path),
        "pair_order_sensitivity": str(order_path),
        "pairwise_contrasts": str(pairwise_path),
        "report": str(report_path),
        "status": "completed exploratory analysis; no prior model or result files modified",
    }
    save_json(OUT / "manifest.json", manifest)
    return {
        "metrics": metrics,
        "pair_order": order_rows,
        "pairwise_contrasts": pairwise_rows,
        "threshold": symmetric_threshold,
    }


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2, ensure_ascii=False))
