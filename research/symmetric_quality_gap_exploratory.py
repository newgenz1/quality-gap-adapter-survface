"""Explore a symmetric pair-quality adapter with image-to-image quality gaps.

The experiment uses existing, previously inspected internal cohorts, so its
results are exploratory. It writes to a new output directory and preserves all
earlier models and results.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import symmetric_quality_adapter_exploratory as base  # noqa: E402
from research.metric_adapter import (  # noqa: E402
    calibrate_metric_adapter,
    fit_metric_adapter,
)


OUT = ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1"
FIT_DIR = base.FIT_DIR
FIRST_COHORT = base.FIRST_COHORT
SECOND_COHORT = base.SECOND_COHORT
MEAN_OUT = ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2"
OLD_MODEL_PATH = base.OLD_MODEL_PATH
ALPHA = base.ALPHA
FMR_LIMIT = base.FMR_LIMIT
BOOTSTRAPS = base.BOOTSTRAPS
BOOTSTRAP_SEED = base.BOOTSTRAP_SEED
FIT_SEED = base.FIT_SEED

GAP_FEATURES = [
    *base.SYMMETRIC_FEATURES,
    ("pair_blur_abs_gap", "log1p"),
    ("pair_brightness_abs_gap", "raw"),
    ("pair_contrast_abs_gap", "raw"),
]


def prepare_gap_rows(
    directory: Path,
    split: str,
    *,
    split_override: str | None,
    reverse: bool = False,
) -> list[Any]:
    mode = "pair_mean_reverse" if reverse else "pair_mean"
    rows = base.prepare_rows(
        directory, split, mode=mode, split_override=split_override
    )
    score_rows = {
        row["pair_id"]: row for row in base.read_csv(directory / f"{split}_scores.csv")
    }
    image_rows = {
        row["feature_id"]: row
        for row in base.read_csv(directory / f"{split}_image_features.csv")
    }
    output = []
    for row in rows:
        score = score_rows[row.pair_id]
        ref = image_rows[score["reference_feature_id"]]
        probe = image_rows[score["probe_feature_id"]]
        ref_q = [base.as_float(ref[key]) for key in ("blur_score", "brightness", "contrast")]
        probe_q = [base.as_float(probe[key]) for key in ("blur_score", "brightness", "contrast")]
        gaps = [
            abs(a - b) if np.isfinite(a) and np.isfinite(b) else float("nan")
            for a, b in zip(ref_q, probe_q)
        ]
        features = dict(row.features)
        for name, gap in zip(
            ("pair_blur_abs_gap", "pair_brightness_abs_gap", "pair_contrast_abs_gap"),
            gaps,
        ):
            features[name] = gap
        output.append(replace(row, features=features))
    return output


def main() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing experiment directory: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)

    fit_rows = prepare_gap_rows(FIT_DIR, "dev", split_override="dev")
    calibration_rows = prepare_gap_rows(FIT_DIR, "test", split_override="dev")
    fit_ids = {
        identity for row in fit_rows for identity in (row.ref_identity, row.probe_identity)
    }
    calibration_ids = {
        identity
        for row in calibration_rows
        for identity in (row.ref_identity, row.probe_identity)
    }
    if fit_ids & calibration_ids:
        raise RuntimeError("Fit and threshold-calibration identities overlap")

    adapter = fit_metric_adapter(
        fit_rows, seed=FIT_SEED, feature_specs=GAP_FEATURES
    )
    calibration = calibrate_metric_adapter(calibration_rows, adapter, alpha=ALPHA)
    threshold = float(calibration["accept_threshold"])
    model_path = OUT / "symmetric_gap_adapter_model.json"
    threshold_path = OUT / "symmetric_gap_adapter_threshold.json"
    base.save_json(model_path, adapter.as_dict())
    base.save_json(threshold_path, {
        "development_fmr_target": ALPHA,
        "selected_threshold": threshold,
        "calibration_fmr": calibration.get("development_FMR"),
        "calibration_TAR": calibration.get("development_TAR"),
        "threshold_policy": "maximize development TAR subject to development FMR <= target",
    })

    input_paths = [
        Path(__file__),
        Path(base.__file__),
        ROOT / "research/metric_adapter.py",
        ROOT / "research/evaluate_survface_identity_validation.py",
        OLD_MODEL_PATH,
        MEAN_OUT / "symmetric_adapter_model.json",
        MEAN_OUT / "symmetric_adapter_threshold.json",
        FIT_DIR / "dev_scores.csv", FIT_DIR / "dev_image_features.csv", FIT_DIR / "dev_embeddings.npy",
        FIT_DIR / "test_scores.csv", FIT_DIR / "test_image_features.csv", FIT_DIR / "test_embeddings.npy",
        FIRST_COHORT / "protocol_lock.json", SECOND_COHORT / "protocol_lock.json",
    ]
    for folder in (FIRST_COHORT, SECOND_COHORT):
        input_paths.extend(folder / name for name in (
            "test_scores.csv", "test_image_features.csv", "test_embeddings.npy",
            "test_pairs.csv", "test_identities.csv",
        ))
    hashes = {str(path): base.sha256(path) for path in input_paths}
    lock = {
        "experiment_id": "survface_symmetric_quality_gap_exploratory_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "exploratory; previously inspected internal cohorts",
        "research_scope": "1:1 face verification; frozen backbone; symmetric 15-feature adapter variant",
        "feature_definition": "pair-mean blur, brightness, and contrast plus absolute pairwise quality gaps; pair-mean blur interactions",
        "fit_identity_count": len(fit_ids),
        "calibration_identity_count": len(calibration_ids),
        "development_fmr_target": ALPHA,
        "selected_threshold": threshold,
        "fmr_rule": "point FMR and one-sided identity-cluster bootstrap upper bound must both be <= 1%",
        "bootstrap": {"replicates": BOOTSTRAPS, "seed": BOOTSTRAP_SEED, "unit": "identity cluster"},
        "primary_comparison": "symmetric mean-plus-gap adapter versus symmetric pair-mean adapter at the frozen candidate operating point",
        "selection_caveat": "This feature candidate is being screened on previously inspected internal cohorts. Any favorable result needs a fresh identity-disjoint evaluation before it can support a confirmatory claim.",
        "input_sha256": hashes,
        "frozen_output_sha256": {
            str(model_path): base.sha256(model_path),
            str(threshold_path): base.sha256(threshold_path),
        },
    }
    lock_path = OUT / "protocol_lock.json"
    base.save_json(lock_path, lock)

    old_adapter = base.load_adapter(OLD_MODEL_PATH)
    mean_adapter = base.load_adapter(MEAN_OUT / "symmetric_adapter_model.json")
    first_lock = json.loads((FIRST_COHORT / "protocol_lock.json").read_text(encoding="utf-8"))
    global_threshold = float(first_lock["predeclared_thresholds"]["global_cosine"])
    old_threshold = float(first_lock["predeclared_thresholds"]["quality_aware_metric_adapter"])
    mean_threshold = float(json.loads(
        (MEAN_OUT / "symmetric_adapter_threshold.json").read_text(encoding="utf-8")
    )["selected_threshold"])

    metrics: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    symmetry_rows: list[dict[str, Any]] = []
    for name, directory in ((FIRST_COHORT.name, FIRST_COHORT), (SECOND_COHORT.name, SECOND_COHORT)):
        original_rows = base.prepare_rows(directory, "test", mode="original", split_override="test")
        mean_rows = base.prepare_rows(directory, "test", mode="pair_mean", split_override="test")
        gap_rows = prepare_gap_rows(directory, "test", split_override="test")
        gap_reverse_rows = prepare_gap_rows(
            directory, "test", split_override="test", reverse=True
        )
        processed = np.asarray([row.processed for row in original_rows], dtype=bool)
        global_accept = np.asarray([row.score >= global_threshold for row in original_rows]) & processed
        old_accept = (old_adapter.predict_proba(original_rows) >= old_threshold) & processed
        mean_accept = (mean_adapter.predict_proba(mean_rows) >= mean_threshold) & processed
        gap_probs = adapter.predict_proba(gap_rows)
        gap_accept = (gap_probs >= threshold) & processed
        gap_reverse_probs = adapter.predict_proba(gap_reverse_rows)

        for method, decisions in (
            ("global_cosine", global_accept),
            ("original_adapter", old_accept),
            ("symmetric_pair_mean", mean_accept),
            ("symmetric_mean_plus_gap", gap_accept),
        ):
            if method == "global_cosine":
                point = base.point_metrics(original_rows, decisions)
                metrics.append({"cohort": name, "method": method, **point, "threshold": global_threshold})
                continue
            compare, _ = base.compare_variant(original_rows, global_accept, decisions)
            selected = compare["adapter"]
            metrics.append({
                "cohort": name,
                "method": method,
                **{key: selected[key] for key in (
                    "TAR", "FMR", "genuine_accepts", "genuine_attempts",
                    "false_accepts", "impostor_attempts", "TAR_ci_low_95_two_sided",
                    "TAR_ci_high_95_two_sided", "FMR_ci_low_95_two_sided",
                    "FMR_ci_high_95_two_sided", "FMR_upper_95_one_sided", "passes_fmr_rule",
                )},
                "threshold": {
                    "original_adapter": old_threshold,
                    "symmetric_pair_mean": mean_threshold,
                    "symmetric_mean_plus_gap": threshold,
                }[method],
                "delta_TAR_vs_global": compare["paired_delta"]["paired_TAR_delta_adapter_minus_global"],
                "delta_TAR_ci_low_95": compare["paired_delta"]["paired_TAR_delta_ci_low_95_two_sided"],
                "delta_TAR_ci_high_95": compare["paired_delta"]["paired_TAR_delta_ci_high_95_two_sided"],
            })

        _, gap_minus_mean = base.bootstrap(
            original_rows,
            {"global": mean_accept, "adapter": gap_accept},
            n_replicates=BOOTSTRAPS,
            seed=BOOTSTRAP_SEED,
        )
        contrasts.append({
            "cohort": name,
            "contrast": "symmetric_mean_plus_gap_minus_pair_mean",
            "delta_TAR": base.point_metrics(original_rows, gap_accept)["TAR"]
            - base.point_metrics(original_rows, mean_accept)["TAR"],
            "delta_TAR_ci_low_95": gap_minus_mean["paired_TAR_delta_ci_low_95_two_sided"],
            "delta_TAR_ci_high_95": gap_minus_mean["paired_TAR_delta_ci_high_95_two_sided"],
            "bootstrap_replicates": gap_minus_mean["valid_replicates"],
        })
        symmetry_rows.append({
            "cohort": name,
            "pairs": len(gap_rows),
            "decision_flips_after_reversal": int(
                ((gap_probs >= threshold) != (gap_reverse_probs >= threshold)).sum()
            ),
            "max_absolute_probability_change_after_reversal": float(
                np.max(np.abs(gap_probs - gap_reverse_probs))
            ),
        })

    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    metrics_path = OUT / "validation_metrics.csv"
    contrasts_path = OUT / "paired_feature_contrasts.csv"
    symmetry_path = OUT / "order_invariance_check.csv"
    write_csv(metrics_path, metrics)
    write_csv(contrasts_path, contrasts)
    write_csv(symmetry_path, symmetry_rows)
    changed = [path for path, digest in hashes.items() if base.sha256(Path(path)) != digest]
    if changed:
        raise RuntimeError(f"Experiment input changed during evaluation: {changed}")

    report = (
        "# Symmetric pair-mean-plus-gap adapter: exploratory results\n\n"
        "This variant adds absolute blur, brightness, and contrast differences between the two images to the pair-mean quality features. It is order-invariant by construction. The model and threshold were fitted/calibrated on the existing identity-disjoint development partitions. The validation cohorts were previously inspected, so these results are exploratory and cannot serve as fresh confirmation.\n\n"
        "See `validation_metrics.csv` for comparisons with the original adapter, pair-mean adapter, and global cosine; `paired_feature_contrasts.csv` for the direct paired comparison with pair-mean; and `order_invariance_check.csv` for the reversal check.\n"
    )
    report_path = OUT / "REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    base.save_json(OUT / "manifest.json", {
        "experiment_id": lock["experiment_id"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_lock": str(lock_path),
        "model": str(model_path),
        "threshold": str(threshold_path),
        "metrics": str(metrics_path),
        "paired_contrasts": str(contrasts_path),
        "order_invariance_check": str(symmetry_path),
        "report": str(report_path),
        "status": "completed exploratory analysis; earlier results preserved",
    })
    return {"threshold": threshold, "metrics": metrics, "contrasts": contrasts, "symmetry": symmetry_rows}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
