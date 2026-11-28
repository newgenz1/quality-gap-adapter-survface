"""Retrospective feature-group ablation for the symmetric 15-feature adapter.

The variants are fixed before this runner reads evaluation scores. `prepare`
fits on the existing SurvFace fit identities, calibrates thresholds on the
disjoint calibration identities, and writes a protocol lock. `evaluate` checks
all locked hashes before loading evaluation features and scores. The evaluated
cohorts were used in earlier analyses, so this ablation is exploratory.
"""

from __future__ import annotations

import argparse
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

from research import reanalyze_frozen_quality_gap_benchmarks as evaluation  # noqa: E402
from research import symmetric_quality_adapter_exploratory as mean_base  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap_base  # noqa: E402
from research.evaluate_survface_identity_validation import (  # noqa: E402
    digest_identities,
    load_adapter,
)
from research.metric_adapter import calibrate_metric_adapter, fit_metric_adapter  # noqa: E402


OUT = ROOT / "research/outputs/survface_symmetric_feature_group_ablation_v1"
FIT_DIR = gap_base.FIT_DIR
ALPHA = 0.005
FIT_SEED = gap_base.FIT_SEED
BOOTSTRAPS = 5000
BOOTSTRAP_SEED = 20261112
EXPERIMENT_ID = "survface_symmetric_feature_group_ablation_v1"

EVALUATION_DIRS = {
    "internal_validation_1": ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1",
    "internal_replication_2": ROOT / "research/outputs/survface_symmetric_quality_gap_replication_v1",
    "official_survface_test_retrospective": ROOT / "research/outputs/survface_experiment",
}

PAIR_STATS = list(mean_base.SYMMETRIC_FEATURES[:7])
QUALITY_MEANS = list(mean_base.SYMMETRIC_FEATURES[9:12])
PAIR_MEAN_INTERACTIONS = list(mean_base.SYMMETRIC_FEATURES[7:9])
ABSOLUTE_GAPS = list(gap_base.GAP_FEATURES[len(mean_base.SYMMETRIC_FEATURES):])

GROUP_SETS = {
    "cosine_plus_embedding_statistics": {name for name, _ in PAIR_STATS},
    "plus_quality_means": {
        name for name, _ in (PAIR_STATS + QUALITY_MEANS)
    },
    "plus_pair_mean_interactions": {
        name for name, _ in (PAIR_STATS + QUALITY_MEANS + PAIR_MEAN_INTERACTIONS)
    },
    "plus_absolute_quality_gaps": {
        name for name, _ in (
            PAIR_STATS + QUALITY_MEANS + PAIR_MEAN_INTERACTIONS + ABSOLUTE_GAPS
        )
    },
}
# Keep the canonical feature order used by the frozen endpoint models. This
# makes the 12- and 15-feature variants reproducible, including initialization.
CANONICAL_FEATURES = list(gap_base.GAP_FEATURES)
VARIANTS: dict[str, list[tuple[str, str]]] = {
    name: [spec for spec in CANONICAL_FEATURES if spec[0] in selected]
    for name, selected in GROUP_SETS.items()
}

ADJACENT_CONTRASTS = [
    ("plus_quality_means", "cosine_plus_embedding_statistics"),
    ("plus_pair_mean_interactions", "plus_quality_means"),
    ("plus_absolute_quality_gaps", "plus_pair_mean_interactions"),
    ("plus_absolute_quality_gaps", "cosine_plus_embedding_statistics"),
]


def sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write an empty result table: {path}")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def identity_set(rows: list[Any]) -> set[str]:
    return {
        identity
        for row in rows
        for identity in (row.ref_identity, row.probe_identity)
        if identity
    }


def source_paths() -> list[Path]:
    paths = [
        Path(__file__),
        Path(mean_base.__file__),
        Path(gap_base.__file__),
        Path(evaluation.__file__),
        ROOT / "research/metric_adapter.py",
        ROOT / "research/evaluate_survface_identity_validation.py",
        ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1/protocol_lock.json",
        ROOT / "research/outputs/survface_symmetric_quality_gap_replication_v1/protocol_lock.json",
        FIT_DIR / "dev_pairs.csv", FIT_DIR / "dev_scores.csv",
        FIT_DIR / "dev_image_features.csv", FIT_DIR / "dev_embeddings.npy",
        FIT_DIR / "dev_identities.csv", FIT_DIR / "test_pairs.csv",
        FIT_DIR / "test_scores.csv", FIT_DIR / "test_image_features.csv",
        FIT_DIR / "test_embeddings.npy", FIT_DIR / "test_identities.csv",
        gap_base.MEAN_OUT / "symmetric_adapter_model.json",
        gap_base.MEAN_OUT / "symmetric_adapter_threshold.json",
        gap_base.OUT / "symmetric_gap_adapter_model.json",
        gap_base.OUT / "symmetric_gap_adapter_threshold.json",
    ]
    for name, directory in EVALUATION_DIRS.items():
        lock_name = "experiment_lock.json" if name.startswith("official_") else "protocol_lock.json"
        paths.extend(directory / filename for filename in (
            lock_name, "test_pairs.csv", "test_scores.csv",
            "test_image_features.csv", "test_embeddings.npy", "test_identities.csv",
            "test_features_manifest.json", "test_scores_manifest.json",
        ))
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing locked experiment inputs:\n" + "\n".join(missing))
    return paths


def prepare() -> dict[str, Any]:
    if OUT.exists():
        if (OUT / "protocol_lock.json").exists():
            raise FileExistsError(f"Refusing to overwrite a locked analysis: {OUT}")
        expected_partial = {
            f"{name}_{suffix}.json"
            for name in VARIANTS
            for suffix in ("model", "threshold")
        }
        existing = {path.name for path in OUT.iterdir() if path.is_file()}
        if not existing.issubset(expected_partial):
            raise FileExistsError(
                f"Refusing to reuse unexpected files in incomplete analysis: {OUT}"
            )
    OUT.mkdir(parents=True, exist_ok=True)

    # Only read the existing fit and calibration partitions in this phase.
    fit_rows = gap_base.prepare_gap_rows(FIT_DIR, "dev", split_override="dev")
    calibration_rows = gap_base.prepare_gap_rows(FIT_DIR, "test", split_override="dev")
    fit_ids = identity_set(fit_rows)
    calibration_ids = identity_set(calibration_rows)
    if len(fit_ids) != 600 or len(calibration_ids) != 600:
        raise RuntimeError(
            f"Unexpected fit/calibration identity counts: {len(fit_ids)}/{len(calibration_ids)}"
        )
    if fit_ids & calibration_ids:
        raise RuntimeError("Fit and threshold-calibration identities overlap")

    frozen_models: dict[str, Any] = {}
    thresholds: dict[str, dict[str, Any]] = {}
    for name, specs in VARIANTS.items():
        model = fit_metric_adapter(fit_rows, seed=FIT_SEED, feature_specs=specs)
        calibration = calibrate_metric_adapter(calibration_rows, model, alpha=ALPHA)
        model_path = OUT / f"{name}_model.json"
        threshold_path = OUT / f"{name}_threshold.json"
        write_json(model_path, model.as_dict())
        threshold = {
            "variant": name,
            "development_fmr_target": ALPHA,
            "selected_threshold": float(calibration["accept_threshold"]),
            "calibration_fmr": float(calibration["development_FMR"]),
            "calibration_tar": float(calibration["development_TAR"]),
            "threshold_rule": "maximize calibration TAR subject to empirical calibration FMR <= 0.50%",
            "threshold_source": str(FIT_DIR / "test"),
        }
        write_json(threshold_path, threshold)
        frozen_models[name] = model
        thresholds[name] = {
            **threshold,
            "feature_count": len(specs),
            "features": [feature for feature, _ in specs],
            "model_path": str(model_path.relative_to(ROOT)),
            "threshold_path": str(threshold_path.relative_to(ROOT)),
            "model_sha256": sha256(model_path),
            "threshold_sha256": sha256(threshold_path),
        }

    # Verify that the 12-feature and 15-feature endpoints reproduce the
    # previously frozen models and calibration thresholds before testing groups.
    endpoint_checks: dict[str, Any] = {}
    for variant, model_path, threshold_path in (
        (
            "plus_pair_mean_interactions",
            gap_base.MEAN_OUT / "symmetric_adapter_model.json",
            gap_base.MEAN_OUT / "symmetric_adapter_threshold.json",
        ),
        (
            "plus_absolute_quality_gaps",
            gap_base.OUT / "symmetric_gap_adapter_model.json",
            gap_base.OUT / "symmetric_gap_adapter_threshold.json",
        ),
    ):
        saved_model = load_adapter(model_path)
        reproduced_model = frozen_models[variant]
        probability_error = float(np.max(np.abs(
            saved_model.predict_proba(calibration_rows)
            - reproduced_model.predict_proba(calibration_rows)
        )))
        saved_threshold = float(read_json(threshold_path)["selected_threshold"])
        threshold_error = abs(saved_threshold - thresholds[variant]["selected_threshold"])
        endpoint_checks[variant] = {
            "saved_model_path": str(model_path.relative_to(ROOT)),
            "saved_threshold_path": str(threshold_path.relative_to(ROOT)),
            "max_calibration_probability_difference": probability_error,
            "absolute_threshold_difference": threshold_error,
        }
        if probability_error > 1e-10 or threshold_error > 1e-9:
            raise RuntimeError(
                f"Endpoint reproduction check failed for {variant}: {endpoint_checks[variant]}"
            )

    # Hash test artifacts without parsing them. The evaluate command verifies
    # these hashes before loading any evaluation scores or features.
    hashed_paths = source_paths()
    input_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in hashed_paths}
    global_threshold_lock = read_json(
        EVALUATION_DIRS["internal_validation_1"] / "protocol_lock.json"
    )
    global_threshold = float(global_threshold_lock["frozen_thresholds"]["global_cosine"])

    lock = {
        "experiment_id": EXPERIMENT_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "frozen before evaluation files were parsed; retrospective exploratory ablation",
        "research_scope": "1:1 face verification; frozen buffalo_l backbone; current symmetric pair-feature schema",
        "feature_progression": {
            name: [f"{feature}:{transform}" for feature, transform in specs]
            for name, specs in VARIANTS.items()
        },
        "fit_identity_count": len(fit_ids),
        "fit_identity_sha256": digest_identities(fit_ids),
        "calibration_identity_count": len(calibration_ids),
        "calibration_identity_sha256": digest_identities(calibration_ids),
        "fit_calibration_overlap": len(fit_ids & calibration_ids),
        "fit_seed": FIT_SEED,
        "development_fmr_target": ALPHA,
        "threshold_rule": "for each learned variant, maximize TAR on the same disjoint calibration identities subject to empirical FMR <= target; freeze before evaluation",
        "global_cosine_threshold": global_threshold,
        "global_cosine_threshold_source": "existing locked SurvFace calibration threshold in first quality-gap validation protocol",
        "bootstrap": {
            "unit": "identity cluster; impostor pair weight is product of endpoint identity weights",
            "replicates": BOOTSTRAPS,
            "seed": BOOTSTRAP_SEED,
            "intervals": "two-sided percentile 95% for TAR, FMR, and paired TAR difference; one-sided 95% upper percentile for FMR",
            "multiple_comparison_adjustment": "none; exploratory contrasts",
        },
        "previously_frozen_endpoint_reproduction": endpoint_checks,
        "evaluation_cohorts": {
            name: str(path.relative_to(ROOT)) for name, path in EVALUATION_DIRS.items()
        },
        "evaluation_outcomes_previously_inspected": True,
        "selection_limit": "This is a post-selection exploratory analysis. The evaluated cohorts and full-model outcomes were inspected in earlier work; do not call these results independent confirmation or select a final model from these same cohorts.",
        "variants": thresholds,
        "input_sha256_before_evaluation_parse": input_hashes,
    }
    write_json(OUT / "protocol_lock.json", lock)
    write_csv(OUT / "frozen_thresholds.csv", [
        {
            "variant": name,
            "feature_count": item["feature_count"],
            "development_fmr_target": ALPHA,
            "selected_threshold": item["selected_threshold"],
            "calibration_FMR": item["calibration_fmr"],
            "calibration_TAR": item["calibration_tar"],
            "features": ";".join(item["features"]),
        }
        for name, item in thresholds.items()
    ])
    return lock


def evaluate_locked() -> dict[str, Any]:
    lock_path = OUT / "protocol_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"Run prepare first; missing {lock_path}")
    lock = read_json(lock_path)
    if lock.get("experiment_id") != EXPERIMENT_ID:
        raise RuntimeError("Unexpected analysis ID in protocol lock")

    for relative, expected in lock["input_sha256_before_evaluation_parse"].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"A locked input changed or is missing: {path}")
    for variant, item in lock["variants"].items():
        for key in ("model_path", "threshold_path"):
            path = ROOT / item[key]
            hash_key = "model_sha256" if key == "model_path" else "threshold_sha256"
            if sha256(path) != item[hash_key]:
                raise RuntimeError(f"Frozen model artefact changed: {path}")

    models = {name: load_adapter(ROOT / item["model_path"])
              for name, item in lock["variants"].items()}
    thresholds = {name: float(item["selected_threshold"])
                  for name, item in lock["variants"].items()}
    thresholds["global_cosine"] = float(lock["global_cosine_threshold"])

    metric_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    interval_rows: list[dict[str, Any]] = []

    for cohort_index, (cohort, directory) in enumerate(EVALUATION_DIRS.items()):
        rows = gap_base.prepare_gap_rows(directory, "test", split_override="test")
        pair_ids = [row.pair_id for row in rows]
        if len(pair_ids) != len(set(pair_ids)):
            raise RuntimeError(f"Duplicate pair IDs in evaluation cohort {cohort}")
        processed = np.asarray([row.processed for row in rows], dtype=bool)
        labels = np.asarray([row.label for row in rows], dtype=int)
        probabilities: dict[str, np.ndarray] = {
            name: np.asarray(model.predict_proba(rows), dtype=np.float64)
            for name, model in models.items()
        }
        probabilities["global_cosine"] = np.asarray(
            [row.score for row in rows], dtype=np.float64
        )
        accepted = {
            name: (scores >= thresholds[name]) & processed
            for name, scores in probabilities.items()
        }

        intervals, paired = evaluation.identity_cluster_bootstrap(
            rows, accepted, seed=BOOTSTRAP_SEED + cohort_index
        )
        for name, scores in probabilities.items():
            point = evaluation.point_metrics(rows, accepted[name])
            valid = processed & np.isfinite(scores)
            item = lock["variants"].get(name, {})
            metric_rows.append({
                "cohort": cohort,
                "variant": name,
                "feature_count": item.get("feature_count", 1),
                "threshold": thresholds[name],
                "development_fmr_target": ALPHA,
                **point,
                "TAR_ci_low_95": intervals[name]["TAR_ci_low_95"],
                "TAR_ci_high_95": intervals[name]["TAR_ci_high_95"],
                "FMR_ci_low_95": intervals[name]["FMR_ci_low_95"],
                "FMR_ci_high_95": intervals[name]["FMR_ci_high_95"],
                "FMR_upper_95_one_sided": intervals[name]["FMR_upper_95_one_sided"],
                "AUC": evaluation.auc_rank(labels[valid], scores[valid]),
                "auc_processed_pairs": int(valid.sum()),
            })
            for row, score, decision in zip(rows, scores, accepted[name]):
                prediction_rows.append({
                    "cohort": cohort,
                    "pair_id": row.pair_id,
                    "reference_identity": row.ref_identity,
                    "probe_identity": row.probe_identity,
                    "label": row.label,
                    "processed": int(row.processed),
                    "variant": name,
                    "score": float(score) if np.isfinite(score) else "",
                    "threshold": thresholds[name],
                    "accept": int(decision),
                })

        comparison_pairs = [
            ("cosine_plus_embedding_statistics", "global_cosine"),
            *ADJACENT_CONTRASTS,
        ]
        for right, left in comparison_pairs:
            key = f"{right}_minus_{left}"
            if key not in paired:
                raise RuntimeError(f"Missing paired bootstrap contrast {key}")
            contrast_rows.append({
                "cohort": cohort,
                "contrast": key,
                "delta_TAR": paired[key]["delta_TAR"],
                "delta_TAR_ci_low_95": paired[key]["delta_TAR_ci_low_95"],
                "delta_TAR_ci_high_95": paired[key]["delta_TAR_ci_high_95"],
                "bootstrap_replicates": paired[key]["valid_bootstrap_replicates"],
            })
        for name, values in intervals.items():
            interval_rows.append({"cohort": cohort, "variant": name, **values})

    # Confirm none of the locked input files changed while the evaluation ran.
    changed = [
        relative for relative, expected in lock["input_sha256_before_evaluation_parse"].items()
        if sha256(ROOT / relative) != expected
    ]
    if changed:
        raise RuntimeError(f"Locked inputs changed during evaluation: {changed}")

    write_csv(OUT / "group_ablation_metrics.csv", metric_rows)
    write_csv(OUT / "paired_group_contrasts.csv", contrast_rows)
    write_csv(OUT / "identity_cluster_intervals.csv", interval_rows)
    write_csv(OUT / "pair_predictions.csv", prediction_rows)

    lines = [
        "# Symmetric feature-group ablation — exploratory results",
        "",
        "All variants use the frozen buffalo_l backbone, the same pair lists, the same 600 fit identities, and the same disjoint 600 identity calibration partition. Each learned variant has its own threshold selected at the 0.50% development-FMR target; thresholds were frozen before evaluation files were parsed.",
        "",
        "The sequence is cosine plus embedding-pair statistics, then symmetric quality means, then pair-mean blur interactions, then the three absolute quality gaps. All evaluated cohorts and full-model results were inspected previously, so these results are retrospective exploratory evidence, not independent confirmation. The bootstrap intervals are unadjusted for multiple contrasts.",
        "",
        "See `protocol_lock.json` and `frozen_thresholds.csv` for the frozen design and thresholds; `group_ablation_metrics.csv` for operating-point metrics; `paired_group_contrasts.csv` for paired TAR differences; and `pair_predictions.csv` for per-pair outputs.",
        "",
    ]
    for cohort in EVALUATION_DIRS:
        lines.extend([f"## {cohort}", ""])
        for row in [r for r in metric_rows if r["cohort"] == cohort]:
            lines.append(
                f"- {row['variant']}: TAR {row['TAR']:.2%} "
                f"(95% CI {row['TAR_ci_low_95']:.2%}–{row['TAR_ci_high_95']:.2%}), "
                f"FMR {row['FMR']:.2%} (one-sided 95% upper bound "
                f"{row['FMR_upper_95_one_sided']:.2%}), AUC {row['AUC']:.4f}."
            )
        for row in [r for r in contrast_rows if r["cohort"] == cohort]:
            lines.append(
                f"- {row['contrast']}: ΔTAR {row['delta_TAR'] * 100:+.2f} pp "
                f"(95% CI [{row['delta_TAR_ci_low_95'] * 100:+.2f}, "
                f"{row['delta_TAR_ci_high_95'] * 100:+.2f}] pp)."
            )
        lines.append("")
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed retrospective exploratory feature-group ablation",
        "protocol_lock": str((OUT / "protocol_lock.json").relative_to(ROOT)),
        "outputs": [
            "frozen_thresholds.csv", "group_ablation_metrics.csv",
            "paired_group_contrasts.csv", "identity_cluster_intervals.csv",
            "pair_predictions.csv", "REPORT.md",
        ],
    }
    write_json(OUT / "analysis_manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("prepare", "evaluate"))
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare()
        print(json.dumps({
            "status": result["status"],
            "out_dir": str(OUT.resolve()),
            "variants": {
                name: {
                    "feature_count": value["feature_count"],
                    "threshold": value["selected_threshold"],
                    "calibration_FMR": value["calibration_fmr"],
                }
                for name, value in result["variants"].items()
            },
            "endpoint_reproduction": result["previously_frozen_endpoint_reproduction"],
        }, indent=2))
    else:
        result = evaluate_locked()
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
