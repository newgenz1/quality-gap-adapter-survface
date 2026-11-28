"""Post-hoc 13-D no-blur-interaction control for the MDPI revision.

The 13-D model removes the two pair-mean blur interactions from the 15-D
adapter while retaining the three absolute quality gaps. It is compared with
the existing 12-D pair-mean and 15-D gap models. Thresholds use the same
calibration-only point-FMR plus identity-bootstrap upper-bound rule used by
the latest frozen comparison. All evaluation cohorts were previously viewed;
this is an exploratory sensitivity analysis, not confirmatory evidence.

Run in two phases so the thresholds and inputs are locked before evaluation:
    python research/run_mdpi_13d_interaction_control_r1.py prepare
    python research/run_mdpi_13d_interaction_control_r1.py evaluate
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import analyze_qmagface_survface_comparison_v2 as thresholding  # noqa: E402
from research import reanalyze_frozen_quality_gap_benchmarks as evaluation  # noqa: E402
from research import symmetric_quality_adapter_exploratory as mean_base  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap_base  # noqa: E402
from research.evaluate_survface_identity_validation import load_adapter  # noqa: E402
from research.metric_adapter import fit_metric_adapter  # noqa: E402


OUT = ROOT / "research/outputs/mdpi_r1_13d_interaction_control_v1"
FIT_DIR = ROOT / "research/outputs/survface_calib"
MEAN_MODEL = ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2/symmetric_adapter_model.json"
GAP_MODEL = ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1/symmetric_gap_adapter_model.json"
N_BOOTSTRAP = 5000
TARGETS = (0.01, 0.005)
FIT_SEED = 20260727
THRESHOLD_SEED = thresholding.THRESHOLD_BOOTSTRAP_SEED
EVALUATION_SEED = 20261123

FEATURES_15 = list(gap_base.GAP_FEATURES)
REMOVED_INTERACTIONS = {
    "similarity_x_log_pair_blur_mean",
    "l2_x_log_pair_blur_mean",
}
FEATURES_13 = [spec for spec in FEATURES_15 if spec[0] not in REMOVED_INTERACTIONS]
FEATURES_12 = list(mean_base.SYMMETRIC_FEATURES)

COHORTS = {
    "internal_validation_1": ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1",
    "internal_replication_2": ROOT / "research/outputs/survface_symmetric_quality_gap_replication_v1",
    "519_identity_holdout": ROOT / "research/outputs/qmagface_survface_comparison_v2",
    "official_survface_test_retrospective": ROOT / "research/outputs/survface_experiment",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty result: {path}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def input_paths() -> list[Path]:
    paths = [
        Path(__file__),
        ROOT / "research/metric_adapter.py",
        Path(thresholding.__file__),
        Path(evaluation.__file__),
        Path(mean_base.__file__),
        Path(gap_base.__file__),
        FIT_DIR / "test_pairs.csv", FIT_DIR / "test_identities.csv",
        FIT_DIR / "dev_pairs.csv", FIT_DIR / "dev_scores.csv",
        FIT_DIR / "dev_image_features.csv", FIT_DIR / "dev_embeddings.npy",
        FIT_DIR / "test_scores.csv", FIT_DIR / "test_image_features.csv",
        FIT_DIR / "test_embeddings.npy", MEAN_MODEL, GAP_MODEL,
    ]
    for path in COHORTS.values():
        paths.extend(path / f"test_{name}" for name in (
            "pairs.csv", "scores.csv", "image_features.csv", "embeddings.npy",
            "identities.csv",
        ))
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing locked inputs:\n" + "\n".join(missing))
    return paths


def load_training_and_calibration() -> tuple[list[Any], list[Any], list[dict[str, str]], list[str]]:
    fit_rows = gap_base.prepare_gap_rows(FIT_DIR, "dev", split_override="dev")
    calibration_rows = gap_base.prepare_gap_rows(FIT_DIR, "test", split_override="dev")
    pairs = mean_base.read_csv(FIT_DIR / "test_pairs.csv")
    identities = sorted(row["identity"] for row in mean_base.read_csv(FIT_DIR / "test_identities.csv"))
    fit_ids = {i for r in fit_rows for i in (r.ref_identity, r.probe_identity) if i}
    calibration_ids = {i for r in calibration_rows for i in (r.ref_identity, r.probe_identity) if i}
    if len(fit_ids) != 600 or len(calibration_ids) != 600 or fit_ids & calibration_ids:
        raise RuntimeError("Expected identity-disjoint 600/600 fit/calibration partitions")
    if len(pairs) != len(calibration_rows) or any(r.split != "dev" for r in calibration_rows):
        raise RuntimeError("Calibration pairs do not align or are not tagged as development")
    return fit_rows, calibration_rows, pairs, identities


def prepare() -> dict[str, Any]:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUT}")
    paths = input_paths()
    # Hash all evaluation artifacts without parsing their outcomes.
    input_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in paths}
    fit_rows, calibration_rows, cal_pairs, cal_identities = load_training_and_calibration()

    models = {
        "12D_pair_mean": load_adapter(MEAN_MODEL),
        "13D_no_blur_interactions": fit_metric_adapter(
            fit_rows, seed=FIT_SEED, feature_specs=FEATURES_13
        ),
        "15D_with_gaps": load_adapter(GAP_MODEL),
    }
    expected = {
        "12D_pair_mean": [name for name, _ in FEATURES_12],
        "13D_no_blur_interactions": [name for name, _ in FEATURES_13],
        "15D_with_gaps": [name for name, _ in FEATURES_15],
    }
    for name, model in models.items():
        if model.preprocessor.feature_names != expected[name]:
            raise RuntimeError(f"Unexpected feature schema for {name}")

    # Check refitted-equivalent models against the original saved endpoint
    # probability vectors on calibration data to catch schema/order drift.
    mean_refit = fit_metric_adapter(fit_rows, seed=FIT_SEED, feature_specs=FEATURES_12)
    gap_refit = fit_metric_adapter(fit_rows, seed=FIT_SEED, feature_specs=FEATURES_15)
    endpoint_errors = {
        "12D_max_probability_difference": float(np.max(np.abs(
            mean_refit.predict_proba(calibration_rows)
            - models["12D_pair_mean"].predict_proba(calibration_rows)
        ))),
        "15D_max_probability_difference": float(np.max(np.abs(
            gap_refit.predict_proba(calibration_rows)
            - models["15D_with_gaps"].predict_proba(calibration_rows)
        ))),
    }
    if max(endpoint_errors.values()) > 1e-9:
        raise RuntimeError(f"Endpoint reproduction check failed: {endpoint_errors}")

    counts, bootstrap_meta = thresholding.calibration_bootstrap_multiplicities(
        cal_pairs, cal_identities
    )
    thresholds: dict[str, dict[str, Any]] = {}
    for name, model in models.items():
        by_id = {row.pair_id: float(score) for row, score in zip(
            calibration_rows, model.predict_proba(calibration_rows)
        )}
        scores = np.asarray([by_id[pair["pair_id"]] for pair in cal_pairs], dtype=np.float64)
        thresholds[name] = {}
        for target in TARGETS:
            result = thresholding.conservative_threshold(
                cal_pairs, scores, counts, cal_identities, target
            )
            thresholds[name][str(target)] = result

    OUT.mkdir(parents=True)
    for name, model in models.items():
        write_json(OUT / f"{name}_model.json", model.as_dict())
    threshold_rows = []
    for name, target_results in thresholds.items():
        for target, result in target_results.items():
            threshold_rows.append({"model": name, **result})
    write_csv(OUT / "frozen_thresholds.csv", threshold_rows)
    lock = {
        "analysis_id": "mdpi_r1_13d_interaction_control_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "post-hoc exploratory analysis; all evaluation cohorts were previously inspected",
        "purpose": "test whether removing the two pair-mean blur interactions improves on the 15-feature model while retaining all three absolute quality gaps",
        "fit": {"identities": 600, "seed": FIT_SEED, "source": "SurvFace fitting partition"},
        "calibration": {"identities": 600, "source": "disjoint SurvFace calibration partition"},
        "targets": list(TARGETS),
        "threshold_rule": "maximize calibration TAR subject to empirical FMR <= target and one-sided 95% identity-cluster bootstrap upper FMR <= target; highest threshold breaks ties",
        "threshold_bootstrap": bootstrap_meta,
        "evaluation_bootstrap": {"replicates": N_BOOTSTRAP, "seed_base": EVALUATION_SEED, "unit": "identity cluster; impostor weights are endpoint multiplicity products"},
        "models": {name: {"features": expected[name], "feature_count": len(expected[name]), "model_file": f"{name}_model.json"} for name in models},
        "removed_from_15D": sorted(REMOVED_INTERACTIONS),
        "endpoint_reproduction": endpoint_errors,
        "evaluation_cohorts": {name: str(path.relative_to(ROOT)) for name, path in COHORTS.items()},
        "input_sha256_before_evaluation_parse": input_hashes,
        "limitations": ["All evaluation cohorts have been viewed in prior analyses; results are not confirmatory.", "This analysis cannot remove the feature-family post-selection issue."],
    }
    write_json(OUT / "protocol_lock.json", lock)
    return lock


def evaluate() -> dict[str, Any]:
    lock_path = OUT / "protocol_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError("Run prepare first")
    lock = read_json(lock_path)
    for relative, expected_hash in lock["input_sha256_before_evaluation_parse"].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected_hash:
            raise RuntimeError(f"Locked input changed: {relative}")
    models = {name: load_adapter(OUT / model_info["model_file"])
              for name, model_info in lock["models"].items()}
    thresholds = {}
    with (OUT / "frozen_thresholds.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            thresholds.setdefault(row["model"], {})[row["target"]] = float(row["score_threshold"])

    metrics: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for cohort_index, (cohort, directory) in enumerate(COHORTS.items()):
        rows = gap_base.prepare_gap_rows(directory, "test", split_override="test")
        if len({r.pair_id for r in rows}) != len(rows):
            raise RuntimeError(f"Duplicate pair IDs in {cohort}")
        labels = np.asarray([r.label for r in rows], dtype=np.int8)
        processed = np.asarray([r.processed for r in rows], dtype=bool)
        scores = {name: np.asarray(model.predict_proba(rows), dtype=np.float64)
                  for name, model in models.items()}
        for target in TARGETS:
            target_key = str(target)
            accepted = {name: (value >= thresholds[name][target_key]) & processed
                        for name, value in scores.items()}
            intervals, paired = evaluation.identity_cluster_bootstrap(
                rows, accepted, seed=EVALUATION_SEED + cohort_index * 10 + int(target * 1000)
            )
            for name, value in scores.items():
                point = evaluation.point_metrics(rows, accepted[name])
                valid = processed & np.isfinite(value)
                metrics.append({
                    "cohort": cohort,
                    "development_fmr_target": target,
                    "model": name,
                    "feature_count": lock["models"][name]["feature_count"],
                    "threshold": thresholds[name][target_key],
                    **point,
                    "AUC": evaluation.auc_rank(labels[valid], value[valid]),
                    "auc_pairs": int(valid.sum()),
                    **intervals[name],
                })
                for row, score, decision in zip(rows, value, accepted[name]):
                    predictions.append({
                        "cohort": cohort,
                        "development_fmr_target": target,
                        "pair_id": row.pair_id,
                        "reference_identity": row.ref_identity,
                        "probe_identity": row.probe_identity,
                        "label": row.label,
                        "processed": int(row.processed),
                        "model": name,
                        "score": float(score) if np.isfinite(score) else "",
                        "threshold": thresholds[name][target_key],
                        "accept": int(decision),
                    })
            for left, right in (("12D_pair_mean", "13D_no_blur_interactions"),
                                ("13D_no_blur_interactions", "15D_with_gaps"),
                                ("12D_pair_mean", "15D_with_gaps")):
                key = f"{right}_minus_{left}"
                contrasts.append({
                    "cohort": cohort,
                    "development_fmr_target": target,
                    "contrast": key,
                    **paired[key],
                })

    write_csv(OUT / "metrics.csv", metrics)
    write_csv(OUT / "paired_contrasts.csv", contrasts)
    write_csv(OUT / "pair_predictions.csv", predictions)
    report_lines = [
        "# 13-D no-blur-interaction control",
        "",
        "This is a post-hoc exploratory analysis. Every evaluation cohort and prior model outcome had already been inspected; it is not confirmatory evidence.",
        "Thresholds were selected using the same 600-identity SurvFace calibration partition for each system, with both empirical FMR and the one-sided 95% identity-cluster bootstrap upper bound constrained to the target.",
        "",
    ]
    for cohort in COHORTS:
        report_lines += [f"## {cohort}", ""]
        for target in TARGETS:
            for row in [r for r in metrics if r["cohort"] == cohort and r["development_fmr_target"] == target]:
                report_lines.append(
                    f"- {target:.2%} target, {row['model']}: threshold {row['threshold']:.6f}; "
                    f"TAR {row['TAR']:.2%} ({row['genuine_accepts']}/{row['genuine_attempts']}), "
                    f"FMR {row['FMR']:.3%} ({row['false_accepts']}/{row['impostor_attempts']}), "
                    f"one-sided 95% upper FMR {row['FMR_upper_95_one_sided']:.3%}, AUC {row['AUC']:.4f}."
                )
            for row in [r for r in contrasts if r["cohort"] == cohort and r["development_fmr_target"] == target]:
                report_lines.append(
                    f"- {target:.2%} target, {row['contrast']}: ΔTAR {row['delta_TAR'] * 100:+.2f} pp "
                    f"(95% CI [{row['delta_TAR_ci_low_95'] * 100:+.2f}, {row['delta_TAR_ci_high_95'] * 100:+.2f}] pp)."
                )
        report_lines.append("")
    (OUT / "REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    manifest = {
        "analysis_id": lock["analysis_id"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_lock_sha256": sha256(lock_path),
        "outputs": ["frozen_thresholds.csv", "metrics.csv", "paired_contrasts.csv", "pair_predictions.csv", "REPORT.md"],
        "input_hashes_unchanged": all(sha256(ROOT / p) == h for p, h in lock["input_sha256_before_evaluation_parse"].items()),
    }
    write_json(OUT / "analysis_manifest.json", manifest)
    if not manifest["input_hashes_unchanged"]:
        raise RuntimeError("A locked input changed during evaluation")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "evaluate"))
    args = parser.parse_args()
    result = prepare() if args.command == "prepare" else evaluate()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
