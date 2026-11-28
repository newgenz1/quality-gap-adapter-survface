"""Evaluate frozen adapter ablations on the newly locked SurvFace cohort."""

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
sys.path.insert(0, str(ROOT))

from research import adapter_feature_ablation_exploratory as ablation  # noqa: E402
from research.adapter_operating_point_sensitivity_exploratory import (  # noqa: E402
    ALPHAS,
    CONTRASTS,
    cluster_bootstrap,
    point_metrics,
)
from research.metric_adapter import fit_metric_adapter, load_metric_rows  # noqa: E402
from research.prepare_survface_identity_validation import digest_strings, read_ids  # noqa: E402

DATA_DIR = ROOT / "research/outputs/survface_ablation_validation_v1"
PREVIOUS_VALIDATION = ROOT / "research/outputs/survface_identity_validation_v1"
FIT_DIR = ROOT / "research/outputs/survface_calib"
OFFICIAL_DIR = ROOT / "research/outputs/survface_experiment"
FROZEN_ADAPTER = ROOT / "research/outputs/survface_holdout_adapter_split_v1/adapter/metric_adapter_model.json"
BACKBONE = ROOT / "models/buffalo_l/w600k_r50.onnx"
CODE_VERSION = "evaluate_survface_ablation_validation.py/1.0.0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write an empty result table: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_locked_inputs(lock: dict[str, Any]) -> None:
    for relative_path, expected_hash in lock["inputs_sha256"].items():
        path = ROOT / relative_path
        if not path.is_file() or sha256(path) != expected_hash:
            raise RuntimeError(f"Locked input missing or changed: {path}")


def evaluate(out_dir: Path = DATA_DIR) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    lock_path = out_dir / "protocol_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"Missing pre-score protocol lock: {lock_path}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("experiment_id") != "survface_ablation_validation_v1":
        raise RuntimeError("Unexpected experiment lock")
    if lock.get("status") != "cohort and analysis locked before feature extraction and scoring":
        raise RuntimeError("Protocol lock status does not match the required pre-score state")
    verify_locked_inputs(lock)

    result_paths = [
        out_dir / "ablation_validation_metrics.csv",
        out_dir / "ablation_paired_TAR_contrasts.csv",
        out_dir / "ablation_evaluation_manifest.json",
        out_dir / "ablation_validation_report.md",
    ]
    existing = [path for path in result_paths if path.exists()]
    if existing:
        recoverable = set(existing) == set(result_paths[:3])
        if not recoverable:
            raise FileExistsError("Refusing to overwrite existing evaluation output(s): " + ", ".join(map(str, existing)))
        saved_manifest = json.loads(result_paths[2].read_text(encoding="utf-8"))
        saved_metrics = read_csv(result_paths[0])
        saved_contrasts = read_csv(result_paths[1])
        saved_manifest["code_version"] = CODE_VERSION
        saved_manifest["input_sha256"]["evaluate_survface_ablation_validation.py"] = sha256(Path(__file__).resolve())
        fmr_limit = float(lock["analysis_plan"]["primary_fmr_limit"])
        for method_result in (
            saved_manifest["primary_result"]["full_12"],
            saved_manifest["candidate_result_at_0_5_percent"],
        ):
            method_result.pop("passes_point_FMR_limit", None)
            method_result.pop("passes_one_sided_FMR_upper_limit", None)
            method_result["validation_FMR_point_at_or_below_limit"] = (
                float(method_result["validation_FMR"]) <= fmr_limit
            )
            method_result["validation_FMR_upper_at_or_below_limit"] = (
                float(method_result["validation_FMR_upper_95_one_sided"]) <= fmr_limit
            )
        result_paths[2].write_text(
            json.dumps(saved_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        write_report(result_paths[3], saved_metrics, saved_contrasts, saved_manifest)
        return {
            "status": saved_manifest["status"],
            "primary_result": saved_manifest["primary_result"],
            "candidate_result_at_0_5_percent": saved_manifest["candidate_result_at_0_5_percent"],
            "output_dir": str(out_dir),
            "recovered_report_only": True,
        }

    feature_manifest = json.loads((out_dir / "test_features_manifest.json").read_text(encoding="utf-8"))
    score_manifest = json.loads((out_dir / "test_scores_manifest.json").read_text(encoding="utf-8"))
    if feature_manifest.get("model_sha256") != sha256(BACKBONE):
        raise RuntimeError("Cohort embeddings were produced by a different backbone")
    if feature_manifest.get("no_detect") is not True or feature_manifest.get("success") != 1984:
        raise RuntimeError("Feature extraction differs from the locked preprocessing or has failures")
    if score_manifest.get("score_rows") != 6500 or score_manifest.get("failed") != 0:
        raise RuntimeError("Scored pair rows do not match the locked cohort protocol")

    identity_rows = read_csv(out_dir / "test_identities.csv")
    selected_ids = {row["identity"] for row in identity_rows}
    if len(selected_ids) != lock["selection"]["selected_identity_count"]:
        raise RuntimeError("Selected identity count differs from the protocol lock")
    if digest_strings(selected_ids) != lock["selection"]["identity_hash"]:
        raise RuntimeError("Selected identities differ from the protocol lock")
    pair_rows = read_csv(out_dir / "test_pairs.csv")
    if len(pair_rows) != 6500 or len({row["pair_id"] for row in pair_rows}) != 6500:
        raise RuntimeError("Pair table is incomplete or contains duplicate pair IDs")
    if any(
        row["reference_identity"] not in selected_ids
        or row["probe_identity"] not in selected_ids
        for row in pair_rows
    ):
        raise RuntimeError("Pair table includes identities outside the locked cohort")
    if sum(int(row["label"]) == 1 for row in pair_rows) != 1500:
        raise RuntimeError("Genuine pair count differs from the lock")
    if sum(int(row["label"]) == 0 for row in pair_rows) != 5000:
        raise RuntimeError("Impostor pair count differs from the lock")

    fit_ids = read_ids(FIT_DIR / "dev_identities.csv")
    calibration_ids = read_ids(FIT_DIR / "test_identities.csv")
    prior_ids = read_ids(PREVIOUS_VALIDATION / "test_identities.csv")
    official_ids = {
        identity
        for row in read_csv(OFFICIAL_DIR / "test_pairs.csv")
        for identity in (row["reference_identity"], row["probe_identity"])
    }
    if selected_ids & (fit_ids | calibration_ids | prior_ids | official_ids):
        raise RuntimeError("New cohort overlaps a previously used identity partition")

    rows = load_metric_rows(out_dir, "test", split_override="test")
    if len(rows) != 6500 or {row.pair_id for row in rows} != {row["pair_id"] for row in pair_rows}:
        raise RuntimeError("Loaded score rows do not match the locked pair list")
    if any(row.split != "test" for row in rows):
        raise RuntimeError("Evaluation rows are not marked as held-out test")
    if any(not row.processed for row in rows):
        raise RuntimeError("Processing failures found despite a zero-failure score manifest")

    fit_rows = load_metric_rows(FIT_DIR, "dev")
    if {identity for row in fit_rows for identity in (row.ref_identity, row.probe_identity)} != fit_ids:
        raise RuntimeError("Fitting identity manifest differs from the loaded fitting rows")

    models: dict[str, Any] = {}
    scores: dict[str, np.ndarray] = {
        "global_cosine": np.fromiter((row.score for row in rows), dtype=np.float64)
    }
    for variant, features in ablation.VARIANTS.items():
        model = fit_metric_adapter(
            fit_rows,
            feature_specs=[(name, ablation.SUPPORTED_SCHEMA[name]) for name in features],
        )
        models[variant] = model
        scores[variant] = model.predict_proba(rows)

    frozen = ablation.load_saved_adapter(FROZEN_ADAPTER)
    reproduction_error = float(np.max(np.abs(frozen.predict_proba(rows) - scores["full_12"])))
    if reproduction_error > 1e-9:
        raise RuntimeError(f"Full adapter reproduction mismatch: {reproduction_error}")

    threshold_lock = lock["thresholds"]
    record_keys: list[tuple[float, str]] = []
    decisions: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    for alpha in ALPHAS:
        alpha_label = f"{alpha:.3%}"
        for variant in ("global_cosine", *ablation.VARIANTS.keys()):
            threshold_row = threshold_lock[variant][alpha_label]
            threshold = float(threshold_row["threshold"])
            model_scores = scores[variant]
            accepted = np.isfinite(model_scores) & (model_scores >= threshold)
            point = point_metrics(rows, accepted)
            key = (alpha, variant)
            record_keys.append(key)
            decisions.append(accepted)
            records.append({
                "alpha_target": alpha,
                "variant": variant,
                "frozen_threshold": threshold,
                "source_calibration_FMR": float(threshold_row["calibration_FMR"]),
                "source_calibration_TAR": float(threshold_row["calibration_TAR"]),
                "validation_AUC": ablation.auc_score(
                    np.fromiter((row.label for row in rows), dtype=np.int8), model_scores
                ),
                **point,
            })

    matrix = np.vstack(decisions)
    plan = lock["analysis_plan"]["uncertainty"]
    intervals, contrast_rows = cluster_bootstrap(
        rows,
        matrix,
        record_keys,
        replicates=int(plan["replicates"]),
        seed=int(plan["seed"]),
    )
    for record, key in zip(records, record_keys):
        record.update({
            "validation_TAR_ci_low_95": intervals[key]["TAR_ci_low_95"],
            "validation_TAR_ci_high_95": intervals[key]["TAR_ci_high_95"],
            "validation_FMR_ci_low_95": intervals[key]["FMR_ci_low_95"],
            "validation_FMR_ci_high_95": intervals[key]["FMR_ci_high_95"],
            "validation_FMR_upper_95_one_sided": intervals[key]["FMR_upper_95_one_sided"],
        })

    primary_alpha = float(lock["analysis_plan"]["primary_alpha"])
    primary_name = lock["analysis_plan"]["primary_contrast"]
    primary_parts = primary_name.removesuffix(" in TAR").split(" minus ")
    if len(primary_parts) != 2:
        raise RuntimeError("Malformed primary contrast in protocol lock")
    primary_pair = (primary_parts[0], primary_parts[1])
    primary_contrast = next(
        row for row in contrast_rows
        if float(row["alpha_target"]) == primary_alpha
        and CONTRASTS[row["contrast"]] == primary_pair
    )
    primary_method = next(
        row for row in records
        if float(row["alpha_target"]) == primary_alpha and row["variant"] == primary_parts[0]
    )
    candidate_method = next(
        row for row in records
        if float(row["alpha_target"]) == 0.005 and row["variant"] == "full_12"
    )
    fmr_limit = float(lock["analysis_plan"]["primary_fmr_limit"])
    primary_method_result = {
        **primary_method,
        "validation_FMR_point_at_or_below_limit": primary_method["validation_FMR"] <= fmr_limit,
        "validation_FMR_upper_at_or_below_limit": (
        primary_method["validation_FMR_upper_95_one_sided"] <= fmr_limit
        ),
    }
    candidate_method_result = {
        **candidate_method,
        "validation_FMR_point_at_or_below_limit": candidate_method["validation_FMR"] <= fmr_limit,
        "validation_FMR_upper_at_or_below_limit": (
        candidate_method["validation_FMR_upper_95_one_sided"] <= fmr_limit
        ),
    }

    output_paths = [
        out_dir / "ablation_validation_metrics.csv",
        out_dir / "ablation_paired_TAR_contrasts.csv",
        out_dir / "ablation_evaluation_manifest.json",
        out_dir / "ablation_validation_report.md",
    ]
    for path in output_paths:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")

    write_csv(output_paths[0], records)
    write_csv(output_paths[1], contrast_rows)
    manifest = {
        "experiment_id": lock["experiment_id"],
        "status": "completed; prospective internal replication on a newly reserved identity cohort",
        "code_version": CODE_VERSION,
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "research_scope": lock["research_scope"],
        "validation_role": lock["validation_role"],
        "feature_extraction": {
            "units": feature_manifest["units_total"],
            "success": feature_manifest["success"],
            "failures": feature_manifest["hard_failures"],
            "no_detect": feature_manifest["no_detect"],
            "backbone_sha256": feature_manifest["model_sha256"],
        },
        "pair_counts": score_manifest,
        "threshold_selection_on_new_cohort": False,
        "model_selection_on_new_cohort": False,
        "new_cohort_identity_overlap_counts": lock["selection"]["overlap_counts"],
        "primary_result": {
            "alpha_target": primary_alpha,
            "contrast": primary_name,
            **primary_contrast,
            "full_12": primary_method_result,
        },
        "candidate_result_at_0_5_percent": candidate_method_result,
        "full_12_saved_model_max_probability_difference": reproduction_error,
        "uncertainty": plan,
        "selection_history_caveat": lock["selection_caveat"],
        "input_sha256": {
            "protocol_lock.json": sha256(lock_path),
            "test_identities.csv": sha256(out_dir / "test_identities.csv"),
            "test_images.csv": sha256(out_dir / "test_images.csv"),
            "test_pairs.csv": sha256(out_dir / "test_pairs.csv"),
            "test_scores.csv": sha256(out_dir / "test_scores.csv"),
            "test_embeddings.npy": sha256(out_dir / "test_embeddings.npy"),
            "test_image_features.csv": sha256(out_dir / "test_image_features.csv"),
            "test_features_manifest.json": sha256(out_dir / "test_features_manifest.json"),
            "test_scores_manifest.json": sha256(out_dir / "test_scores_manifest.json"),
            "evaluate_survface_ablation_validation.py": sha256(Path(__file__).resolve()),
        },
        "outputs": [path.name for path in output_paths],
    }
    output_paths[2].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(output_paths[3], records, contrast_rows, manifest)
    return {
        "status": manifest["status"],
        "primary_result": manifest["primary_result"],
        "candidate_result_at_0_5_percent": manifest["candidate_result_at_0_5_percent"],
        "output_dir": str(out_dir),
    }


def write_report(
    path: Path,
    records: list[dict[str, Any]],
    contrasts: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    primary = manifest["primary_result"]
    candidate = manifest["candidate_result_at_0_5_percent"]
    lines = [
        "# SurvFace internal replication: feature ablation results",
        "",
        "This analysis uses a newly reserved identity-disjoint cohort from the existing SurvFace training set. It remains within the current 1:1 study and adds no dataset benchmark.",
        "",
        "**Selection-history caveat:** the primary contrast was chosen after earlier exploratory ablation results were seen. The new cohort, pair list, threshold table, and analysis plan were locked before feature extraction and scoring; this is a prospective internal replication of that contrast, not a study-wide preregistration or external validation.",
        "",
        f"## Primary result at {primary['alpha_target']:.1%} source-calibration FMR target",
        "",
        f"Primary contrast: `{primary['contrast']}`. Δ TAR = {primary['delta_TAR']:+.3%} (paired identity-cluster 95% CI [{primary['delta_TAR_ci_low_95']:+.3%}, {primary['delta_TAR_ci_high_95']:+.3%}]).",
        f"Full adapter TAR = {primary['full_12']['validation_TAR']:.3%} (95% CI [{primary['full_12']['validation_TAR_ci_low_95']:.3%}, {primary['full_12']['validation_TAR_ci_high_95']:.3%}]); FMR = {primary['full_12']['validation_FMR']:.3%} (one-sided 95% upper bound {primary['full_12']['validation_FMR_upper_95_one_sided']:.3%}).",
        f"The 1% FMR limit: point estimate {('at or below' if primary['full_12']['validation_FMR_point_at_or_below_limit'] else 'above')}; one-sided upper bound {('at or below' if primary['full_12']['validation_FMR_upper_at_or_below_limit'] else 'above')}.",
        "",
        "## Existing candidate at 0.5% source-calibration FMR target",
        "",
        f"Full adapter TAR = {candidate['validation_TAR']:.3%}; FMR = {candidate['validation_FMR']:.3%}; one-sided 95% FMR upper bound = {candidate['validation_FMR_upper_95_one_sided']:.3%}. The 1% FMR limit by point estimate is {('at or below' if candidate['validation_FMR_point_at_or_below_limit'] else 'above')}; the one-sided upper bound is {('at or below' if candidate['validation_FMR_upper_at_or_below_limit'] else 'above')}.",
        "",
        "## All frozen operating points",
        "",
        "| Alpha | Variant | TAR | 95% CI | FMR | FMR upper 95% | AUC |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        alpha = float(row["alpha_target"])
        tar = float(row["validation_TAR"])
        tar_low = float(row["validation_TAR_ci_low_95"])
        tar_high = float(row["validation_TAR_ci_high_95"])
        fmr = float(row["validation_FMR"])
        fmr_upper = float(row["validation_FMR_upper_95_one_sided"])
        auc = float(row["validation_AUC"])
        lines.append(
            f"| {alpha:.1%} | {row['variant']} | {tar:.3%} "
            f"| [{tar_low:.3%}, {tar_high:.3%}] "
            f"| {fmr:.3%} | {fmr_upper:.3%} "
            f"| {auc:.4f} |"
        )
    lines.extend([
        "",
        "## Paired contrasts",
        "",
        "| Alpha | Contrast | Δ TAR | Paired 95% CI |",
        "|---:|---|---:|---:|",
    ])
    for row in contrasts:
        alpha = float(row["alpha_target"])
        delta = float(row["delta_TAR"])
        low = float(row["delta_TAR_ci_low_95"])
        high = float(row["delta_TAR_ci_high_95"])
        lines.append(
            f"| {alpha:.1%} | {row['contrast']} | {delta:+.3%} "
            f"| [{low:+.3%}, {high:+.3%}] |"
        )
    lines.extend([
        "",
        "All thresholds came from the existing SurvFace calibration identities. Failed genuine attempts count as non-accepts for TAR; failed impostor attempts are excluded from FMR and reported. There were no processing failures in this cohort.",
        "The confidence intervals condition on the fitted models and frozen thresholds. Secondary contrasts are unadjusted and exploratory. See `protocol_lock.json` and `ablation_evaluation_manifest.json` for the full protocol, hashes, and result record.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    result = evaluate(args.out_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
