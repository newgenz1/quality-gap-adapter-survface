"""Evaluate the frozen quality-gap candidate on the second locked cohort."""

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

from research import prepare_survface_quality_gap_replication as preparation  # noqa: E402
from research import reanalyze_frozen_quality_gap_benchmarks as analysis  # noqa: E402
from research import symmetric_quality_adapter_exploratory as mean_base  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap_base  # noqa: E402


OUT = ROOT / "research/outputs/survface_symmetric_quality_gap_replication_v1"
LOCK_PATH = OUT / "protocol_lock.json"
FIT_DIR = ROOT / "research/outputs/survface_calib"
FIRST_COHORT = ROOT / "research/outputs/survface_identity_validation_v1"
SECOND_COHORT = ROOT / "research/outputs/survface_ablation_validation_v1"
PRIOR_GAP_COHORT = ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1"
GAP_MODEL = gap_base.OUT / "symmetric_gap_adapter_model.json"
MEAN_MODEL = mean_base.OUT / "symmetric_adapter_model.json"
OLD_MODEL = mean_base.OLD_MODEL_PATH
BACKBONE = ROOT / "models/buffalo_l/w600k_r50.onnx"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> dict[str, Any]:
    for name in (
        "replication_metrics.csv", "paired_TAR_contrasts.csv",
        "pair_predictions.csv", "replication_evaluation_manifest.json", "REPORT.md",
    ):
        if (OUT / name).exists():
            raise FileExistsError(f"Refusing to overwrite evaluation artifact: {OUT / name}")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if lock.get("experiment_id") != "survface_symmetric_quality_gap_replication_v1":
        raise RuntimeError("Unexpected replication protocol lock")
    if lock.get("threshold_selection_used_replication_scores") is not False:
        raise RuntimeError("Protocol lock does not confirm frozen thresholds")

    frozen_paths = {
        OLD_MODEL: lock["frozen_model_sha256"][str(OLD_MODEL)],
        MEAN_MODEL: lock["frozen_model_sha256"][str(MEAN_MODEL)],
        GAP_MODEL: lock["frozen_model_sha256"][str(GAP_MODEL)],
    }
    for path, expected in frozen_paths.items():
        if analysis.sha256(path) != expected:
            raise RuntimeError(f"Frozen model changed after protocol lock: {path}")
    for path_text, expected in lock["frozen_threshold_file_sha256"].items():
        if analysis.sha256(Path(path_text)) != expected:
            raise RuntimeError(f"Frozen threshold file changed: {path_text}")

    validation_ids = preparation.read_ids(OUT / "test_identities.csv")
    partitions = {
        "adapter_fit": preparation.read_ids(FIT_DIR / "dev_identities.csv"),
        "threshold_calibration": preparation.read_ids(FIT_DIR / "test_identities.csv"),
        "first_internal_validation": preparation.read_ids(FIRST_COHORT / "test_identities.csv"),
        "feature_ablation_validation": preparation.read_ids(SECOND_COHORT / "test_identities.csv"),
        "quality_gap_validation": preparation.read_ids(PRIOR_GAP_COHORT / "test_identities.csv"),
    }
    official_ids = {
        identity for row in read_csv(ROOT / "research/outputs/survface_experiment/test_pairs.csv")
        for identity in (row["reference_identity"], row["probe_identity"])
    }
    partitions["official_test"] = official_ids
    overlaps = {name: len(validation_ids & identities) for name, identities in partitions.items()}
    if len(validation_ids) != 600 or any(overlaps.values()):
        raise RuntimeError(f"Replication identity overlap/count failure: {overlaps}")
    identity_digest = preparation.digest_strings(validation_ids)
    if identity_digest != lock["selection"]["identity_sha256"]:
        raise RuntimeError("Replication identity list differs from protocol lock")

    feature_manifest = json.loads((OUT / "test_features_manifest.json").read_text(encoding="utf-8"))
    score_manifest = json.loads((OUT / "test_scores_manifest.json").read_text(encoding="utf-8"))
    if feature_manifest.get("model_sha256") != analysis.sha256(BACKBONE):
        raise RuntimeError("Feature extraction used a different backbone")
    if feature_manifest.get("no_detect") is not True:
        raise RuntimeError("Feature extraction differs from locked no-detect preprocessing")
    if int(score_manifest.get("score_rows", -1)) != 6500:
        raise RuntimeError("Expected one score row per locked pair")

    locked_pairs = read_csv(OUT / "test_pairs.csv")
    score_rows = read_csv(OUT / "test_scores.csv")
    if len(locked_pairs) != 6500 or {r["pair_id"] for r in locked_pairs} != {r["pair_id"] for r in score_rows}:
        raise RuntimeError("Score rows do not match the locked pair list")
    pair_map = {r["pair_id"]: r for r in locked_pairs}
    if any(int(row["label"]) != int(pair_map[row["pair_id"]]["label"]) for row in score_rows):
        raise RuntimeError("Scored pair labels differ from the locked pair list")

    rows = mean_base.prepare_rows(OUT, "test", mode="original", split_override="test")
    mean_rows = mean_base.prepare_rows(OUT, "test", mode="pair_mean", split_override="test")
    gap_rows = gap_base.prepare_gap_rows(OUT, "test", split_override="test")
    if len(rows) != 6500 or [r.pair_id for r in rows] != [r.pair_id for r in gap_rows]:
        raise RuntimeError("Metric feature rows do not match the frozen pairs")

    thresholds = lock["frozen_thresholds"]
    processed = np.asarray([row.processed for row in rows], dtype=bool)
    probabilities = {
        "global_cosine": np.asarray([row.score for row in rows], dtype=float),
        "original_adapter": mean_base.load_adapter(OLD_MODEL).predict_proba(rows),
        "symmetric_pair_mean": mean_base.load_adapter(MEAN_MODEL).predict_proba(mean_rows),
        "symmetric_mean_plus_gap": mean_base.load_adapter(GAP_MODEL).predict_proba(gap_rows),
    }
    accepted = {
        name: (probabilities[name] >= float(thresholds[name])) & processed
        for name in probabilities
    }
    intervals, pairwise = analysis.identity_cluster_bootstrap(
        rows, accepted, seed=int(lock["uncertainty"]["seed"])
    )

    metrics: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    labels = np.asarray([row.label for row in rows], dtype=int)
    for name, scores in probabilities.items():
        point = analysis.point_metrics(rows, accepted[name])
        valid = processed & np.isfinite(scores)
        point.update({
            "method": name,
            "threshold": float(thresholds[name]),
            "AUC": analysis.auc_rank(labels[valid], scores[valid]),
            "processed_pairs_for_AUC": int(valid.sum()),
            "total_pairs": len(rows),
            **intervals[name],
        })
        metrics.append(point)

    for row_index, row in enumerate(rows):
        rec: dict[str, Any] = {
            "pair_id": row.pair_id,
            "label": row.label,
            "reference_identity": row.ref_identity,
            "probe_identity": row.probe_identity,
            "processed": row.processed,
        }
        for name in probabilities:
            rec[f"{name}_score"] = float(probabilities[name][row_index])
            rec[f"{name}_accept"] = bool(accepted[name][row_index])
        predictions.append(rec)

    primary_name = "symmetric_mean_plus_gap_minus_symmetric_pair_mean"
    primary = pairwise[primary_name]
    gap_metrics = next(row for row in metrics if row["method"] == "symmetric_mean_plus_gap")
    fmr_limit = float(lock["success_rule"]["fmr"].split("<= ")[1].split("%")[0]) / 100
    fmr_pass = bool(
        gap_metrics["FMR"] <= fmr_limit
        and gap_metrics["FMR_upper_95_one_sided"] <= fmr_limit
    )
    incremental_pass = primary["delta_TAR_ci_low_95"] > 0
    success = fmr_pass and incremental_pass
    contrast_rows = [
        {"contrast": name, **value}
        for name, value in pairwise.items()
        if name in {
            primary_name,
            "symmetric_mean_plus_gap_minus_global_cosine",
            "symmetric_mean_plus_gap_minus_original_adapter",
        }
    ]

    write_csv(OUT / "replication_metrics.csv", metrics)
    write_csv(OUT / "paired_TAR_contrasts.csv", contrast_rows)
    write_csv(OUT / "pair_predictions.csv", predictions)
    input_paths = [
        LOCK_PATH, OUT / "test_identities.csv", OUT / "test_images.csv", OUT / "test_pairs.csv",
        OUT / "test_scores.csv", OUT / "test_image_features.csv", OUT / "test_embeddings.npy",
        OUT / "test_features_manifest.json", OUT / "test_scores_manifest.json",
        Path(__file__), Path(preparation.__file__), Path(mean_base.__file__), Path(gap_base.__file__),
        *frozen_paths.keys(),
    ]
    manifest = {
        "experiment_id": lock["experiment_id"],
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed under frozen post-selection replication protocol",
        "protocol_lock_sha256": analysis.sha256(LOCK_PATH),
        "input_sha256": {str(path): analysis.sha256(path) for path in input_paths},
        "identity_overlap_counts": overlaps,
        "processing_successes": int(processed.sum()),
        "processing_failures": int((~processed).sum()),
        "primary_contrast": primary,
        "quality_gap_fmr": gap_metrics["FMR"],
        "quality_gap_fmr_upper_95_one_sided": gap_metrics["FMR_upper_95_one_sided"],
        "fmr_rule_pass": fmr_pass,
        "incremental_tar_rule_pass": incremental_pass,
        "combined_rule_pass": success,
    }
    (OUT / "replication_evaluation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report = [
        "# Second identity-disjoint replication of the quality-gap adapter",
        "",
        "The candidate and thresholds were frozen before this cohort was scored. The cohort is disjoint from adapter fitting, threshold calibration, the official test, and all previous internal cohorts. Because the candidate was selected after exploratory results, this is a post-selection replication, not a study-wide preregistered test.",
        "",
        f"- Cohort: 600 identities, 6,500 pairs; successfully processed {int(processed.sum())}, failures {int((~processed).sum())}.",
        f"- Frozen quality-gap operating point: threshold {float(thresholds['symmetric_mean_plus_gap']):.6f}; FMR {gap_metrics['FMR']:.2%}; one-sided 95% upper bound {gap_metrics['FMR_upper_95_one_sided']:.2%}.",
        f"- Primary TAR difference versus pair-mean: {primary['delta_TAR'] * 100:+.2f} pp (95% CI [{primary['delta_TAR_ci_low_95'] * 100:+.2f}, {primary['delta_TAR_ci_high_95'] * 100:+.2f}] pp).",
        f"- FMR rule passed: {'yes' if fmr_pass else 'no'}; incremental-benefit rule passed: {'yes' if incremental_pass else 'no'}; combined rule passed: {'yes' if success else 'no'}.",
        "",
        "These estimates apply only to this held-out identity cohort from the existing SurvFace source. See the CSVs and manifest for all methods, uncertainty intervals, failures, and hashes.",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
