"""Evaluate the frozen quality-gap adapter on its new locked SurvFace cohort."""

from __future__ import annotations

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

from research import symmetric_quality_adapter_exploratory as symmetric_mean  # noqa: E402
from research import symmetric_quality_gap_exploratory as quality_gap  # noqa: E402


OUT = ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1"
LOCK_PATH = OUT / "protocol_lock.json"
FIT_DIR = ROOT / "research/outputs/survface_calib"
FIRST_COHORT = ROOT / "research/outputs/survface_identity_validation_v1"
SECOND_COHORT = ROOT / "research/outputs/survface_ablation_validation_v1"
GAP_MODEL_PATH = ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1/symmetric_gap_adapter_model.json"
MEAN_MODEL_PATH = ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2/symmetric_adapter_model.json"
OLD_MODEL_PATH = ROOT / "research/outputs/survface_holdout_adapter_split_v1/adapter/metric_adapter_model.json"
BACKBONE_PATH = ROOT / "models/buffalo_l/w600k_r50.onnx"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def identity_set(path: Path) -> set[str]:
    return {row["identity"] for row in read_csv(path)}


def point_and_intervals(
    rows: list[Any], global_accept: np.ndarray, method_accept: np.ndarray
) -> tuple[dict[str, Any], dict[str, Any]]:
    intervals, paired = symmetric_mean.bootstrap(
        rows,
        {"global": global_accept, "adapter": method_accept},
        n_replicates=int(LOCK["uncertainty"]["replicates"]),
        seed=int(LOCK["uncertainty"]["seed"]),
    )
    return intervals, paired


def run() -> dict[str, Any]:
    for name in ("validation_metrics.csv", "paired_contrasts.csv", "validation_evaluation_manifest.json", "REPORT.md"):
        if (OUT / name).exists():
            raise FileExistsError(f"Refusing to overwrite prior evaluation artifact: {OUT / name}")
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing protocol lock: {LOCK_PATH}")
    global LOCK
    LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if LOCK.get("threshold_selection_used_new_validation_scores") is not False:
        raise RuntimeError("Protocol does not confirm frozen thresholds")
    if LOCK.get("experiment_id") != "survface_symmetric_quality_gap_validation_v1":
        raise RuntimeError("Unexpected protocol-lock experiment ID")

    frozen = LOCK["frozen_thresholds"]
    model_paths = {
        "original_adapter": OLD_MODEL_PATH,
        "symmetric_pair_mean": MEAN_MODEL_PATH,
        "symmetric_mean_plus_gap": GAP_MODEL_PATH,
    }
    for name, path in model_paths.items():
        expected = LOCK["frozen_model_sha256"][str(path)]
        if sha256(path) != expected:
            raise RuntimeError(f"Frozen {name} model changed after the protocol lock")
    for path_text, expected in LOCK["frozen_threshold_sha256"].items():
        if sha256(Path(path_text)) != expected:
            raise RuntimeError(f"Frozen threshold file changed: {path_text}")

    validation_ids = identity_set(OUT / "test_identities.csv")
    partitions = {
        "fit": identity_set(FIT_DIR / "dev_identities.csv"),
        "threshold_calibration": identity_set(FIT_DIR / "test_identities.csv"),
        "first_internal_cohort": identity_set(FIRST_COHORT / "test_identities.csv"),
        "second_internal_cohort": identity_set(SECOND_COHORT / "test_identities.csv"),
    }
    official_ids = {
        identity
        for row in read_csv(ROOT / "research/outputs/survface_experiment/test_pairs.csv")
        for identity in (row["reference_identity"], row["probe_identity"])
    }
    partitions["official_test"] = official_ids
    overlaps = {name: len(validation_ids & ids) for name, ids in partitions.items()}
    if any(overlaps.values()) or len(validation_ids) != 600:
        raise RuntimeError(f"Validation identity overlap or count error: {overlaps}")

    feature_manifest = json.loads((OUT / "test_features_manifest.json").read_text(encoding="utf-8"))
    score_manifest = json.loads((OUT / "test_scores_manifest.json").read_text(encoding="utf-8"))
    if feature_manifest.get("model_sha256") != sha256(BACKBONE_PATH):
        raise RuntimeError("Feature extraction used a different recognition checkpoint")
    if feature_manifest.get("no_detect") is not True:
        raise RuntimeError("Feature extraction does not match the locked no-detect pipeline")
    if int(score_manifest.get("score_rows", -1)) != 6500:
        raise RuntimeError("Unexpected number of score rows")

    pair_rows = read_csv(OUT / "test_pairs.csv")
    score_rows = read_csv(OUT / "test_scores.csv")
    if {row["pair_id"] for row in pair_rows} != {row["pair_id"] for row in score_rows}:
        raise RuntimeError("Scored pair IDs do not match the locked pair list")
    if any(row["processing_success"] != "1" for row in score_rows):
        raise RuntimeError("Unexpected processing failures; stop and review the failure policy")

    rows = symmetric_mean.prepare_rows(OUT, "test", mode="original", split_override="test")
    mean_rows = symmetric_mean.prepare_rows(OUT, "test", mode="pair_mean", split_override="test")
    gap_rows = quality_gap.prepare_gap_rows(OUT, "test", split_override="test")
    global_threshold = float(frozen["global_cosine"])
    processed = np.asarray([row.processed for row in rows], dtype=bool)
    global_accept = np.asarray([row.score >= global_threshold for row in rows]) & processed

    models = {
        "original_adapter": (symmetric_mean.load_adapter(OLD_MODEL_PATH), float(frozen["original_adapter"]), rows),
        "symmetric_pair_mean": (symmetric_mean.load_adapter(MEAN_MODEL_PATH), float(frozen["symmetric_pair_mean"]), mean_rows),
        "symmetric_mean_plus_gap": (symmetric_mean.load_adapter(GAP_MODEL_PATH), float(frozen["symmetric_mean_plus_gap"]), gap_rows),
    }
    accepted: dict[str, np.ndarray] = {"global_cosine": global_accept}
    for name, (model, threshold, variant_rows) in models.items():
        probability = model.predict_proba(variant_rows)
        accepted[name] = (probability >= threshold) & processed

    output_metrics: list[dict[str, Any]] = []
    pair_results: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for name, decisions in accepted.items():
        if name == "global_cosine":
            output_metrics.append({
                "method": name,
                "threshold": global_threshold,
                **symmetric_mean.point_metrics(rows, decisions),
            })
            continue
        intervals, paired = point_and_intervals(rows, global_accept, decisions)
        point = symmetric_mean.point_metrics(rows, decisions)
        output_metrics.append({
            "method": name,
            "threshold": models[name][1],
            **point,
            **intervals["adapter"],
            "delta_TAR_vs_global": paired["paired_TAR_delta_adapter_minus_global"],
            "delta_TAR_ci_low_95": paired["paired_TAR_delta_ci_low_95_two_sided"],
            "delta_TAR_ci_high_95": paired["paired_TAR_delta_ci_high_95_two_sided"],
            "passes_FMR_rule": bool(
                point["FMR"] <= float(LOCK["success_rule"]["fmr"].split("<= ")[1].split("%")[0]) / 100
                and intervals["adapter"]["FMR_upper_95_one_sided"] <= 0.01
            ) if name == "symmetric_mean_plus_gap" else "",
        })
        pair_results[name] = (intervals, paired)

    contrast_specs = [
        ("symmetric_mean_plus_gap_minus_symmetric_pair_mean", "symmetric_pair_mean", "symmetric_mean_plus_gap"),
        ("symmetric_mean_plus_gap_minus_global_cosine", "global_cosine", "symmetric_mean_plus_gap"),
        ("symmetric_mean_plus_gap_minus_original_adapter", "original_adapter", "symmetric_mean_plus_gap"),
    ]
    contrasts = []
    for label, baseline_name, candidate_name in contrast_specs:
        _, paired = point_and_intervals(rows, accepted[baseline_name], accepted[candidate_name])
        point_delta = (
            symmetric_mean.point_metrics(rows, accepted[candidate_name])["TAR"]
            - symmetric_mean.point_metrics(rows, accepted[baseline_name])["TAR"]
        )
        contrasts.append({
            "contrast": label,
            "delta_TAR": point_delta,
            "delta_TAR_ci_low_95": paired["paired_TAR_delta_ci_low_95_two_sided"],
            "delta_TAR_ci_high_95": paired["paired_TAR_delta_ci_high_95_two_sided"],
            "bootstrap_replicates": paired["valid_replicates"],
        })

    gap_metric = next(row for row in output_metrics if row["method"] == "symmetric_mean_plus_gap")
    primary_contrast = contrasts[0]
    success = bool(
        gap_metric["passes_FMR_rule"]
        and primary_contrast["delta_TAR_ci_low_95"] > 0
    )
    metrics_path = OUT / "validation_metrics.csv"
    contrasts_path = OUT / "paired_contrasts.csv"
    for path, data in ((metrics_path, output_metrics), (contrasts_path, contrasts)):
        with path.open("w", newline="", encoding="utf-8") as stream:
            fields = list(dict.fromkeys(key for row in data for key in row))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)

    inputs = [
        LOCK_PATH, OUT / "test_identities.csv", OUT / "test_images.csv", OUT / "test_pairs.csv",
        OUT / "test_scores.csv", OUT / "test_image_features.csv", OUT / "test_embeddings.npy",
        OUT / "test_features_manifest.json", OUT / "test_scores_manifest.json",
        *model_paths.values(), Path(__file__), Path(symmetric_mean.__file__), Path(quality_gap.__file__),
    ]
    manifest = {
        "experiment_id": LOCK["experiment_id"],
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed on the fresh locked identity cohort",
        "protocol_lock_sha256": sha256(LOCK_PATH),
        "evaluated_input_sha256": {str(path): sha256(path) for path in inputs},
        "processing_successes": int(sum(row["processing_success"] == "1" for row in score_rows)),
        "pair_count": len(score_rows),
        "primary_contrast": primary_contrast,
        "fmr_point": gap_metric["FMR"],
        "fmr_upper_95_one_sided": gap_metric["FMR_upper_95_one_sided"],
        "passes_combined_primary_rule": success,
        "selection_caveat": LOCK["selection_history"],
        "metrics_file": str(metrics_path),
        "contrasts_file": str(contrasts_path),
    }
    manifest_path = OUT / "validation_evaluation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report = [
        "# Fresh validation of the symmetric quality-gap adapter",
        "",
        "The model and threshold were frozen before this cohort was scored. This cohort is identity-disjoint from fitting, threshold calibration, the official test, and both earlier internal cohorts. The method was selected after earlier exploratory analyses, so this is a post-selection validation rather than a study-wide preregistered test.",
        "",
        f"- Cohort size: {len(validation_ids)} identities, {len(score_rows)} pairs; all pairs processed.",
        f"- Quality-gap adapter FMR: {gap_metric['FMR']:.2%}; one-sided 95% upper bound: {gap_metric['FMR_upper_95_one_sided']:.2%}.",
        f"- Primary TAR contrast versus symmetric pair-mean adapter: {primary_contrast['delta_TAR'] * 100:+.2f} pp (95% CI [{primary_contrast['delta_TAR_ci_low_95'] * 100:+.2f}, {primary_contrast['delta_TAR_ci_high_95'] * 100:+.2f}] pp).",
        f"- Combined FMR-and-incremental-benefit rule passed: {'yes' if success else 'no'}.",
        "",
        "See `validation_metrics.csv`, `paired_contrasts.csv`, and `validation_evaluation_manifest.json` for full results and hashes.",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
