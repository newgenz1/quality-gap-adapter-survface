"""Lock a fresh identity-disjoint cohort for the original frozen adapter.

Identity selection reads only SurvFace training identity IDs and image counts.
The original 12-feature adapter, global baseline, thresholds, pair protocol,
and pass criteria are frozen before any new cohort images are processed.
"""

from __future__ import annotations

import csv
import json
import sys
import zipfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.prepare_survface_identity_validation import (  # noqa: E402
    ARCHIVE,
    CALIB_DIR,
    MAX_GENUINE_PER_IDENTITY,
    MAX_IMPOSTOR_PER_IDENTITY_PAIR,
    N_GENUINE,
    N_IMPOSTOR,
    SURVFACE_TEST_PAIRS,
    digest_strings,
    read_ids,
    select_unused_images,
    sha256,
    write_csv,
)
from research.protocol import PAIR_FIELDS, generate_pairs, validate_pairs  # noqa: E402


OUT = ROOT / "research/outputs/survface_original_adapter_confirmation_v1"
SWEEP = ROOT / "research/outputs/survface_conservative_threshold_dev_v1/development_threshold_sweep.csv"
MODEL = ROOT / "research/outputs/survface_holdout_adapter_split_v1/adapter/metric_adapter_model.json"
BACKBONE = ROOT / "models/buffalo_l/w600k_r50.onnx"
USED_COHORTS = {
    "first_internal_validation": ROOT / "research/outputs/survface_identity_validation_v1/test_identities.csv",
    "feature_ablation_validation": ROOT / "research/outputs/survface_ablation_validation_v1/test_identities.csv",
    "quality_gap_validation": ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1/test_identities.csv",
    "quality_gap_replication": ROOT / "research/outputs/survface_symmetric_quality_gap_replication_v1/test_identities.csv",
}

SELECTION_SEED = 20261228
PAIR_SEED = 20261229
BOOTSTRAP_SEED = 20261230
ALPHA = 0.005
FMR_LIMIT = 0.01
N_BOOTSTRAPS = 5000
N_IDENTITIES = 600


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def locked_thresholds() -> dict[str, float]:
    with SWEEP.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = {
        row["method"]: float(row["selected_threshold"])
        for row in rows
        if abs(float(row["alpha_target"]) - ALPHA) < 1e-12
    }
    expected = {"global_cosine", "quality_aware_metric_adapter"}
    if set(selected) != expected:
        raise RuntimeError(f"Unexpected frozen threshold rows: {selected}")
    return selected


def main() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty confirmation directory: {OUT}")
    required = [
        ARCHIVE,
        CALIB_DIR / "dev_identities.csv",
        CALIB_DIR / "test_identities.csv",
        SURVFACE_TEST_PAIRS,
        SWEEP,
        MODEL,
        BACKBONE,
        *USED_COHORTS.values(),
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen inputs: " + ", ".join(map(str, missing)))

    partitions: dict[str, set[str]] = {
        "adapter_fit": read_ids(CALIB_DIR / "dev_identities.csv"),
        "threshold_calibration": read_ids(CALIB_DIR / "test_identities.csv"),
    }
    official_ids = {
        identity
        for row in read_csv(SURVFACE_TEST_PAIRS)
        for identity in (row["reference_identity"], row["probe_identity"])
    }
    partitions["official_test"] = official_ids
    for name, path in USED_COHORTS.items():
        partitions[name] = read_ids(path)
    partition_names = list(partitions)
    for i, left in enumerate(partition_names):
        for right in partition_names[i + 1:]:
            overlap = partitions[left] & partitions[right]
            if overlap:
                raise RuntimeError(f"Existing identity partitions overlap: {left}/{right}: {len(overlap)}")
    excluded = set().union(*partitions.values())

    with zipfile.ZipFile(ARCHIVE) as archive:
        images, selected = select_unused_images(archive, excluded, SELECTION_SEED)
    identities = set(selected["picked_identity_ids"])
    if len(identities) != N_IDENTITIES or identities & excluded:
        raise RuntimeError("Selected cohort is not the required size or is not identity-disjoint")

    pairs = generate_pairs(
        images,
        "test",
        n_genuine=N_GENUINE,
        n_impostor=N_IMPOSTOR,
        seed=PAIR_SEED,
        max_genuine_per_identity=MAX_GENUINE_PER_IDENTITY,
        max_impostor_per_identity_pair=MAX_IMPOSTOR_PER_IDENTITY_PAIR,
    )
    pair_report = validate_pairs(pairs, identities, "test")
    if pair_report.get("validated") is not True:
        raise RuntimeError(f"Frozen pair protocol failed validation: {pair_report}")

    thresholds = locked_thresholds()
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(
        OUT / "test_identities.csv",
        ["identity", "image_count", "band", "genuine_capacity", "images_digest"],
        selected["identity_records"],
    )
    write_csv(OUT / "test_images.csv", ["identity", "path", "sha256"], selected["image_rows"])
    write_csv(OUT / "test_pairs.csv", PAIR_FIELDS, [asdict(pair) for pair in pairs])

    input_paths = [
        ARCHIVE,
        CALIB_DIR / "dev_identities.csv",
        CALIB_DIR / "test_identities.csv",
        SURVFACE_TEST_PAIRS,
        SWEEP,
        MODEL,
        BACKBONE,
        *USED_COHORTS.values(),
        Path(__file__).resolve(),
    ]
    lock = {
        "experiment_id": "survface_original_adapter_confirmation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "protocol locked before image feature extraction and validation scoring",
        "study_selection_note": "This is a score-blind, identity-disjoint post-selection confirmation of the already selected thesis method; the study-wide method-selection process remains retrospective.",
        "research_scope": "1:1 face verification; original frozen 12-feature Quality-Aware Metric Adapter; no change to thesis scope",
        "source": "unused identities from the existing QMUL-SurvFace training_set; no new benchmark",
        "archive_sha256": sha256(ARCHIVE),
        "selection": {
            "seed": SELECTION_SEED,
            "identity_count": len(identities),
            "rule": "sample 179 identities with exactly two source images and 421 with at least three; cap sampled images at four per identity; select using identity IDs and image counts only",
            "eligible_remaining": {
                "total": selected["eligible_unused_identity_count"],
                "exactly_2_images": selected["eligible_unused_b2_count"],
                "at_least_3_images": selected["eligible_unused_b3plus_count"],
            },
            "identity_sha256": digest_strings(identities),
            "overlap_counts": {name: len(identities & ids) for name, ids in partitions.items()},
        },
        "pair_protocol": {
            "seed": PAIR_SEED,
            "genuine_pairs": N_GENUINE,
            "impostor_pairs": N_IMPOSTOR,
            "max_genuine_pairs_per_identity": MAX_GENUINE_PER_IDENTITY,
            "max_impostor_pairs_per_identity_pair": MAX_IMPOSTOR_PER_IDENTITY_PAIR,
            "report": pair_report,
            "pair_report": pair_report,
        },
        "feature_pipeline": {
            "condition": "native SurvFace low-resolution face crops",
            "detection_alignment": "none; use the supplied face crop and resize to 112x112, matching the frozen calibration pipeline",
            "backbone": str(BACKBONE.relative_to(ROOT)),
            "backbone_sha256": sha256(BACKBONE),
            "adapter_feature_schema": "the original 12 features in the frozen adapter; no retraining",
        },
        "frozen_thresholds": {
            "development_fmr_target": ALPHA,
            **thresholds,
            "accept_rule": "score >= frozen threshold",
            "source": str(SWEEP.relative_to(ROOT)),
            "source_sha256": sha256(SWEEP),
        },
        "predeclared_thresholds": {
            "development_fmr_target": ALPHA,
            "global_cosine": thresholds["global_cosine"],
            "quality_aware_metric_adapter": thresholds["quality_aware_metric_adapter"],
            "accept_rule": "score >= frozen threshold",
            "threshold_source_sha256": sha256(SWEEP),
            "adapter_model_sha256": sha256(MODEL),
        },
        "frozen_adapter_model": {
            "path": str(MODEL.relative_to(ROOT)),
            "sha256": sha256(MODEL),
        },
        "primary_comparison": "original adapter minus global cosine TAR at the frozen 0.50% development-FMR thresholds",
        "predeclared_success_rule": {
            "FMR": "adapter point FMR <= 1.00% and one-sided 95% identity-cluster-bootstrap upper bound <= 1.00%",
            "incremental_TAR": "lower bound of the paired two-sided 95% identity-cluster-bootstrap CI for adapter-minus-global TAR > 0",
            "interpretation": "Passing supports this frozen candidate on this SurvFace identity cohort only; it does not establish cross-camera or deployment performance.",
        },
        "predeclared_primary_criterion": (
            "The frozen adapter operating point passes only if validation point FMR <= 1.00% "
            "and the one-sided 95% upper percentile bound from identity-cluster bootstrap "
            "is <= 1.00%; incremental TAR is supported only if the paired two-sided 95% "
            "identity-cluster-bootstrap CI for adapter-minus-global TAR has lower bound > 0."
        ),
        "uncertainty": {
            "method": "identity-cluster bootstrap; genuine trial weight is reference identity multiplicity; impostor trial weight is product of endpoint identity multiplicities",
            "replicates": N_BOOTSTRAPS,
            "seed": BOOTSTRAP_SEED,
            "TAR_and_delta_interval": "two-sided 95th percentile interval",
            "FMR_upper_bound": "one-sided 95th percentile",
        },
        "predeclared_uncertainty_method": {
            "unit": "identity-cluster bootstrap",
            "replicates": N_BOOTSTRAPS,
            "seed": BOOTSTRAP_SEED,
            "FMR_bound": "one-sided 95th percentile upper bound",
            "TAR_and_paired_delta": "two-sided 95% percentile intervals",
        },
        "processing_failure_policy": "failed genuine attempts count as non-accepts; failed impostor attempts are excluded from the FMR denominator and reported",
        "threshold_selection_used_new_cohort_scores": False,
        "threshold_selection_used_new_validation_scores": False,
        "identity_hashes": {
            **{name: digest_strings(ids) for name, ids in partitions.items()},
            "new_validation": digest_strings(identities),
        },
        "overlap_counts": {name: len(identities & ids) for name, ids in partitions.items()},
        "source_input_sha256_before_scoring": {str(path.relative_to(ROOT)): sha256(path) for path in input_paths},
        "outputs_before_scoring": ["test_identities.csv", "test_images.csv", "test_pairs.csv", "protocol_lock.json"],
    }
    (OUT / "protocol_lock.json").write_text(
        json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT / "README.md").write_text(
        "# Frozen original-adapter confirmation\n\n"
        "This new cohort was selected by identity IDs and source-image counts only. The original 12-feature adapter, global cosine comparator, development-derived thresholds, pair protocol, and pass criteria are locked in `protocol_lock.json`. Do not refit or change thresholds using this cohort. This is an internal SurvFace-source, post-selection confirmation; it does not establish performance on a new camera/site.\n\n"
        "Run `python -m research.features features --split test --out-dir research/outputs/survface_original_adapter_confirmation_v1 --clean-only --no-detect`, then `python -m research.features scores --split test --out-dir research/outputs/survface_original_adapter_confirmation_v1 --no-detect`. Evaluate with `python -m research.evaluate_survface_identity_validation --out-dir research/outputs/survface_original_adapter_confirmation_v1`.\n",
        encoding="utf-8",
    )
    return lock


if __name__ == "__main__":
    result = main()
    print(json.dumps({
        "experiment_id": result["experiment_id"],
        "selected_identities": result["selection"]["identity_count"],
        "remaining_eligible": result["selection"]["eligible_remaining"],
        "overlap_counts": result["selection"]["overlap_counts"],
        "pair_report": result["pair_protocol"]["report"],
        "frozen_thresholds": result["frozen_thresholds"],
        "status": result["status"],
    }, indent=2, ensure_ascii=False))
