"""Lock a fresh SurvFace identity cohort for the frozen quality-gap adapter."""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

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


OUT = ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1"
FIRST_COHORT = ROOT / "research/outputs/survface_identity_validation_v1"
SECOND_COHORT = ROOT / "research/outputs/survface_ablation_validation_v1"
GAP_EXPLORATORY = ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1"
MEAN_EXPLORATORY = ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2"
GAP_MODEL = GAP_EXPLORATORY / "symmetric_gap_adapter_model.json"
GAP_THRESHOLD = GAP_EXPLORATORY / "symmetric_gap_adapter_threshold.json"
MEAN_MODEL = MEAN_EXPLORATORY / "symmetric_adapter_model.json"
MEAN_THRESHOLD = MEAN_EXPLORATORY / "symmetric_adapter_threshold.json"
OLD_MODEL = ROOT / "research/outputs/survface_holdout_adapter_split_v1/adapter/metric_adapter_model.json"
SELECTION_SEED = 20261029
PAIR_SEED = 20261030
BOOTSTRAP_SEED = 20261104
ALPHA = 0.005
FMR_LIMIT = 0.01
N_BOOTSTRAPS = 5000


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def prepare() -> dict:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty cohort directory: {OUT}")
    required = [
        ARCHIVE, CALIB_DIR / "dev_identities.csv", CALIB_DIR / "test_identities.csv",
        SURVFACE_TEST_PAIRS, FIRST_COHORT / "test_identities.csv",
        SECOND_COHORT / "test_identities.csv", GAP_MODEL, GAP_THRESHOLD,
        MEAN_MODEL, MEAN_THRESHOLD, OLD_MODEL,
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen cohort/model inputs: " + ", ".join(map(str, missing)))

    fit_ids = read_ids(CALIB_DIR / "dev_identities.csv")
    calibration_ids = read_ids(CALIB_DIR / "test_identities.csv")
    official_ids = {
        identity
        for row in read_csv(SURVFACE_TEST_PAIRS)
        for identity in (row["reference_identity"], row["probe_identity"])
    }
    first_ids = read_ids(FIRST_COHORT / "test_identities.csv")
    second_ids = read_ids(SECOND_COHORT / "test_identities.csv")
    partitions = [fit_ids, calibration_ids, official_ids, first_ids, second_ids]
    for i, left in enumerate(partitions):
        for right in partitions[i + 1:]:
            if left & right:
                raise RuntimeError("Previously used identity partitions overlap")
    excluded = set().union(*partitions)

    with __import__("zipfile").ZipFile(ARCHIVE) as archive:
        images, selected = select_unused_images(archive, excluded, SELECTION_SEED)
    validation_ids = set(selected["picked_identity_ids"])
    if validation_ids & excluded or len(validation_ids) != 600:
        raise RuntimeError("Fresh validation identities are not 600-way disjoint")
    pairs = generate_pairs(
        images,
        "test",
        n_genuine=N_GENUINE,
        n_impostor=N_IMPOSTOR,
        seed=PAIR_SEED,
        max_genuine_per_identity=MAX_GENUINE_PER_IDENTITY,
        max_impostor_per_identity_pair=MAX_IMPOSTOR_PER_IDENTITY_PAIR,
    )
    pair_report = validate_pairs(pairs, validation_ids, "test")
    if pair_report.get("validated") is not True:
        raise RuntimeError("Generated pair protocol failed validation")

    gap_info = json.loads(GAP_THRESHOLD.read_text(encoding="utf-8"))
    mean_info = json.loads(MEAN_THRESHOLD.read_text(encoding="utf-8"))
    prior_thresholds = json.loads(
        (FIRST_COHORT / "protocol_lock.json").read_text(encoding="utf-8")
    )["predeclared_thresholds"]
    thresholds = {
        "global_cosine": float(prior_thresholds["global_cosine"]),
        "original_adapter": float(prior_thresholds["quality_aware_metric_adapter"]),
        "symmetric_pair_mean": float(mean_info["selected_threshold"]),
        "symmetric_mean_plus_gap": float(gap_info["selected_threshold"]),
    }
    model_hashes = {str(path): sha256(path) for path in (OLD_MODEL, MEAN_MODEL, GAP_MODEL)}
    threshold_hashes = {str(path): sha256(path) for path in (MEAN_THRESHOLD, GAP_THRESHOLD)}
    source_hashes = {
        str(path): sha256(path)
        for path in (
            ARCHIVE, CALIB_DIR / "dev_identities.csv", CALIB_DIR / "test_identities.csv",
            SURVFACE_TEST_PAIRS, FIRST_COHORT / "test_identities.csv",
            SECOND_COHORT / "test_identities.csv", GAP_MODEL, GAP_THRESHOLD,
            MEAN_MODEL, MEAN_THRESHOLD, OLD_MODEL, Path(__file__).resolve(),
        )
    }

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(
        OUT / "test_identities.csv",
        ["identity", "image_count", "band", "genuine_capacity", "images_digest"],
        selected["identity_records"],
    )
    write_csv(OUT / "test_images.csv", ["identity", "path", "sha256"], selected["image_rows"])
    write_csv(OUT / "test_pairs.csv", PAIR_FIELDS, [asdict(pair) for pair in pairs])

    lock = {
        "experiment_id": "survface_symmetric_quality_gap_validation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "fresh identity-disjoint post-selection validation; outcomes not yet scored",
        "research_scope": "1:1 face verification; existing QMUL-SurvFace source; frozen backbone and adapters",
        "selection_history": "The quality-gap feature was chosen after exploratory evaluation on earlier SurvFace cohorts. This cohort is new and score-blind, but the study-wide method-selection process is not preregistered.",
        "source": "QMUL-SurvFace training_set; no additional benchmark",
        "archive_sha256": sha256(ARCHIVE),
        "selection": {
            "seed": SELECTION_SEED,
            "identity_count": len(validation_ids),
            "rule": "sample 179 identities with exactly two source images and 421 with at least three; cap four images per identity; choose using identity IDs and image counts only",
            "eligible_remaining": {
                "total": selected["eligible_unused_identity_count"],
                "exactly_2_images": selected["eligible_unused_b2_count"],
                "at_least_3_images": selected["eligible_unused_b3plus_count"],
            },
            "identity_sha256": digest_strings(validation_ids),
            "overlap_counts": {
                "fit": len(validation_ids & fit_ids),
                "threshold_calibration": len(validation_ids & calibration_ids),
                "official_test": len(validation_ids & official_ids),
                "first_internal_cohort": len(validation_ids & first_ids),
                "second_internal_cohort": len(validation_ids & second_ids),
            },
        },
        "pair_protocol": {
            "seed": PAIR_SEED,
            "genuine_pairs": N_GENUINE,
            "impostor_pairs": N_IMPOSTOR,
            "max_genuine_pairs_per_identity": MAX_GENUINE_PER_IDENTITY,
            "max_impostor_pairs_per_identity_pair": MAX_IMPOSTOR_PER_IDENTITY_PAIR,
            "report": pair_report,
        },
        "feature_pipeline": {
            "condition": "native SurvFace low-resolution crops",
            "detection_alignment": "none; resize supplied face crop to 112x112",
            "backbone": "frozen buffalo_l/w600k_r50.onnx",
        },
        "frozen_thresholds": thresholds,
        "threshold_source": "existing identity-disjoint SurvFace development calibration set; no threshold fitting on this cohort",
        "development_fmr_target": ALPHA,
        "primary_comparison": "symmetric_mean_plus_gap minus symmetric_pair_mean TAR at the frozen 0.50% development-FMR operating point",
        "success_rule": {
            "fmr": "quality-gap adapter point FMR <= 1.00% and one-sided 95% identity-cluster bootstrap upper bound <= 1.00%",
            "incremental_benefit": "lower bound of paired 95% identity-cluster bootstrap CI for TAR difference versus symmetric pair-mean adapter is > 0",
        },
        "secondary_comparisons": ["quality-gap adapter minus global cosine", "quality-gap adapter minus original adapter"],
        "uncertainty": {
            "method": "identity-cluster bootstrap; impostor pair weight is product of endpoint identity weights",
            "replicates": N_BOOTSTRAPS,
            "seed": BOOTSTRAP_SEED,
            "tar_and_paired_delta_ci": "two-sided 95% percentile interval",
            "fmr_upper_bound": "one-sided 95th percentile",
        },
        "processing_failure_policy": "failed genuine attempts count as non-accepts; failed impostor attempts are excluded from FMR denominator and reported",
        "frozen_model_sha256": model_hashes,
        "frozen_threshold_sha256": threshold_hashes,
        "source_input_sha256": source_hashes,
        "threshold_selection_used_new_validation_scores": False,
        "outputs_before_scoring": ["test_identities.csv", "test_images.csv", "test_pairs.csv", "protocol_lock.json"],
    }
    (OUT / "protocol_lock.json").write_text(
        json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "README.md").write_text(
        "# Fresh SurvFace validation for the symmetric quality-gap adapter\n\n"
        "This cohort is disjoint from adapter fitting, threshold calibration, the official verification test, and both previously analyzed internal cohorts. The frozen feature-gap model and thresholds were recorded before image feature extraction and score generation. This is a post-selection validation because the feature family was chosen after earlier exploratory results.\n\n"
        "Do not refit the model or adjust the thresholds using this cohort. The primary decision rule is in `protocol_lock.json`.\n\n"
        "Run image features and scores with `python -m research.features features --split test --out-dir research/outputs/survface_symmetric_quality_gap_validation_v1 --clean-only --no-detect`, then repeat with stage `scores`; evaluate only with the frozen models and thresholds in the lock.\n",
        encoding="utf-8",
    )
    return lock


if __name__ == "__main__":
    print(json.dumps(prepare(), ensure_ascii=False, indent=2))
