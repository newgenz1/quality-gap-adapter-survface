"""Lock a second score-blind identity cohort for frozen quality-gap replication.

Identity selection reads only SurvFace training image IDs and image counts.
The model, 0.50% development-FMR thresholds, pair protocol, and success rule
are frozen before this cohort's images are processed or scored.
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


OUT = ROOT / "research/outputs/survface_symmetric_quality_gap_replication_v1"
USED_COHORTS = {
    "first_internal_validation": ROOT / "research/outputs/survface_identity_validation_v1/test_identities.csv",
    "feature_ablation_validation": ROOT / "research/outputs/survface_ablation_validation_v1/test_identities.csv",
    "quality_gap_validation": ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1/test_identities.csv",
}
GAP_EXPLORATORY = ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1"
MEAN_EXPLORATORY = ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2"
GAP_MODEL = GAP_EXPLORATORY / "symmetric_gap_adapter_model.json"
GAP_THRESHOLD = GAP_EXPLORATORY / "symmetric_gap_adapter_threshold.json"
MEAN_MODEL = MEAN_EXPLORATORY / "symmetric_adapter_model.json"
MEAN_THRESHOLD = MEAN_EXPLORATORY / "symmetric_adapter_threshold.json"
OLD_MODEL = ROOT / "research/outputs/survface_holdout_adapter_split_v1/adapter/metric_adapter_model.json"
SELECTION_SEED = 20261105
PAIR_SEED = 20261106
BOOTSTRAP_SEED = 20261107
ALPHA = 0.005
FMR_LIMIT = 0.01
N_BOOTSTRAPS = 5000


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty replication directory: {OUT}")
    required = [
        ARCHIVE, CALIB_DIR / "dev_identities.csv", CALIB_DIR / "test_identities.csv",
        SURVFACE_TEST_PAIRS, GAP_MODEL, GAP_THRESHOLD, MEAN_MODEL, MEAN_THRESHOLD,
        OLD_MODEL, *USED_COHORTS.values(),
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen replication inputs: " + ", ".join(map(str, missing)))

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
    names = list(partitions)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = partitions[left] & partitions[right]
            if overlap:
                raise RuntimeError(f"Previously used partitions overlap: {left}/{right}: {len(overlap)}")
    excluded = set().union(*partitions.values())

    with zipfile.ZipFile(ARCHIVE) as archive:
        images, selected = select_unused_images(archive, excluded, SELECTION_SEED)
    replication_ids = set(selected["picked_identity_ids"])
    if len(replication_ids) != 600 or replication_ids & excluded:
        raise RuntimeError("Selected cohort is not 600 identities disjoint from all prior partitions")
    pairs = generate_pairs(
        images,
        "test",
        n_genuine=N_GENUINE,
        n_impostor=N_IMPOSTOR,
        seed=PAIR_SEED,
        max_genuine_per_identity=MAX_GENUINE_PER_IDENTITY,
        max_impostor_per_identity_pair=MAX_IMPOSTOR_PER_IDENTITY_PAIR,
    )
    pair_report = validate_pairs(pairs, replication_ids, "test")
    if pair_report.get("validated") is not True:
        raise RuntimeError("Replication pair protocol failed validation")

    gap_threshold_info = json.loads(GAP_THRESHOLD.read_text(encoding="utf-8"))
    mean_threshold_info = json.loads(MEAN_THRESHOLD.read_text(encoding="utf-8"))
    prior_lock = json.loads(
        (ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1/protocol_lock.json").read_text(encoding="utf-8")
    )
    thresholds = {
        "global_cosine": float(prior_lock["frozen_thresholds"]["global_cosine"]),
        "original_adapter": float(prior_lock["frozen_thresholds"]["original_adapter"]),
        "symmetric_pair_mean": float(mean_threshold_info["selected_threshold"]),
        "symmetric_mean_plus_gap": float(gap_threshold_info["selected_threshold"]),
    }
    model_hashes = {str(path): sha256(path) for path in (OLD_MODEL, MEAN_MODEL, GAP_MODEL)}
    threshold_hashes = {str(path): sha256(path) for path in (MEAN_THRESHOLD, GAP_THRESHOLD)}
    input_paths = [
        ARCHIVE,
        CALIB_DIR / "dev_identities.csv",
        CALIB_DIR / "test_identities.csv",
        SURVFACE_TEST_PAIRS,
        GAP_MODEL,
        GAP_THRESHOLD,
        MEAN_MODEL,
        MEAN_THRESHOLD,
        OLD_MODEL,
        ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1/protocol_lock.json",
        ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1/test_identities.csv",
        *USED_COHORTS.values(),
        Path(__file__).resolve(),
    ]

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(
        OUT / "test_identities.csv",
        ["identity", "image_count", "band", "genuine_capacity", "images_digest"],
        selected["identity_records"],
    )
    write_csv(OUT / "test_images.csv", ["identity", "path", "sha256"], selected["image_rows"])
    write_csv(OUT / "test_pairs.csv", PAIR_FIELDS, [asdict(pair) for pair in pairs])

    lock = {
        "experiment_id": "survface_symmetric_quality_gap_replication_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "second score-blind identity-disjoint post-selection replication; not yet processed or scored",
        "research_scope": "1:1 face verification; existing QMUL-SurvFace training_set; frozen backbone and adapters",
        "selection_history": "The candidate was selected after exploratory evaluation on previous SurvFace identity cohorts and existing benchmark outcomes. This cohort tests replication of that frozen candidate; study-wide selection remains retrospective.",
        "source": "unused identities from the existing QMUL-SurvFace training_set; no added dataset",
        "archive_sha256": sha256(ARCHIVE),
        "selection": {
            "seed": SELECTION_SEED,
            "identity_count": len(replication_ids),
            "rule": "sample 179 identities with exactly two source images and 421 with at least three; cap four images per identity; use identity IDs and image counts only",
            "eligible_remaining": {
                "total": selected["eligible_unused_identity_count"],
                "exactly_2_images": selected["eligible_unused_b2_count"],
                "at_least_3_images": selected["eligible_unused_b3plus_count"],
            },
            "identity_sha256": digest_strings(replication_ids),
            "overlap_counts": {name: len(replication_ids & ids) for name, ids in partitions.items()},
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
        "threshold_source": "existing identity-disjoint SurvFace development calibration partition; no threshold selection on replication identities",
        "development_fmr_target": ALPHA,
        "primary_comparison": "symmetric mean-plus-gap adapter minus symmetric pair-mean adapter TAR at the frozen 0.50% development-FMR candidate operating point",
        "success_rule": {
            "fmr": "quality-gap adapter point FMR <= 1.00% and one-sided 95% identity-cluster bootstrap upper bound <= 1.00%",
            "incremental_benefit": "lower bound of paired two-sided 95% identity-cluster bootstrap CI for TAR difference versus symmetric pair-mean adapter is > 0",
        },
        "uncertainty": {
            "method": "identity-cluster bootstrap; impostor pair weight is product of endpoint identity weights",
            "replicates": N_BOOTSTRAPS,
            "seed": BOOTSTRAP_SEED,
            "tar_and_delta_ci": "two-sided 95% percentile interval",
            "fmr_upper_bound": "one-sided 95th percentile",
        },
        "processing_failure_policy": "failed genuine attempts count as non-accepts; failed impostor attempts are excluded from FMR denominator and reported",
        "frozen_model_sha256": model_hashes,
        "frozen_threshold_file_sha256": threshold_hashes,
        "source_input_sha256": {str(path): sha256(path) for path in input_paths},
        "threshold_selection_used_replication_scores": False,
        "outputs_before_scoring": ["test_identities.csv", "test_images.csv", "test_pairs.csv", "protocol_lock.json"],
    }
    (OUT / "protocol_lock.json").write_text(
        json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT / "README.md").write_text(
        "# Second identity-disjoint SurvFace replication\n\n"
        "The quality-gap model, pair-mean comparator, and all thresholds are frozen in `protocol_lock.json`. Do not fit a model, change thresholds, or alter the success rule using this cohort. Identity selection used only the existing SurvFace training archive's IDs and image counts. The cohort is disjoint from fitting, threshold calibration, the official test, and all earlier internal cohorts. This is a post-selection replication, not a study-wide preregistered test.\n\n"
        "Run image features with `python -m research.features features --split test --out-dir research/outputs/survface_symmetric_quality_gap_replication_v1 --clean-only --no-detect`, then generate scores with `python -m research.features scores --split test --out-dir research/outputs/survface_symmetric_quality_gap_replication_v1 --no-detect`. Evaluate only with the locked model files, thresholds, and rule.\n",
        encoding="utf-8",
    )
    return lock


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
