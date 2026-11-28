"""Prepare a never-scored SurvFace cohort for the MDPI R1 confirmatory check (R1.1).

Identities come from the QMUL-SurvFace Face_Identification_Test_Set and must be
absent from the training set, from the official Face_Verification_Test_Set, and
from every identity/image/pair manifest already written under research/outputs.
Selection uses file names, identity image counts, and image-byte hashes only.

This script writes identity, image, and pair manifests, a frozen threshold table
copied from existing calibration outputs, and a protocol lock. It loads no
model and computes no embedding, quality feature, or score.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
import zipfile
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.prepare_qmagface_survface_comparison import (  # noqa: E402
    ARCHIVE,
    BUFFALO_MODEL,
    MAGFACE_CHECKPOINT,
    PAIR_MEAN_MODEL,
    PROPOSED_MODEL as GAP_MODEL,
    identity_sources,
    read_csv,
    sha256,
    write_csv,
)
from research.protocol import PAIR_FIELDS, generate_pairs, validate_pairs  # noqa: E402
from research.split import ImageRef  # noqa: E402

EXPERIMENT_ID = "mdpi_r1_fresh_idtest_cohort_v1"
OUT = ROOT / "research/outputs" / EXPERIMENT_ID
IDENTITY_SEED = 20261125
PAIR_SEED = 20261126
BOOTSTRAP_SEED = 20261127
BOOTSTRAP_REPLICATES = 5000
TARGET_GENUINE = 1500
N_IMPOSTOR = 5000
MAX_IMAGES_PER_IDENTITY = 4
MAX_GENUINE_PER_IDENTITY = 4
MAX_IMPOSTOR_PER_IDENTITY_PAIR = 1
TARGETS = [0.01, 0.005]

ID_TEST_PREFIX = "QMUL-SurvFace/Face_Identification_Test_Set/"
VERIFICATION_PREFIX = "QMUL-SurvFace/Face_Verification_Test_Set/"
TRAINING_PREFIX = "QMUL-SurvFace/training_set/"
FILENAME = re.compile(r"^(\d+)_cam(\d+)_(\d+)\.(?:jpg|jpeg|png|bmp)$", re.IGNORECASE)

V2_THRESHOLDS = ROOT / "research/outputs/qmagface_survface_comparison_v2/frozen_thresholds.csv"
V2_THRESHOLD_LOCK = ROOT / "research/outputs/qmagface_survface_comparison_v2/threshold_robustness_lock.json"
CONTROL_DIR = ROOT / "research/outputs/mdpi_r1_13d_interaction_control_v1"
CONTROL_THRESHOLDS = CONTROL_DIR / "frozen_thresholds.csv"
MODEL_13D = CONTROL_DIR / "13D_no_blur_interactions_model.json"
EVALUATION_REFERENCE_CODE = [
    ROOT / "research/analyze_qmagface_survface_comparison_v2.py",
    ROOT / "research/run_mdpi_13d_interaction_control_r1.py",
    ROOT / "research/metric_adapter.py",
    ROOT / "research/symmetric_quality_adapter_exploratory.py",
    ROOT / "research/symmetric_quality_gap_exploratory.py",
]


def identity_of(member: str) -> str | None:
    match = FILENAME.match(member.rsplit("/", 1)[-1])
    return match.group(1) if match else None


def frozen_threshold_rows() -> list[dict[str, Any]]:
    """Copy already-frozen strict-rule thresholds; no new-cohort data involved."""
    rows: list[dict[str, Any]] = []
    for row in read_csv(V2_THRESHOLDS):
        rows.append({
            "system": row["method"],
            "target_development_FMR": row["target_development_FMR"],
            "score_threshold": row["score_threshold"],
            "calibration_FMR": row["calibration_FMR"],
            "calibration_FMR_upper_95_one_sided": row["calibration_FMR_upper_95_one_sided"],
            "calibration_TAR": row["calibration_TAR"],
            "source_file": V2_THRESHOLDS.relative_to(ROOT).as_posix(),
        })
    for row in read_csv(CONTROL_THRESHOLDS):
        if row["model"] != "13D_no_blur_interactions":
            continue
        rows.append({
            "system": "buffalo_l_13d_no_blur_interactions",
            "target_development_FMR": row["target"],
            "score_threshold": row["score_threshold"],
            "calibration_FMR": row["calibration_FMR"],
            "calibration_FMR_upper_95_one_sided": row["calibration_FMR_upper_95_one_sided"],
            "calibration_TAR": row["calibration_TAR"],
            "source_file": CONTROL_THRESHOLDS.relative_to(ROOT).as_posix(),
        })
    # Consistency check: the 12-D and 15-D thresholds in both sources must agree.
    control = {(r["model"], r["target"]): r["score_threshold"] for r in read_csv(CONTROL_THRESHOLDS)}
    for system, model in (("buffalo_l_pair_mean_adapter", "12D_pair_mean"),
                          ("buffalo_l_quality_gap_adapter", "15D_with_gaps")):
        for row in rows:
            if row["system"] == system:
                other = control[(model, row["target_development_FMR"])]
                if abs(float(other) - float(row["score_threshold"])) > 1e-12:
                    raise RuntimeError(f"Threshold sources disagree for {system}: {row} vs {other}")
    return rows


def prepare() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {OUT}")
    required = [ARCHIVE, GAP_MODEL, PAIR_MEAN_MODEL, MODEL_13D, BUFFALO_MODEL, MAGFACE_CHECKPOINT,
                V2_THRESHOLDS, V2_THRESHOLD_LOCK, CONTROL_THRESHOLDS, *EVALUATION_REFERENCE_CODE]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen inputs: " + ", ".join(missing))

    excluded, exclusion_records = identity_sources()
    training_ids: set[str] = set()
    verification_ids: set[str] = set()
    candidates: dict[str, list[str]] = defaultdict(list)
    with zipfile.ZipFile(ARCHIVE) as archive:
        for member in archive.namelist():
            if member.endswith("/"):
                continue
            identity = identity_of(member)
            if member.startswith(TRAINING_PREFIX):
                parts = member.split("/")
                if len(parts) >= 4 and parts[2].isdigit():
                    training_ids.add(parts[2])
                if identity:
                    training_ids.add(identity)
            elif member.startswith(VERIFICATION_PREFIX) and identity:
                verification_ids.add(identity)
            elif member.startswith(ID_TEST_PREFIX) and identity:
                candidates[identity].append(member)

        # Deduplicate identical image bytes within an identity (gallery/probe copies).
        rng = random.Random(IDENTITY_SEED)
        relative_archive = ARCHIVE.resolve().relative_to(ROOT.resolve()).as_posix()
        eligible: dict[str, list[tuple[str, str]]] = {}
        duplicate_images_removed = 0
        for identity in sorted(candidates):
            if identity in training_ids or identity in verification_ids or identity in excluded:
                continue
            unique: dict[str, str] = {}
            for member in sorted(candidates[identity]):
                digest = hashlib.sha256(archive.read(member)).hexdigest()
                if digest in unique:
                    duplicate_images_removed += 1
                    continue
                unique[digest] = member
            if len(unique) >= 2:
                eligible[identity] = sorted((m, d) for d, m in unique.items())

    if not eligible:
        raise RuntimeError("No eligible never-used identities found")

    identity_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, str]] = []
    image_objects: dict[str, list[ImageRef]] = {}
    for identity in sorted(eligible):
        members = eligible[identity]
        selected = members if len(members) <= MAX_IMAGES_PER_IDENTITY else sorted(
            rng.sample(members, MAX_IMAGES_PER_IDENTITY))
        refs = []
        for member, digest in selected:
            path = f"{relative_archive}::{member}"
            refs.append(ImageRef(identity, path, digest))
            image_rows.append({"identity": identity, "path": path, "sha256": digest,
                               "source_subset": member[len(ID_TEST_PREFIX):].split("/")[0]})
        n = len(refs)
        identity_rows.append({
            "identity": identity,
            "image_count": n,
            "available_unique_images": len(members),
            "genuine_capacity": min(n * (n - 1) // 2, MAX_GENUINE_PER_IDENTITY),
            "images_digest": hashlib.sha256("\0".join(r.sha256 for r in refs).encode()).hexdigest(),
        })
        image_objects[identity] = refs

    capacity = sum(row["genuine_capacity"] for row in identity_rows)
    n_genuine = min(TARGET_GENUINE, capacity)
    pairs = generate_pairs(
        image_objects, "test",
        n_genuine=n_genuine, n_impostor=N_IMPOSTOR, seed=PAIR_SEED,
        max_genuine_per_identity=MAX_GENUINE_PER_IDENTITY,
        max_impostor_per_identity_pair=MAX_IMPOSTOR_PER_IDENTITY_PAIR,
    )
    selected_ids = set(eligible)
    fit_ids = {r["identity"] for r in read_csv(ROOT / "research/outputs/survface_calib/dev_identities.csv")}
    cal_ids = {r["identity"] for r in read_csv(ROOT / "research/outputs/survface_calib/test_identities.csv")}
    overlaps = {
        "fit": len(selected_ids & fit_ids),
        "threshold_calibration": len(selected_ids & cal_ids),
        "survface_training_set": len(selected_ids & training_ids),
        "official_verification_test_set": len(selected_ids & verification_ids),
        "all_previous_identity_image_and_pair_manifests": len(selected_ids & excluded),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Cohort is not identity-disjoint: {overlaps}")
    pair_report = validate_pairs(pairs, selected_ids, "test")
    if pair_report.get("validated") is not True:
        raise RuntimeError(f"Pair validation failed: {pair_report}")
    genuine = sum(1 for p in pairs if p.label == 1)
    impostor = sum(1 for p in pairs if p.label == 0)

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "test_identities.csv",
              ["identity", "image_count", "available_unique_images", "genuine_capacity", "images_digest"],
              identity_rows)
    write_csv(OUT / "test_images.csv", ["identity", "path", "sha256", "source_subset"], image_rows)
    write_csv(OUT / "test_pairs.csv", PAIR_FIELDS, [asdict(p) for p in pairs])
    thresholds = frozen_threshold_rows()
    with (OUT / "frozen_thresholds.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(thresholds[0]))
        writer.writeheader()
        writer.writerows(thresholds)

    locked_inputs = [Path(__file__), ARCHIVE, GAP_MODEL, PAIR_MEAN_MODEL, MODEL_13D, BUFFALO_MODEL,
                     MAGFACE_CHECKPOINT, V2_THRESHOLDS, V2_THRESHOLD_LOCK, CONTROL_THRESHOLDS,
                     *EVALUATION_REFERENCE_CODE]
    lock: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "cohort, pairs, frozen models, frozen thresholds, success rule, and analysis plan locked; no embedding, quality feature, or score has been computed for this cohort",
        "purpose": "Reviewer 1 comment 1 (MDPI inventions-4704448, R1): a same-source QMUL-SurvFace cohort that has never been scored. It was not defined before feature selection (the feature family was selected after exploratory analyses), but none of its identities or images has been scored, inspected, or used in any earlier analysis.",
        "data_source": "QMUL-SurvFace Face_Identification_Test_Set (gallery, mated_probe, unmated_probe) identities absent from the training set, the official verification test set, and all previous project manifests",
        "archive_sha256": sha256(ARCHIVE),
        "identity_selection": {
            "seed_for_image_subsampling": IDENTITY_SEED,
            "rule": "identity = numeric prefix of '<id>_cam<k>_<idx>' file name; exclude identities present in training_set, Face_Verification_Test_Set, or any identity/image/pair CSV under research/outputs; remove byte-identical duplicate images within an identity; keep identities with >= 2 unique images; cap at 4 images per identity, subsampled with the fixed seed using file names only",
            "candidate_identities_in_identification_test_set": len(candidates),
            "eligible_identities": len(selected_ids),
            "duplicate_images_removed": duplicate_images_removed,
            "selected_identity_sha256": hashlib.sha256("\0".join(sorted(selected_ids)).encode()).hexdigest(),
            "overlap_counts": overlaps,
            "excluded_manifest_sources": exclusion_records,
        },
        "pair_protocol": {
            "seed": PAIR_SEED,
            "genuine_rule": f"min({TARGET_GENUINE}, metadata-only genuine capacity); capacity = {capacity}",
            "genuine_pairs": genuine,
            "impostor_pairs": impostor,
            "max_genuine_pairs_per_identity": MAX_GENUINE_PER_IDENTITY,
            "max_impostor_pairs_per_identity_pair": MAX_IMPOSTOR_PER_IDENTITY_PAIR,
            "report": pair_report,
            "pair_file_sha256": sha256(OUT / "test_pairs.csv"),
        },
        "preprocessing": "identical to the SurvFace pipeline used for all earlier SurvFace cohorts: supplied crops resized to 112x112 without detection or alignment; blur, brightness, and contrast computed on the supplied crop before resizing; failures handled by the Section 3.1 accounting rule",
        "frozen_systems": {
            "buffalo_l_global_cosine": {"checkpoint_sha256": sha256(BUFFALO_MODEL)},
            "buffalo_l_pair_mean_adapter_12d": {"model_sha256": sha256(PAIR_MEAN_MODEL)},
            "buffalo_l_quality_gap_adapter_15d": {"model_sha256": sha256(GAP_MODEL)},
            "buffalo_l_13d_no_blur_interactions": {"model_sha256": sha256(MODEL_13D)},
            "magface50_cosine": {"checkpoint_sha256": sha256(MAGFACE_CHECKPOINT)},
            "qmagface50": {"alpha": 0.065984, "beta": 0.103799, "parameters_fitted_on_survface": False},
        },
        "threshold_protocol": {
            "targets": TARGETS,
            "rule": "thresholds already selected on the existing 600-identity calibration partition: maximize calibration TAR subject to empirical FMR <= target and one-sided 95% identity-cluster bootstrap upper FMR <= target; copied unchanged",
            "frozen_threshold_file_sha256": sha256(OUT / "frozen_thresholds.csv"),
            "new_cohort_data_used_for_thresholds": False,
        },
        "primary_hypothesis": "At the 1.00% development-FMR target, the 15-feature quality-gap adapter has higher TAR than the 12-feature pair-mean adapter on this cohort.",
        "success_criteria_all_required": [
            "the lower bound of the two-sided 95% identity-cluster bootstrap interval for paired TAR(15D) - TAR(12D) at the 1.00% target is above 0",
            "the 15D adapter's observed FMR at the 1.00% target is <= 1.00%",
            "the one-sided 95% identity-cluster bootstrap upper bound of the 15D adapter's FMR at the 1.00% target is <= 1.00%",
        ],
        "secondary_outcomes_reported_without_success_claim": [
            "the same paired contrast and FMR bounds at the 0.50% target",
            "15D minus 13D paired TAR at both targets",
            "TAR, FMR (false matches / impostor trials), one-sided 95% FMR upper bound, and AUC for every frozen system",
            "AUC difference 15D minus 12D",
            "descriptive same-camera-token and cross-camera-token strata (TAR and FMR per stratum)",
            "image-quality feature distributions compared with the earlier SurvFace cohorts",
        ],
        "statistics": {
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "resampling": "draw cohort identities with replacement; genuine pair weight is the endpoint multiplicity; impostor pair weight is the product of endpoint multiplicities",
            "intervals": "two-sided 95% percentile intervals for TAR and paired TAR differences; one-sided 95% upper bound for FMR",
        },
        "reporting_commitment": "All outcomes will be reported in the revision whether or not the success criteria are met. After scoring, no model, feature, threshold, preprocessing step, cohort membership, or pair will be changed for this cohort.",
        "evaluation_reference_code": "scoring and analysis reuse the locked implementations listed in input_sha256 (feature extraction, adapters, and the identity-cluster bootstrap of analyze_qmagface_survface_comparison_v2.py)",
        "input_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in locked_inputs},
        "outputs_written_before_any_scoring": [
            "test_identities.csv", "test_images.csv", "test_pairs.csv", "frozen_thresholds.csv",
            "protocol_lock.json", "README.md",
        ],
    }
    (OUT / "protocol_lock.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    (OUT / "README.md").write_text(
        "# Fresh never-scored SurvFace cohort (MDPI R1, Reviewer 1 comment 1)\n\n"
        f"{len(selected_ids)} identities from the QMUL-SurvFace identification test set that do not "
        "appear in the training set, the official verification test set, or any earlier project "
        f"manifest. {genuine} genuine and {impostor} impostor pairs.\n\n"
        "Models, thresholds, the success rule, and the analysis plan are fixed in `protocol_lock.json`. "
        "No embedding, quality feature, or score has been computed for this cohort. Commit this "
        "directory to version control before scoring so the lock carries an external timestamp.\n",
        encoding="utf-8")
    return lock


if __name__ == "__main__":
    result = prepare()
    print(json.dumps({k: result[k] for k in ("experiment_id", "created_utc", "status")}, indent=2))
    print(json.dumps({
        "identity_selection": {k: v for k, v in result["identity_selection"].items()
                               if k != "excluded_manifest_sources"},
        "pair_protocol": {k: v for k, v in result["pair_protocol"].items() if k != "report"},
    }, indent=2))
