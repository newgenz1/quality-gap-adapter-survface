"""Prepare the remaining score-blind SurvFace cohort for a robust-threshold rerun.

All currently unused identities are selected from the existing SurvFace
training source using identity/image-count metadata only. This script writes
identity, image, and pair manifests, but generates no model scores.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import subprocess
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
    PROPOSED_MODEL as GAP_MODEL,
    MAGFACE_CHECKPOINT,
    PAIR_MEAN_MODEL,
    QMAGFACE_ROOT,
    QMAGFACE_SCORER,
    MAGFACE_NETWORK,
    MAGFACE_IRESNET,
    identity_sources,
    read_csv,
    sha256,
    write_csv,
)
from research.protocol import PAIR_FIELDS, generate_pairs, validate_pairs  # noqa: E402


OUT = ROOT / "research/outputs/qmagface_survface_comparison_v2"
IDENTITY_SEED = 20261105
PAIR_SEED = 20261106
BOOTSTRAP_SEED = 20261107
BOOTSTRAP_REPLICATES = 5000
N_GENUINE = 1500
N_IMPOSTOR = 5000
MAX_IMAGES_PER_IDENTITY = 4
MAX_GENUINE_PER_IDENTITY = 4
MAX_IMPOSTOR_PER_IDENTITY_PAIR = 1
TARGETS = [0.01, 0.005]
ALPHA_Q = 0.065984
BETA_Q = 0.103799


def repository_commit() -> str:
    result = subprocess.run(
        ["git", "-C", str(QMAGFACE_ROOT), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    )
    return result.stdout.strip()


def prepare() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {OUT}")
    excluded, exclusion_records = identity_sources()
    grouped: dict[str, list[str]] = defaultdict(list)
    source_training_ids: set[str] = set()
    with zipfile.ZipFile(ARCHIVE) as archive:
        for member in archive.namelist():
            parts = member.split("/")
            if (len(parts) >= 4 and parts[0] == "QMUL-SurvFace"
                    and parts[1] == "training_set" and parts[2].isdigit()
                    and Path(parts[-1]).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}):
                source_training_ids.add(parts[2])
                grouped[parts[2]].append(member)

        remaining = {
            identity: sorted(members)
            for identity, members in grouped.items()
            if identity not in excluded and len(members) >= 2
        }
        if not remaining:
            raise RuntimeError("No unused SurvFace training identities remain")

        rng = random.Random(IDENTITY_SEED)
        relative_archive = ARCHIVE.resolve().relative_to(ROOT.resolve()).as_posix()
        image_refs: dict[str, list[dict[str, str]]] = {}
        identity_rows: list[dict[str, Any]] = []
        image_rows: list[dict[str, str]] = []
        for identity in sorted(remaining):
            members = remaining[identity]
            selected = members if len(members) <= MAX_IMAGES_PER_IDENTITY else sorted(
                rng.sample(members, MAX_IMAGES_PER_IDENTITY)
            )
            refs: list[dict[str, str]] = []
            hashes: list[str] = []
            for member in selected:
                digest = hashlib.sha256(archive.read(member)).hexdigest()
                image_path = f"{relative_archive}::{member}"
                refs.append({"identity": identity, "path": image_path, "sha256": digest})
                image_rows.append({"identity": identity, "path": image_path, "sha256": digest})
                hashes.append(digest)
            digest = hashlib.sha256("\0".join(hashes).encode()).hexdigest()
            n = len(refs)
            identity_rows.append({
                "identity": identity,
                "image_count": n,
                "genuine_capacity": min(n * (n - 1) // 2, MAX_GENUINE_PER_IDENTITY),
                "images_digest": digest,
            })
            image_refs[identity] = refs

        capacity = sum(row["genuine_capacity"] for row in identity_rows)
        if capacity < N_GENUINE:
            raise RuntimeError(
                f"Remaining cohort genuine capacity {capacity} is below required {N_GENUINE}"
            )
        possible_impostors = len(remaining) * (len(remaining) - 1) // 2
        if possible_impostors < N_IMPOSTOR:
            raise RuntimeError("Remaining cohort has insufficient identity-pair capacity for impostors")

        from research.split import ImageRef
        image_objects = {
            identity: [ImageRef(row["identity"], row["path"], row["sha256"])
                       for row in refs]
            for identity, refs in image_refs.items()
        }
        pairs = generate_pairs(
            image_objects,
            "test",
            n_genuine=N_GENUINE,
            n_impostor=N_IMPOSTOR,
            seed=PAIR_SEED,
            max_genuine_per_identity=MAX_GENUINE_PER_IDENTITY,
            max_impostor_per_identity_pair=MAX_IMPOSTOR_PER_IDENTITY_PAIR,
        )

    selected_ids = set(remaining)
    prior_fit_ids = {row["identity"] for row in read_csv(ROOT / "research/outputs/survface_calib/dev_identities.csv")}
    prior_cal_ids = {row["identity"] for row in read_csv(ROOT / "research/outputs/survface_calib/test_identities.csv")}
    overlaps = {
        "fit": len(selected_ids & prior_fit_ids),
        "threshold_calibration": len(selected_ids & prior_cal_ids),
        "all_previous_identity_image_and_pair_manifests": len(selected_ids & excluded),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Remaining cohort is not identity-disjoint: {overlaps}")
    pair_report = validate_pairs(pairs, selected_ids, "test")
    if pair_report.get("validated") is not True:
        raise RuntimeError(f"Pair validation failed: {pair_report}")

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "test_identities.csv", [
        "identity", "image_count", "genuine_capacity", "images_digest",
    ], identity_rows)
    write_csv(OUT / "test_images.csv", ["identity", "path", "sha256"], image_rows)
    write_csv(OUT / "test_pairs.csv", PAIR_FIELDS, [asdict(pair) for pair in pairs])

    locked_inputs = [
        Path(__file__), ARCHIVE,
        ROOT / "research/outputs/survface_calib/dev_identities.csv",
        ROOT / "research/outputs/survface_calib/test_identities.csv",
        ROOT / "research/outputs/survface_calib/test_pairs.csv",
        ROOT / "research/outputs/survface_calib/test_scores.csv",
        ROOT / "research/outputs/survface_calib/test_image_features.csv",
        ROOT / "research/outputs/survface_calib/test_embeddings.npy",
        GAP_MODEL, PAIR_MEAN_MODEL, BUFFALO_MODEL, MAGFACE_CHECKPOINT,
        QMAGFACE_SCORER, MAGFACE_NETWORK, MAGFACE_IRESNET,
    ]
    lock = {
        "experiment_id": "qmagface_survface_comparison_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "all remaining unused identities and pair protocol frozen before threshold robustness analysis and new-cohort scoring",
        "research_scope": "1:1 verification; existing QMUL-SurvFace source; original thesis title and primary method unchanged",
        "selection_history": "This cohort uses all identities with at least two source images remaining after exclusion of every previous identity/image/pair manifest. The feature family was selected after earlier exploratory analyses; this is post-selection internal validation, not a study-wide preregistered test.",
        "data_source": "QMUL-SurvFace training_set identities absent from all previous project identity/image/pair manifests",
        "archive_sha256": sha256(ARCHIVE),
        "identity_selection": {
            "seed_for_image_subsampling": IDENTITY_SEED,
            "identities": len(selected_ids),
            "rule": "include every remaining identity with at least two source images; cap at four images per identity; subsample using identity/image-count metadata only",
            "source_training_identity_count": len(source_training_ids),
            "remaining_eligible_identity_count": len(remaining),
            "selected_identity_sha256": hashlib.sha256("\0".join(sorted(selected_ids)).encode()).hexdigest(),
            "overlap_counts": overlaps,
            "excluded_manifest_sources": exclusion_records,
        },
        "pair_protocol": {
            "seed": PAIR_SEED,
            "genuine_pairs": N_GENUINE,
            "impostor_pairs": N_IMPOSTOR,
            "max_genuine_pairs_per_identity": MAX_GENUINE_PER_IDENTITY,
            "max_impostor_pairs_per_identity_pair": MAX_IMPOSTOR_PER_IDENTITY_PAIR,
            "report": pair_report,
            "pair_file_sha256": sha256(OUT / "test_pairs.csv"),
        },
        "threshold_protocol": {
            "targets": TARGETS,
            "calibration_source": "existing 600-identity SurvFace threshold-calibration partition; no new-cohort scores",
            "rule": "for each method and target, maximize calibration TAR subject to empirical calibration FMR <= target and one-sided 95% identity-cluster bootstrap upper bound <= target; freeze thresholds before scoring this cohort",
            "bootstrap": {
                "replicates": BOOTSTRAP_REPLICATES,
                "seed": BOOTSTRAP_SEED,
                "identity_resampling": "sample identities with replacement; genuine pair weight is endpoint multiplicity; impostor pair weight is the product of endpoint multiplicities",
            },
            "new_cohort_scores_used_for_threshold_selection": False,
            "threshold_file_sha256": "to be set in threshold_robustness_lock.json before evaluation",
        },
        "systems": {
            "buffalo_l_global_cosine": {"checkpoint_sha256": sha256(BUFFALO_MODEL)},
            "buffalo_l_pair_mean_adapter": {"model_sha256": sha256(PAIR_MEAN_MODEL)},
            "buffalo_l_quality_gap_adapter": {"model_sha256": sha256(GAP_MODEL)},
            "magface50_cosine": {
                "checkpoint_sha256": sha256(MAGFACE_CHECKPOINT),
                "score": "cosine similarity of L2-normalized MagFace iResNet-50 embeddings",
            },
            "qmagface50": {
                "official_code_commit": repository_commit(),
                "alpha": ALPHA_Q,
                "beta": BETA_Q,
                "parameters_fitted_on_survface": False,
            },
        },
        "primary_outcome": "paired TAR difference: buffalo_l quality-gap adapter minus buffalo_l pair-mean adapter at the conservative 1.00% development-FMR target, with validation FMR and one-sided 95% upper bound",
        "secondary_outcomes": [
            "all methods at the 1.00% conservative target",
            "all methods at the 0.50% conservative candidate",
            "same-backbone quality-gap versus pair-mean contrast at both targets",
            "QMagFace versus MagFace cosine within the same encoder",
            "system-level quality-gap adapter versus QMagFace comparison",
            "AUC for each system",
        ],
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in locked_inputs},
        "outputs_written_before_any_new_cohort_scoring": [
            "test_identities.csv", "test_images.csv", "test_pairs.csv", "protocol_lock.json",
        ],
    }
    (OUT / "protocol_lock.json").write_text(
        json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT / "README.md").write_text(
        "# Conservative-threshold QMagFace comparison, version 2\n\n"
        "This additive internal validation uses all 519 currently unused SurvFace identities (subject to the identity manifests recorded in the protocol lock). The new cohort contains no model scores yet.\n\n"
        "Thresholds will be selected only from the existing 600-identity calibration partition. The selection rule requires both the empirical FMR and the one-sided 95% identity-cluster bootstrap upper bound to meet each target. The threshold table must be frozen before scoring this cohort.\n\n"
        "The 1:1 task, existing title, and primary method remain unchanged. This remains post-selection validation within the SurvFace source, not external-site validation.\n",
        encoding="utf-8",
    )
    return lock


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2, ensure_ascii=False))
