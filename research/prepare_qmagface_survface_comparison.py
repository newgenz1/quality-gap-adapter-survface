"""Prepare a score-blind, identity-disjoint QMagFace comparison cohort.

This creates only identity manifests, pair lists, and a protocol lock. It does
not extract embeddings, load model predictions, calibrate thresholds, or score
the new cohort.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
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
    select_unused_images,
    sha256,
    write_csv,
)
from research.protocol import PAIR_FIELDS, generate_pairs, validate_pairs  # noqa: E402


OUT = ROOT / "research/outputs/qmagface_survface_comparison_v1"
MAGFACE_CHECKPOINT = ROOT / "models/qmagface/magface_iresnet50_MS1MV2_ddp_fp32.pth"
QMAGFACE_ROOT = ROOT / "research/external/qmagface"
QMAGFACE_SCORER = QMAGFACE_ROOT / "similarity/qmagface.py"
MAGFACE_NETWORK = QMAGFACE_ROOT / "preprocessing/magface/network_inf.py"
MAGFACE_IRESNET = QMAGFACE_ROOT / "preprocessing/magface/iresnet.py"
PROPOSED_MODEL = ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1/symmetric_gap_adapter_model.json"
PAIR_MEAN_MODEL = ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2/symmetric_adapter_model.json"
BUFFALO_MODEL = ROOT / "models/buffalo_l/w600k_r50.onnx"

IDENTITY_SEED = 20261031
PAIR_SEED = 20261101
BOOTSTRAP_SEED = 20261102
N_IDENTITIES = 600
N_EXACTLY_TWO = 179
MAX_IMAGES_PER_IDENTITY = 4
TARGETS = [0.01, 0.005]
N_BOOTSTRAPS = 5000

QMAGFACE_ALPHA = 0.065984
QMAGFACE_BETA = 0.103799


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_identity_values(path: Path) -> set[str]:
    """Read identity columns only from identity/image/pair-list CSVs."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or [])
            wanted = [key for key in ("identity", "reference_identity", "probe_identity")
                      if key in fields]
            if not wanted:
                return set()
            return {str(row[key]) for row in reader for key in wanted if row.get(key)}
    except (OSError, UnicodeError, csv.Error):
        return set()


def identity_sources() -> tuple[set[str], list[dict[str, Any]]]:
    """Union prior identity manifests and pair lists without reading score CSVs."""
    candidates: set[Path] = set()
    for path in (ROOT / "research/outputs").rglob("*.csv"):
        lower = path.name.lower()
        if any(token in lower for token in ("identit", "images", "pairs")):
            candidates.add(path)
    excluded: set[str] = set()
    records: list[dict[str, Any]] = []
    for path in sorted(candidates):
        ids = csv_identity_values(path)
        if not ids:
            continue
        excluded.update(ids)
        records.append({
            "path": path.relative_to(ROOT).as_posix(),
            "identity_values": len(ids),
            "sha256": sha256(path),
        })
    return excluded, records


def repository_commit() -> str:
    result = subprocess.run(
        ["git", "-C", str(QMAGFACE_ROOT), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    )
    return result.stdout.strip()


def prepare() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty comparison directory: {OUT}")
    required = [
        ARCHIVE, MAGFACE_CHECKPOINT, QMAGFACE_SCORER, MAGFACE_NETWORK,
        MAGFACE_IRESNET, PROPOSED_MODEL, PAIR_MEAN_MODEL, BUFFALO_MODEL,
        CALIB_DIR / "dev_identities.csv", CALIB_DIR / "test_identities.csv",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen comparison inputs: " + ", ".join(missing))

    excluded, exclusion_records = identity_sources()
    fit_ids = {row["identity"] for row in read_csv(CALIB_DIR / "dev_identities.csv")}
    calibration_ids = {row["identity"] for row in read_csv(CALIB_DIR / "test_identities.csv")}
    source_training_ids: set[str] = set()
    with zipfile.ZipFile(ARCHIVE) as archive:
        for member in archive.namelist():
            parts = member.split("/")
            if len(parts) >= 4 and parts[0] == "QMUL-SurvFace" and parts[1] == "training_set":
                if parts[2].isdigit() and Path(parts[-1]).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    source_training_ids.add(parts[2])
        unused_ids = source_training_ids - excluded
        images, selection = select_unused_images(archive, excluded, IDENTITY_SEED)

    selected_ids = set(selection["picked_identity_ids"])
    if len(selected_ids) != N_IDENTITIES:
        raise RuntimeError(f"Selected {len(selected_ids)} identities; expected {N_IDENTITIES}")
    overlap = {
        "fit": len(selected_ids & fit_ids),
        "threshold_calibration": len(selected_ids & calibration_ids),
        "all_previous_identity_manifests_and_pair_lists": len(selected_ids & excluded),
    }
    if any(overlap.values()):
        raise RuntimeError(f"New comparison cohort is not identity-disjoint: {overlap}")

    pairs = generate_pairs(
        images, "test", n_genuine=N_GENUINE, n_impostor=N_IMPOSTOR,
        seed=PAIR_SEED,
        max_genuine_per_identity=MAX_GENUINE_PER_IDENTITY,
        max_impostor_per_identity_pair=MAX_IMPOSTOR_PER_IDENTITY_PAIR,
    )
    pair_report = validate_pairs(pairs, selected_ids, "test")
    if pair_report.get("validated") is not True:
        raise RuntimeError(f"Pair validation failed: {pair_report}")

    qmagface_commit = repository_commit()
    locked_sources = [
        Path(__file__), ARCHIVE,
        CALIB_DIR / "dev_identities.csv", CALIB_DIR / "test_identities.csv",
        PROPOSED_MODEL, PAIR_MEAN_MODEL, BUFFALO_MODEL, MAGFACE_CHECKPOINT,
        QMAGFACE_SCORER, MAGFACE_NETWORK, MAGFACE_IRESNET,
        ROOT / "research/prepare_survface_identity_validation.py",
        ROOT / "research/protocol.py",
    ]

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(
        OUT / "test_identities.csv",
        ["identity", "image_count", "band", "genuine_capacity", "images_digest"],
        selection["identity_records"],
    )
    write_csv(OUT / "test_images.csv", ["identity", "path", "sha256"], selection["image_rows"])
    write_csv(OUT / "test_pairs.csv", PAIR_FIELDS, [asdict(pair) for pair in pairs])

    lock = {
        "experiment_id": "qmagface_survface_comparison_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "identity-disjoint cohort and analysis plan locked before any QMagFace or proposed-method score was generated on this cohort",
        "research_scope": "1:1 face verification; existing QMUL-SurvFace source; no change to primary method or title",
        "selection_history": "The quality-gap candidate was selected after earlier exploratory analyses. This new cohort is identity-disjoint and score-blind, making the head-to-head evaluation post-selection validation rather than a study-wide preregistered test.",
        "data_source": "QMUL-SurvFace training_set identities not present in any existing identity/image/pair manifests under research/outputs",
        "archive_sha256": sha256(ARCHIVE),
        "identity_selection": {
            "seed": IDENTITY_SEED,
            "count": len(selected_ids),
            "rule": "sample 179 identities with exactly two source images and 421 with at least three; cap at four images per identity; select using only identity and image-count metadata",
            "remaining_unused_identity_count_before_selection": len(unused_ids),
            "eligible_unused_identity_count": selection["eligible_unused_identity_count"],
            "eligible_exactly_two_images": selection["eligible_unused_b2_count"],
            "eligible_at_least_three_images": selection["eligible_unused_b3plus_count"],
            "selected_identity_sha256": hashlib.sha256("\0".join(sorted(selected_ids)).encode()).hexdigest(),
            "overlap_counts": overlap,
            "exclusion_sources": exclusion_records,
        },
        "pair_protocol": {
            "seed": PAIR_SEED,
            "genuine_pairs": N_GENUINE,
            "impostor_pairs": N_IMPOSTOR,
            "max_genuine_pairs_per_identity": MAX_GENUINE_PER_IDENTITY,
            "max_impostor_pairs_per_identity_pair": MAX_IMPOSTOR_PER_IDENTITY_PAIR,
            "report": pair_report,
            "pair_file_sha256": "recorded after file creation below",
        },
        "preprocessing": {
            "source": "provided low-resolution face crops; no face detector or landmark alignment",
            "spatial_resize": "112x112, OpenCV INTER_LINEAR, applied to identical source crops for both systems",
            "buffalo_l_tensor": "BGR float32, x/127.5-1.0, NCHW, as used by the current frozen-backbone pipeline",
            "magface_tensor": "BGR float32 in [0,1], NCHW via the QMagFace/MagFace ToTensor convention",
            "interpretation": "same source images and spatial resize; model-specific channel scaling retained as required by each released model",
        },
        "systems": {
            "buffalo_l_global_cosine": {
                "checkpoint": "InsightFace buffalo_l w600k_r50.onnx",
                "sha256": sha256(BUFFALO_MODEL),
                "score": "cosine similarity of L2-normalized embeddings",
            },
            "buffalo_l_pair_mean_adapter": {
                "model_path": PAIR_MEAN_MODEL.relative_to(ROOT).as_posix(),
                "model_sha256": sha256(PAIR_MEAN_MODEL),
                "score": "frozen logistic pair-mean adapter probability",
            },
            "buffalo_l_quality_gap_adapter": {
                "model_path": PROPOSED_MODEL.relative_to(ROOT).as_posix(),
                "model_sha256": sha256(PROPOSED_MODEL),
                "score": "frozen 15-feature symmetric adapter probability, including absolute blur, brightness, and contrast gaps",
            },
            "magface50_cosine": {
                "checkpoint_source": "official MagFace model zoo, iResNet-50 trained on MS1MV2",
                "checkpoint_path": MAGFACE_CHECKPOINT.relative_to(ROOT).as_posix(),
                "checkpoint_sha256": sha256(MAGFACE_CHECKPOINT),
                "score": "cosine similarity of L2-normalized MagFace embeddings",
            },
            "qmagface50": {
                "reference_paper": "Terhorst et al., QMagFace, WACV 2023",
                "official_code": "https://github.com/pterhoer/QMagFace",
                "official_code_commit": qmagface_commit,
                "score_formula": "s + min(0, beta*s - alpha) * min(norm(f1), norm(f2)); s is cosine similarity after L2 normalization",
                "alpha": QMAGFACE_ALPHA,
                "beta": QMAGFACE_BETA,
                "parameter_source": "published QMagFace-iResNet50 parameters; fixed as reported, trained by the authors using Adience; not fitted on SurvFace",
                "license_note": "QMagFace repository declares CC BY-NC 4.0; MagFace model repository declares Apache-2.0. Use is limited here to the academic research comparison described in those terms.",
            },
            "comparison_scope": "QMagFace uses a different recognition model and training data from buffalo_l; QMagFace-versus-adapter is a system-level comparison. The MagFace-cosine versus QMagFace contrast isolates the published score transform within the MagFace encoder. The pair-mean versus gap-adapter contrast isolates the proposed feature extension within buffalo_l.",
        },
        "threshold_protocol": {
            "targets": TARGETS,
            "rule": "select one scalar threshold per system and target on the existing 600-identity SurvFace threshold-calibration partition; maximize development TAR subject to empirical development FMR <= target; freeze thresholds before reading new-cohort scores",
            "calibration_pairs": (CALIB_DIR / "test_pairs.csv").relative_to(ROOT).as_posix(),
            "calibration_identity_sha256": hashlib.sha256("\0".join(sorted(calibration_ids)).encode()).hexdigest(),
            "new_cohort_test_labels_used_for_threshold_selection": False,
            "threshold_file_sha256": "to be set by the separate calibration lock before evaluation",
        },
        "primary_outcome": "paired TAR difference: buffalo_l_quality_gap_adapter minus qmagface50 at the 1.00% development-FMR target on the new cohort",
        "secondary_outcomes": [
            "same primary contrast at the 0.50% development-FMR candidate",
            "qmagface50 minus magface50_cosine at each target",
            "buffalo_l_quality_gap_adapter minus buffalo_l_pair_mean_adapter at each target",
            "FMR, one-sided 95% identity-cluster upper bound, and AUC for each system",
        ],
        "uncertainty": {
            "method": "paired identity-cluster bootstrap; genuine pair weight is endpoint identity multiplicity; impostor pair weight is product of endpoint multiplicities",
            "replicates": N_BOOTSTRAPS,
            "seed": BOOTSTRAP_SEED,
            "delta_tar_interval": "two-sided 95% percentile CI",
            "fmr_upper_bound": "one-sided 95th percentile",
            "multiple_comparisons": "primary comparison predeclared; other contrasts reported as secondary descriptive estimates",
        },
        "processing_failure_policy": "failed genuine attempts count as non-accepts; failed impostor attempts are excluded from FMR denominator and reported; stop if any pair fails until both systems use the same documented policy",
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in locked_sources},
        "outputs_written_before_model_scoring": [
            "test_identities.csv", "test_images.csv", "test_pairs.csv", "protocol_lock.json",
        ],
    }
    lock_path = OUT / "protocol_lock.json"
    lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lock["pair_protocol"]["pair_file_sha256"] = sha256(OUT / "test_pairs.csv")
    lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    (OUT / "README.md").write_text(
        "# Score-blind QMagFace comparison on a new SurvFace cohort\n\n"
        "The protocol lock and pair list were created before generating any QMagFace or proposed-method scores on this cohort. The cohort is selected from identities absent from the existing identity, image, and pair manifests. The adapter family was selected after earlier exploratory results, so this remains a post-selection validation.\n\n"
        "Primary comparison: frozen 15-feature buffalo_l quality-gap adapter versus QMagFace-iResNet50 at the 1.00% development-FMR target. The 0.50% operating point is secondary. Every system gets its own threshold from the same existing identity-disjoint calibration set.\n\n"
        "QMagFace and the buffalo_l adapter use different recognition checkpoints; that contrast is system-level. MagFace-cosine versus QMagFace isolates the QMagFace score transform within MagFace. No old model, result table, or paper draft is overwritten.\n",
        encoding="utf-8",
    )
    return lock


if __name__ == "__main__":
    print(json.dumps(prepare(), ensure_ascii=False, indent=2))
