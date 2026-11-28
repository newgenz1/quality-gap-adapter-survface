"""Create a frozen, identity-disjoint SurvFace training-set validation cohort.

Selection uses only identity IDs and image counts. It does not read recognition
scores, fit the adapter, or inspect the official SurvFace verification labels.
The output is additive and refuses to overwrite an existing cohort.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import zipfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research.protocol import PAIR_FIELDS, generate_pairs, validate_pairs
from research.split import ImageRef, band_of

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "research/raw/survface/QMUL-SurvFace-v1.zip"
CALIB_DIR = ROOT / "research/outputs/survface_calib"
SURVFACE_TEST_PAIRS = ROOT / "research/outputs/survface_experiment/test_pairs.csv"
SWEEP = ROOT / "research/outputs/survface_conservative_threshold_dev_v1/development_threshold_sweep.csv"
MODEL = ROOT / "research/outputs/survface_holdout_adapter_split_v1/adapter/metric_adapter_model.json"
DEFAULT_OUT = ROOT / "research/outputs/survface_identity_validation_v1"

SELECTION_SEED = 20261026
PAIR_SEED = 20261027
VALIDATION_IDENTITIES = 600
N_GENUINE = 1500
N_IMPOSTOR = 5000
MAX_IMAGES_PER_IDENTITY = 4
MAX_GENUINE_PER_IDENTITY = 4
MAX_IMPOSTOR_PER_IDENTITY_PAIR = 1
ALPHA_CANDIDATE = 0.005
FMR_LIMIT = 0.01
ADAPTER_METHOD = "quality_aware_metric_adapter"
GLOBAL_METHOD = "global_cosine"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest_strings(values: list[str] | set[str]) -> str:
    h = hashlib.sha256()
    for value in sorted(values):
        h.update(value.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def read_ids(path: Path) -> set[str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["identity"] for row in csv.DictReader(stream)}


def read_thresholds(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    found = {
        row["method"]: float(row["selected_threshold"])
        for row in rows if float(row["alpha_target"]) == ALPHA_CANDIDATE
    }
    required = {GLOBAL_METHOD, ADAPTER_METHOD}
    if set(found) != required:
        raise ValueError(f"Expected development thresholds for {required}; got {found}")
    return found


def select_unused_images(zf: zipfile.ZipFile, excluded: set[str], seed: int
                         ) -> tuple[dict[str, list[ImageRef]], dict[str, Any]]:
    pattern = re.compile(r"^(?P<identity>\d+)")
    by_id: dict[str, list[str]] = {}
    for member in zf.namelist():
        if not member.startswith("QMUL-SurvFace/training_set/"):
            continue
        if Path(member).suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        match = pattern.match(Path(member).name)
        if match:
            by_id.setdefault(match.group("identity"), []).append(member)

    eligible = {
        identity: sorted(members)
        for identity, members in by_id.items()
        if len(members) >= 2 and identity not in excluded
    }
    b2 = sorted(identity for identity, members in eligible.items() if len(members) == 2)
    b3plus = sorted(identity for identity, members in eligible.items() if len(members) >= 3)
    rng = random.Random(seed)

    # Match the original 600-identity calibration cohort's 179/421 image-count
    # composition so the new validation set has comparable image capacity.
    n_b2 = 179
    n_b3plus = VALIDATION_IDENTITIES - n_b2
    if len(b2) < n_b2 or len(b3plus) < n_b3plus:
        raise RuntimeError(
            f"Not enough unused identities by image-count band: "
            f"b2={len(b2)} (need {n_b2}), b3plus={len(b3plus)} (need {n_b3plus})"
        )
    picked_ids = sorted(rng.sample(b2, n_b2) + rng.sample(b3plus, n_b3plus))

    relative_archive = ARCHIVE.resolve().relative_to(ROOT.resolve()).as_posix()
    images: dict[str, list[ImageRef]] = {}
    records: list[dict[str, Any]] = []
    image_rows: list[dict[str, str]] = []
    for identity in picked_ids:
        members = eligible[identity]
        picked_members = members if len(members) <= MAX_IMAGES_PER_IDENTITY else sorted(
            rng.sample(members, MAX_IMAGES_PER_IDENTITY)
        )
        refs: list[ImageRef] = []
        hashes: list[str] = []
        for member in picked_members:
            image_hash = hashlib.sha256(zf.read(member)).hexdigest()
            path = f"{relative_archive}::{member}"
            refs.append(ImageRef(identity, path, image_hash))
            hashes.append(image_hash)
            image_rows.append({"identity": identity, "path": path, "sha256": image_hash})
        images[identity] = refs
        n = len(refs)
        h = hashlib.sha256()
        for image_hash in hashes:
            h.update(image_hash.encode("utf-8"))
            h.update(b"\0")
        records.append({
            "identity": identity,
            "image_count": n,
            "band": band_of(n),
            "genuine_capacity": n * (n - 1) // 2,
            "images_digest": h.hexdigest(),
        })
    return images, {
        "picked_identity_ids": picked_ids,
        "identity_records": records,
        "image_rows": image_rows,
        "eligible_unused_identity_count": len(eligible),
        "eligible_unused_b2_count": len(b2),
        "eligible_unused_b3plus_count": len(b3plus),
        "picked_band_counts": {
            band: sum(row["band"] == band for row in records)
            for band in sorted({row["band"] for row in records})
        },
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prepare(out_dir: Path = DEFAULT_OUT) -> dict[str, Any]:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")
    required = [ARCHIVE, CALIB_DIR / "dev_identities.csv",
                CALIB_DIR / "test_identities.csv", SURVFACE_TEST_PAIRS,
                SWEEP, MODEL]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing locked validation inputs: " + ", ".join(missing))

    fit_ids = read_ids(CALIB_DIR / "dev_identities.csv")
    threshold_calibration_ids = read_ids(CALIB_DIR / "test_identities.csv")
    official_test_ids: set[str] = set()
    with SURVFACE_TEST_PAIRS.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            official_test_ids.update((row["reference_identity"], row["probe_identity"]))
    excluded = fit_ids | threshold_calibration_ids | official_test_ids
    if fit_ids & threshold_calibration_ids:
        raise RuntimeError("Existing fit and threshold-calibration identities overlap")

    with zipfile.ZipFile(ARCHIVE) as zf:
        images, selected = select_unused_images(zf, excluded, SELECTION_SEED)
    validation_ids = set(selected["picked_identity_ids"])
    if validation_ids & excluded:
        raise RuntimeError("New validation identities overlap a previously used partition")

    thresholds = read_thresholds(SWEEP)
    pairs = generate_pairs(
        images, "test", n_genuine=N_GENUINE, n_impostor=N_IMPOSTOR,
        seed=PAIR_SEED,
        max_genuine_per_identity=MAX_GENUINE_PER_IDENTITY,
        max_impostor_per_identity_pair=MAX_IMPOSTOR_PER_IDENTITY_PAIR,
    )
    pair_report = validate_pairs(pairs, validation_ids, "test")

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "test_identities.csv",
              ["identity", "image_count", "band", "genuine_capacity", "images_digest"],
              selected["identity_records"])
    write_csv(out_dir / "test_images.csv", ["identity", "path", "sha256"],
              selected["image_rows"])
    write_csv(out_dir / "test_pairs.csv", PAIR_FIELDS,
              [asdict(pair) for pair in pairs])

    manifest = {
        "experiment_id": "survface_identity_validation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "protocol locked before image feature extraction and validation scoring",
        "purpose": "identity-disjoint validation of the frozen 0.5% development-FMR operating point",
        "research_scope": "1:1 face verification; frozen backbone; frozen fitted adapter",
        "source": "unused identities from QMUL-SurvFace training_set",
        "archive_sha256": sha256(ARCHIVE),
        "seed": {"identity_selection": SELECTION_SEED, "pair_generation": PAIR_SEED},
        "selection_rule": (
            "sample 179 identities with exactly 2 source images and 421 identities "
            "with at least 3 images; cap sampled images at 4 per identity; exclude "
            "all fit, threshold-calibration, and official verification-test identities; "
            "selection uses IDs/image counts only, not scores"
        ),
        "eligible_unused_identities": {
            "total": selected["eligible_unused_identity_count"],
            "exactly_2_images": selected["eligible_unused_b2_count"],
            "at_least_3_images": selected["eligible_unused_b3plus_count"],
        },
        "selected_validation_identities": VALIDATION_IDENTITIES,
        "selected_image_count_distribution": selected["picked_band_counts"],
        "overlap_counts": {
            "fit": len(validation_ids & fit_ids),
            "threshold_calibration": len(validation_ids & threshold_calibration_ids),
            "official_verification_test": len(validation_ids & official_test_ids),
        },
        "identity_hashes": {
            "fit": digest_strings(fit_ids),
            "threshold_calibration": digest_strings(threshold_calibration_ids),
            "official_verification_test": digest_strings(official_test_ids),
            "new_validation": digest_strings(validation_ids),
        },
        "pair_protocol": {
            "genuine": N_GENUINE,
            "impostor": N_IMPOSTOR,
            "max_genuine_pairs_per_identity": MAX_GENUINE_PER_IDENTITY,
            "max_impostor_pairs_per_identity_pair": MAX_IMPOSTOR_PER_IDENTITY_PAIR,
            "pair_report": pair_report,
        },
        "predeclared_thresholds": {
            "development_fmr_target": ALPHA_CANDIDATE,
            "global_cosine": thresholds[GLOBAL_METHOD],
            "quality_aware_metric_adapter": thresholds[ADAPTER_METHOD],
            "accept_rule": "score >= frozen threshold",
            "threshold_source_sha256": sha256(SWEEP),
            "adapter_model_sha256": sha256(MODEL),
        },
        "predeclared_primary_criterion": (
            "The frozen adapter operating point passes only if validation point FMR <= 1.00% "
            "and the one-sided 95% upper percentile bound from identity-cluster bootstrap "
        "is <= 1.00%. Report TAR and paired adapter-minus-global TAR interval at the same target."
        ),
        "predeclared_uncertainty_method": {
            "unit": "identity-cluster bootstrap",
            "replicates": 5000,
            "seed": 20261028,
            "FMR_bound": "one-sided 95th percentile upper bound",
            "TAR_and_paired_delta": "two-sided 95% percentile intervals",
        },
        "processing_failure_policy": (
            "all genuine attempts remain in the TAR denominator and failures count as non-accepts; "
            "impostor failures are excluded from the FMR denominator and reported"
        ),
        "feature_pipeline": {
            "condition": "native SurvFace low-resolution images; clean-only",
            "detection": "no-detect whole-crop resize to 112x112",
            "model": "models/buffalo_l/w600k_r50.onnx",
        },
        "threshold_selection_used_new_validation_scores": False,
        "outputs_before_inference": [
            "test_identities.csv", "test_images.csv", "test_pairs.csv", "protocol_lock.json"
        ],
    }
    (out_dir / "protocol_lock.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    print(json.dumps(prepare(args.out_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
