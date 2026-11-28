"""Lock a fresh SurvFace identity cohort for a prospective adapter ablation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import adapter_feature_ablation_exploratory as ablation
from research.prepare_survface_identity_validation import (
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
    write_csv,
)
from research.protocol import PAIR_FIELDS, generate_pairs, validate_pairs

PRIOR_VALIDATION = ROOT / "research/outputs/survface_identity_validation_v1"
SENSITIVITY_DIR = ROOT / "research/outputs/adapter_operating_point_sensitivity_exploratory_v1"
SENSITIVITY_TABLE = SENSITIVITY_DIR / "operating_point_metrics.csv"
SENSITIVITY_LOCK = SENSITIVITY_DIR / "protocol_lock.json"
DEFAULT_OUT = ROOT / "research/outputs/survface_ablation_validation_v1"

SELECTION_SEED = 20261031
PAIR_SEED = 20261101
N_IDENTITIES = 600
ALPHAS = (0.001, 0.005, 0.01, 0.02)
PRIMARY_ALPHA = 0.01
PRIMARY_CONTRAST = ("full_12", "cosine_plus_pair_statistics")
ALPHA_FMR_LIMIT = 0.01


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_frozen_thresholds(path: Path) -> dict[str, dict[float, dict[str, float]]]:
    output: dict[str, dict[float, dict[str, float]]] = {}
    for row in read_csv(path):
        variant = row["variant"]
        alpha = float(row["alpha_target"])
        output.setdefault(variant, {})[alpha] = {
            "threshold": float(row["frozen_threshold"]),
            "calibration_FMR": float(row["calibration_FMR"]),
            "calibration_TAR": float(row["calibration_TAR"]),
        }
    expected_variants = {"global_cosine", *ablation.VARIANTS.keys()}
    if set(output) != expected_variants:
        raise RuntimeError(f"Frozen table has unexpected variants: {sorted(output)}")
    for variant, points in output.items():
        if set(points) != set(ALPHAS):
            raise RuntimeError(f"Frozen table is incomplete for {variant}")
    return output


def prepare(out_dir: Path = DEFAULT_OUT) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")

    required = [
        ARCHIVE,
        CALIB_DIR / "dev_identities.csv",
        CALIB_DIR / "test_identities.csv",
        SURVFACE_TEST_PAIRS,
        PRIOR_VALIDATION / "test_identities.csv",
        SENSITIVITY_TABLE,
        SENSITIVITY_LOCK,
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing locked ablation-validation inputs: " + ", ".join(map(str, missing)))

    fit_ids = read_ids(CALIB_DIR / "dev_identities.csv")
    calibration_ids = read_ids(CALIB_DIR / "test_identities.csv")
    previous_validation_ids = read_ids(PRIOR_VALIDATION / "test_identities.csv")
    official_ids = {
        identity
        for row in read_csv(SURVFACE_TEST_PAIRS)
        for identity in (row["reference_identity"], row["probe_identity"])
    }
    if fit_ids & calibration_ids:
        raise RuntimeError("Fit and threshold-calibration identities overlap")
    excluded = fit_ids | calibration_ids | previous_validation_ids | official_ids

    sensitivity_lock = json.loads(SENSITIVITY_LOCK.read_text(encoding="utf-8"))
    if sensitivity_lock.get("external_dataset_added") is True:
        raise RuntimeError("Sensitivity source unexpectedly includes an external dataset")
    thresholds = read_frozen_thresholds(SENSITIVITY_TABLE)

    with zipfile.ZipFile(ARCHIVE) as archive:
        images, selected = select_unused_images(archive, excluded, SELECTION_SEED)
    validation_ids = set(selected["picked_identity_ids"])
    if len(validation_ids) != N_IDENTITIES or validation_ids & excluded:
        raise RuntimeError("Fresh cohort size or identity-disjointness check failed")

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
        raise RuntimeError("Generated pair list failed protocol validation")

    source_paths = [
        ARCHIVE,
        CALIB_DIR / "dev_identities.csv",
        CALIB_DIR / "test_identities.csv",
        SURVFACE_TEST_PAIRS,
        PRIOR_VALIDATION / "test_identities.csv",
        SENSITIVITY_TABLE,
        SENSITIVITY_LOCK,
        Path(__file__).resolve(),
    ]
    manifest = {
        "experiment_id": "survface_ablation_validation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "cohort and analysis locked before feature extraction and scoring",
        "research_scope": "1:1 face verification; existing QMUL-SurvFace benchmark source; frozen backbone and adapter feature variants",
        "validation_role": "new identity-disjoint internal replication cohort from SurvFace training_set",
        "selection_caveat": "The primary ablation contrast was chosen after exploratory results on earlier SurvFace cohorts; this new cohort is reserved for a prospective replication, not a study-wide preregistration.",
        "source_archive_sha256": sha256(ARCHIVE),
        "excluded_partitions": {
            "fit_identity_count": len(fit_ids),
            "threshold_calibration_identity_count": len(calibration_ids),
            "previous_internal_validation_identity_count": len(previous_validation_ids),
            "official_test_identity_count": len(official_ids),
            "unique_excluded_identity_count": len(excluded),
        },
        "remaining_eligible_identity_counts_before_selection": {
            "total": selected["eligible_unused_identity_count"],
            "exactly_2_images": selected["eligible_unused_b2_count"],
            "at_least_3_images": selected["eligible_unused_b3plus_count"],
        },
        "selection": {
            "seed": SELECTION_SEED,
            "selected_identity_count": len(validation_ids),
            "rule": "sample 179 identities with exactly two images and 421 with at least three; cap each identity at four images; select using IDs and image counts only",
            "image_count_distribution": selected["picked_band_counts"],
            "identity_hash": digest_strings(validation_ids),
            "overlap_counts": {
                "fit": len(validation_ids & fit_ids),
                "threshold_calibration": len(validation_ids & calibration_ids),
                "previous_internal_validation": len(validation_ids & previous_validation_ids),
                "official_test": len(validation_ids & official_ids),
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
            "condition": "clean native SurvFace images",
            "detection_alignment": "none; resize full pre-cropped face to 112x112",
            "backbone": "buffalo_l/w600k_r50.onnx; frozen",
        },
        "frozen_variants": {
            name: list(names) for name, names in ablation.VARIANTS.items()
        } | {"global_cosine": ["similarity_score"]},
        "thresholds": {
            variant: {
                f"{alpha:.3%}": values[alpha] for alpha in ALPHAS
            }
            for variant, values in thresholds.items()
        },
        "threshold_source": {
            "partition": "existing 600-identity SurvFace threshold-calibration partition",
            "selection_rule": "maximize calibration TAR subject to empirical calibration FMR <= alpha, with the conservative highest-threshold tie rule",
            "operating_points": [f"{alpha:.3%}" for alpha in ALPHAS],
            "selection_or_tuning_on_new_cohort": False,
        },
        "analysis_plan": {
            "primary_alpha": PRIMARY_ALPHA,
            "primary_contrast": f"{PRIMARY_CONTRAST[0]} minus {PRIMARY_CONTRAST[1]} in TAR",
            "primary_fmr_limit": ALPHA_FMR_LIMIT,
            "candidate_alpha": 0.005,
            "secondary_contrasts": [
                "full_12 minus global_cosine",
                "cosine_plus_quality minus cosine_only",
            ],
            "sensitivity_alphas": [0.001, 0.02],
            "metrics": ["TAR", "FMR", "one-sided 95% FMR upper bound", "AUC", "processing failures"],
            "uncertainty": {
                "method": "paired identity-cluster bootstrap; genuine weight m_i and impostor weight m_i*m_j",
                "replicates": 5000,
                "seed": 20261102,
                "intervals": "two-sided percentile 95% for TAR/FMR and paired TAR difference; one-sided percentile 95% upper bound for FMR",
                "multiplicity_adjustment": "none; non-primary contrasts remain exploratory",
            },
            "processing_failure_policy": "failed genuine attempts remain in the TAR denominator as non-accepts; failed impostor attempts are excluded from FMR denominator and reported",
        },
        "inputs_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        "outputs_before_scoring": [
            "test_identities.csv", "test_images.csv", "test_pairs.csv", "protocol_lock.json", "README.md"
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        out_dir / "test_identities.csv",
        ["identity", "image_count", "band", "genuine_capacity", "images_digest"],
        selected["identity_records"],
    )
    write_csv(out_dir / "test_images.csv", ["identity", "path", "sha256"], selected["image_rows"])
    write_csv(out_dir / "test_pairs.csv", PAIR_FIELDS, [asdict(pair) for pair in pairs])
    (out_dir / "protocol_lock.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    readme = [
        "# SurvFace internal replication cohort for adapter ablation",
        "",
        "This folder locks a new identity-disjoint cohort from the existing SurvFace training set. It adds no benchmark and keeps the study within 1:1 face verification.",
        "",
        "The selected identities are disjoint from model fitting, threshold calibration, the official SurvFace test set, and the earlier internal validation cohort. Selection used identity IDs and image counts only. No new cohort scores were read when this protocol was created.",
        "",
        "Primary analysis: compare full_12 with cosine_plus_pair_statistics at the frozen 1.0% source-calibration operating point. The 0.5% candidate and the other variants/operating points are reported as secondary or sensitivity analyses. The contrast was chosen after earlier exploratory results; that selection history is disclosed in the lock.",
        "",
        "Thresholds come from the existing disjoint SurvFace calibration identities and are frozen here before feature extraction. Do not refit a model or threshold on this cohort.",
        "",
        "Next execution steps: run `research.features features --split test --out-dir research/outputs/survface_ablation_validation_v1 --clean-only --no-detect`, then run the same command with stage `scores`, then evaluate using the frozen analysis plan in `protocol_lock.json`.",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(readme), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = prepare(args.out_dir)
    print(json.dumps({
        "experiment_id": result["experiment_id"],
        "status": result["status"],
        "selected_identity_count": result["selection"]["selected_identity_count"],
        "eligible_remaining": result["remaining_eligible_identity_counts_before_selection"],
        "pair_report": result["pair_protocol"]["report"],
        "primary_contrast": result["analysis_plan"]["primary_contrast"],
        "out_dir": str(args.out_dir.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
