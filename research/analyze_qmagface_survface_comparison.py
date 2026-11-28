"""Freeze SurvFace operating thresholds, then evaluate a new 1:1 cohort.

The `freeze-thresholds` command reads only the existing calibration partition
and writes a frozen threshold table. The `evaluate` command refuses to run
until that table is locked, then reads the new comparison cohort scores.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import symmetric_quality_adapter_exploratory as mean_base  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap_base  # noqa: E402
from research.calibration import Trial, select_threshold  # noqa: E402


OUT = ROOT / "research/outputs/qmagface_survface_comparison_v1"
CALIB = ROOT / "research/outputs/survface_calib"
MEAN_MODEL = ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2/symmetric_adapter_model.json"
GAP_MODEL = ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1/symmetric_gap_adapter_model.json"
TARGETS = (0.01, 0.005)
METHODS = (
    "buffalo_l_global_cosine",
    "buffalo_l_pair_mean_adapter",
    "buffalo_l_quality_gap_adapter",
    "magface50_cosine",
    "qmagface50",
)
ALPHA = 0.065984
BETA = 0.103799
N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 20261102


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def magface_pair_scores(pairs_path: Path, image_features_path: Path,
                        embeddings_path: Path) -> tuple[list[dict[str, str]], np.ndarray, np.ndarray]:
    pairs = read_csv(pairs_path)
    image_rows = read_csv(image_features_path)
    embeddings = np.load(embeddings_path, allow_pickle=False).astype(np.float64, copy=False)
    if embeddings.ndim != 2 or embeddings.shape[1] != 512:
        raise ValueError(f"Expected a 512-D MagFace embedding matrix, got {embeddings.shape}")
    index = {row["path"]: int(row["embedding_index"]) for row in image_rows}
    if len(index) != len(image_rows):
        raise ValueError("MagFace feature manifest contains duplicate image paths")
    if any(not np.isfinite(embeddings[idx]).all() for idx in index.values()):
        raise ValueError("Non-finite MagFace embedding")

    reference = np.fromiter((index[row["reference_path"]] for row in pairs), dtype=np.int64)
    probe = np.fromiter((index[row["probe_path"]] for row in pairs), dtype=np.int64)
    if np.any(reference >= len(embeddings)) or np.any(probe >= len(embeddings)):
        raise ValueError("Pair manifest references an embedding outside the saved array")
    norms = np.linalg.norm(embeddings, axis=1)
    if np.any(norms <= 0):
        raise ValueError("MagFace embedding has zero norm")
    normalized = embeddings / norms[:, None]
    cosine = np.einsum("ij,ij->i", normalized[reference], normalized[probe])
    pair_quality = np.minimum(norms[reference], norms[probe])
    qmagface = cosine + np.minimum(0.0, BETA * cosine - ALPHA) * pair_quality
    if not np.isfinite(cosine).all() or not np.isfinite(qmagface).all():
        raise ValueError("Non-finite MagFace or QMagFace pair score")
    return pairs, cosine, qmagface


def calibration_scores() -> tuple[list[dict[str, str]], dict[str, np.ndarray], dict[str, Any]]:
    pairs_path = CALIB / "test_pairs.csv"
    score_path = CALIB / "test_scores.csv"
    features_path = CALIB / "test_image_features.csv"
    embeddings_path = CALIB / "test_embeddings.npy"
    mag_dir = OUT / "calibration"
    mag_features_path = mag_dir / "magface_image_features.csv"
    mag_embeddings_path = mag_dir / "magface_embeddings.npy"
    required = [pairs_path, score_path, features_path, embeddings_path,
                mag_features_path, mag_embeddings_path, mag_dir / "extract_manifest.json"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing calibration inputs: " + ", ".join(missing))

    extract_manifest = read_json(mag_dir / "extract_manifest.json")
    expected_images = CALIB / "test_images.csv"
    if extract_manifest["source_image_manifest_sha256"] != sha256(expected_images):
        raise RuntimeError("QMagFace calibration embeddings were extracted from a different image manifest")
    if extract_manifest["checkpoint_sha256"] != read_json(OUT / "protocol_lock.json")["systems"]["magface50_cosine"]["checkpoint_sha256"]:
        raise RuntimeError("QMagFace calibration checkpoint does not match protocol lock")

    original = mean_base.prepare_rows(CALIB, "test", mode="original", split_override="calibration")
    pair_mean = mean_base.prepare_rows(CALIB, "test", mode="pair_mean", split_override="calibration")
    gap = gap_base.prepare_gap_rows(CALIB, "test", split_override="calibration")
    pair_csv, mag_cosine, qmag = magface_pair_scores(
        pairs_path, mag_features_path, mag_embeddings_path
    )
    pair_ids = [row.pair_id for row in original]
    if pair_ids != [row.pair_id for row in pair_mean] or pair_ids != [row.pair_id for row in gap]:
        raise RuntimeError("Adapter calibration rows do not share the frozen pair order")
    if pair_ids != [row["pair_id"] for row in pair_csv]:
        raise RuntimeError("MagFace calibration scores do not share the frozen pair order")
    if len(pair_ids) != 6500 or sum(row.label == 1 for row in original) != 1500:
        raise RuntimeError("Unexpected frozen calibration pair counts")
    if not all(row.processed for row in original):
        raise RuntimeError("Calibration Buffalo-L features contain failures")

    mean_model = mean_base.load_adapter(MEAN_MODEL)
    gap_model = mean_base.load_adapter(GAP_MODEL)
    scores = {
        "buffalo_l_global_cosine": np.asarray([row.score for row in original], dtype=np.float64),
        "buffalo_l_pair_mean_adapter": mean_model.predict_proba(pair_mean),
        "buffalo_l_quality_gap_adapter": gap_model.predict_proba(gap),
        "magface50_cosine": mag_cosine,
        "qmagface50": qmag,
    }
    for method, values in scores.items():
        if len(values) != len(original) or not np.isfinite(values).all():
            raise RuntimeError(f"Invalid calibration score vector for {method}")
    calibration_inputs = {
        str(path.relative_to(ROOT)): sha256(path)
        for path in [*required, CALIB / "test_images.csv", MEAN_MODEL, GAP_MODEL,
                     ROOT / "research/metric_adapter.py",
                     ROOT / "research/symmetric_quality_adapter_exploratory.py",
                     ROOT / "research/symmetric_quality_gap_exploratory.py",
                     ROOT / "research/qmagface_extract_embeddings.py",
                     ROOT / "research/analyze_qmagface_survface_comparison.py"]
    }
    return pair_csv, scores, {
        "pairs": len(pair_csv),
        "genuine_pairs": sum(int(row["label"]) == 1 for row in pair_csv),
        "impostor_pairs": sum(int(row["label"]) == 0 for row in pair_csv),
        "identity_count": len({row["identity"] for row in read_csv(CALIB / "test_identities.csv")}),
        "inputs_sha256": calibration_inputs,
        "qmagface_extract_manifest_sha256": sha256(mag_dir / "extract_manifest.json"),
    }


def threshold_trials(pairs: list[dict[str, str]], scores: np.ndarray) -> list[Trial]:
    return [
        Trial(
            pair_id=row["pair_id"], label=int(row["label"]), score=float(score),
            condition="clean", quality=float("nan"),
            ref_identity=row["reference_identity"], probe_identity=row["probe_identity"],
            processed=True, split="calibration",
        )
        for row, score in zip(pairs, scores)
    ]


def freeze_thresholds() -> dict[str, Any]:
    protocol_path = OUT / "protocol_lock.json"
    lock = read_json(protocol_path)
    threshold_csv = OUT / "frozen_thresholds.csv"
    threshold_lock_path = OUT / "threshold_lock.json"
    if threshold_csv.exists() or threshold_lock_path.exists():
        raise FileExistsError("Threshold table already exists; refusing to replace a frozen operating point")
    if (OUT / "test_scores.csv").exists() or (OUT / "test_magface" / "magface_embeddings.npy").exists():
        raise RuntimeError("New-cohort scoring artifacts exist before threshold lock; stop and audit sequence")

    pairs, scores, calibration_meta = calibration_scores()
    table: list[dict[str, Any]] = []
    selected: dict[str, dict[str, float]] = {}
    for method in METHODS:
        selected[method] = {}
        for target in TARGETS:
            result = select_threshold(threshold_trials(pairs, scores[method]), target, end_to_end=True)
            selected[method][str(target)] = float(result["selected_threshold"])
            table.append({
                "method": method,
                "target_development_FMR": target,
                "score_threshold": result["selected_threshold"],
                "calibration_FMR": result["development_FMR"],
                "calibration_TAR": result["development_TAR"],
                "false_matches": result["false_matches"],
                "impostor_pairs": result["impostor_trials"],
                "false_non_matches": result["false_non_matches"],
                "genuine_pairs": result["genuine_trials"],
                "decision_rule": "accept same identity iff score >= score_threshold",
                "calibration_source": "survface_calib/test identity-held-out threshold calibration partition",
            })
    write_csv(threshold_csv, table)
    threshold_lock = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "all system-specific scalar thresholds frozen before scoring the new comparison cohort",
        "protocol_lock_sha256_before_threshold_update": sha256(protocol_path),
        "calibration": calibration_meta,
        "targets": list(TARGETS),
        "selected_thresholds": selected,
        "rule": "maximize calibration TAR subject to empirical calibration FMR <= target, with highest-threshold tie rule",
        "new_comparison_cohort_scores_used": False,
        "threshold_csv_sha256": sha256(threshold_csv),
    }
    write_json(threshold_lock_path, threshold_lock)
    lock["status"] = "new cohort and analysis plan locked; all method thresholds frozen on the existing identity-held-out calibration partition; new cohort remains unscored"
    lock["threshold_protocol"]["thresholds"] = selected
    lock["threshold_protocol"]["threshold_file"] = threshold_csv.relative_to(ROOT).as_posix()
    lock["threshold_protocol"]["threshold_file_sha256"] = sha256(threshold_csv)
    lock["threshold_protocol"]["threshold_lock_file"] = threshold_lock_path.relative_to(ROOT).as_posix()
    lock["threshold_protocol"]["threshold_lock_sha256"] = sha256(threshold_lock_path)
    lock["threshold_protocol"]["calibration_inputs_sha256"] = calibration_meta["inputs_sha256"]
    lock["threshold_protocol"]["new_cohort_scores_used_for_threshold_selection"] = False
    lock["execution_scripts_sha256"] = {
        "research/qmagface_extract_embeddings.py": sha256(ROOT / "research/qmagface_extract_embeddings.py"),
        "research/analyze_qmagface_survface_comparison.py": sha256(Path(__file__)),
    }
    write_json(protocol_path, lock)
    return threshold_lock


def auc_rank(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def point_metrics(labels: np.ndarray, scores: np.ndarray, accepted: np.ndarray) -> dict[str, Any]:
    genuine = labels == 1
    impostor = labels == 0
    return {
        "TAR": float(np.mean(accepted[genuine])),
        "FMR": float(np.mean(accepted[impostor])),
        "genuine_accepts": int(accepted[genuine].sum()),
        "genuine_pairs": int(genuine.sum()),
        "false_matches": int(accepted[impostor].sum()),
        "impostor_pairs": int(impostor.sum()),
        "AUC": auc_rank(labels, scores),
    }


def cluster_bootstrap(pairs: list[dict[str, str]],
                      accepted: dict[str, np.ndarray],
                      comparisons: list[tuple[str, str]],
                      n_bootstrap: int = N_BOOTSTRAP,
                      seed: int = BOOTSTRAP_SEED) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    identities = sorted({row["reference_identity"] for row in pairs}
                        | {row["probe_identity"] for row in pairs})
    identity_index = {identity: i for i, identity in enumerate(identities)}
    ref = np.fromiter((identity_index[row["reference_identity"]] for row in pairs), dtype=np.int32)
    probe = np.fromiter((identity_index[row["probe_identity"]] for row in pairs), dtype=np.int32)
    labels = np.fromiter((int(row["label"]) for row in pairs), dtype=np.int8)
    genuine = labels == 1
    impostor = labels == 0
    names = list(accepted)
    accept_matrix = np.column_stack([accepted[name] for name in names]).astype(np.float64)
    tar_samples = np.empty((n_bootstrap, len(names)), dtype=np.float64)
    fmr_samples = np.empty((n_bootstrap, len(names)), dtype=np.float64)
    delta_samples = {contrast: np.empty(n_bootstrap, dtype=np.float64) for contrast in comparisons}
    index_by_name = {name: i for i, name in enumerate(names)}
    rng = np.random.default_rng(seed)
    valid = 0
    for _ in range(n_bootstrap):
        draws = rng.integers(0, len(identities), size=len(identities))
        identity_weights = np.bincount(draws, minlength=len(identities)).astype(np.float64)
        g_weight = identity_weights[ref[genuine]]
        i_weight = identity_weights[ref[impostor]] * identity_weights[probe[impostor]]
        g_den, i_den = float(g_weight.sum()), float(i_weight.sum())
        if g_den <= 0 or i_den <= 0:
            continue
        tar_samples[valid] = (g_weight[:, None] * accept_matrix[genuine]).sum(axis=0) / g_den
        fmr_samples[valid] = (i_weight[:, None] * accept_matrix[impostor]).sum(axis=0) / i_den
        for left, right in comparisons:
            delta_samples[(left, right)][valid] = (
                tar_samples[valid, index_by_name[right]] - tar_samples[valid, index_by_name[left]]
            )
        valid += 1
    if valid < int(0.99 * n_bootstrap):
        raise RuntimeError(f"Only {valid}/{n_bootstrap} valid identity-cluster bootstrap replicates")

    intervals: dict[str, dict[str, Any]] = {}
    for name in names:
        j = index_by_name[name]
        intervals[name] = {
            "TAR_ci_low_95": float(np.quantile(tar_samples[:valid, j], 0.025)),
            "TAR_ci_high_95": float(np.quantile(tar_samples[:valid, j], 0.975)),
            "FMR_ci_low_95": float(np.quantile(fmr_samples[:valid, j], 0.025)),
            "FMR_ci_high_95": float(np.quantile(fmr_samples[:valid, j], 0.975)),
            "FMR_upper_95_one_sided": float(np.quantile(fmr_samples[:valid, j], 0.95)),
            "bootstrap_replicates": valid,
        }
    contrast_intervals: dict[tuple[str, str], dict[str, Any]] = {}
    for contrast, samples in delta_samples.items():
        contrast_intervals[contrast] = {
            "delta_TAR": float(np.mean(accepted[contrast[1]][genuine])
                                - np.mean(accepted[contrast[0]][genuine])),
            "delta_TAR_ci_low_95": float(np.quantile(samples[:valid], 0.025)),
            "delta_TAR_ci_high_95": float(np.quantile(samples[:valid], 0.975)),
            "bootstrap_replicates": valid,
        }
    return intervals, contrast_intervals


def evaluate() -> dict[str, Any]:
    protocol_path = OUT / "protocol_lock.json"
    protocol = read_json(protocol_path)
    threshold_csv = OUT / "frozen_thresholds.csv"
    threshold_lock_path = OUT / "threshold_lock.json"
    if not threshold_csv.is_file() or not threshold_lock_path.is_file():
        raise RuntimeError("Thresholds are not frozen yet; run freeze-thresholds first")
    threshold_lock = read_json(threshold_lock_path)
    if sha256(threshold_csv) != protocol["threshold_protocol"]["threshold_file_sha256"]:
        raise RuntimeError("Frozen threshold table does not match the protocol lock")
    if sha256(threshold_lock_path) != protocol["threshold_protocol"]["threshold_lock_sha256"]:
        raise RuntimeError("Threshold lock does not match the protocol lock")
    if sha256(OUT / "test_pairs.csv") != protocol["pair_protocol"]["pair_file_sha256"]:
        raise RuntimeError("New cohort pair list changed after protocol lock")

    required = [OUT / "test_scores.csv", OUT / "test_image_features.csv", OUT / "test_embeddings.npy",
                OUT / "test_scores_manifest.json", OUT / "test_magface" / "magface_image_features.csv",
                OUT / "test_magface" / "magface_embeddings.npy",
                OUT / "test_magface" / "extract_manifest.json"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing new-cohort score inputs: " + ", ".join(missing))

    original = mean_base.prepare_rows(OUT, "test", mode="original", split_override="test")
    pair_mean = mean_base.prepare_rows(OUT, "test", mode="pair_mean", split_override="test")
    gap = gap_base.prepare_gap_rows(OUT, "test", split_override="test")
    pairs, mag_cosine, qmag = magface_pair_scores(
        OUT / "test_pairs.csv",
        OUT / "test_magface" / "magface_image_features.csv",
        OUT / "test_magface" / "magface_embeddings.npy",
    )
    pair_ids = [row.pair_id for row in original]
    if pair_ids != [row.pair_id for row in pair_mean] or pair_ids != [row.pair_id for row in gap]:
        raise RuntimeError("New Buffalo-L method scores use different pair ordering")
    if pair_ids != [row["pair_id"] for row in pairs]:
        raise RuntimeError("MagFace scores use different pair ordering")
    if len(pairs) != 6500 or sum(int(row["label"]) == 1 for row in pairs) != 1500:
        raise RuntimeError("New cohort pair counts differ from the locked protocol")
    score_manifest = read_json(OUT / "test_scores_manifest.json")
    mag_manifest = read_json(OUT / "test_magface" / "extract_manifest.json")
    if score_manifest.get("processed") != len(pairs) or score_manifest.get("failed") != 0:
        raise RuntimeError("Buffalo-L new-cohort processing failures; no comparison table was generated")
    if mag_manifest.get("image_hashes_verified") is not True or mag_manifest.get("image_count") != len(read_csv(OUT / "test_images.csv")):
        raise RuntimeError("QMagFace image extraction manifest does not cover the locked new image list")
    if mag_manifest.get("source_image_manifest_sha256") != sha256(OUT / "test_images.csv"):
        raise RuntimeError("QMagFace evaluation embeddings were extracted from a different image manifest")
    if mag_manifest.get("checkpoint_sha256") != protocol["systems"]["magface50_cosine"]["checkpoint_sha256"]:
        raise RuntimeError("QMagFace evaluation checkpoint does not match protocol lock")
    if not all(row.processed for row in original):
        raise RuntimeError("New Buffalo-L metric rows contain processing failures")

    mean_model = mean_base.load_adapter(MEAN_MODEL)
    gap_model = mean_base.load_adapter(GAP_MODEL)
    scores = {
        "buffalo_l_global_cosine": np.asarray([row.score for row in original], dtype=np.float64),
        "buffalo_l_pair_mean_adapter": mean_model.predict_proba(pair_mean),
        "buffalo_l_quality_gap_adapter": gap_model.predict_proba(gap),
        "magface50_cosine": mag_cosine,
        "qmagface50": qmag,
    }
    labels = np.fromiter((int(row["label"]) for row in pairs), dtype=np.int8)
    threshold_rows = read_csv(threshold_csv)
    thresholds: dict[tuple[str, float], float] = {
        (row["method"], float(row["target_development_FMR"])): float(row["score_threshold"])
        for row in threshold_rows
    }
    if len(thresholds) != len(METHODS) * len(TARGETS):
        raise RuntimeError("Frozen threshold table is incomplete or has duplicate method-target rows")

    metrics: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    prediction_row: list[dict[str, Any]] = []
    for target in TARGETS:
        accepted = {method: scores[method] >= thresholds[(method, target)] for method in METHODS}
        comparison_pairs = [
            ("qmagface50", "buffalo_l_quality_gap_adapter"),
            ("magface50_cosine", "qmagface50"),
            ("buffalo_l_pair_mean_adapter", "buffalo_l_quality_gap_adapter"),
            ("buffalo_l_global_cosine", "buffalo_l_quality_gap_adapter"),
        ]
        intervals, deltas = cluster_bootstrap(pairs, accepted, comparison_pairs)
        for method in METHODS:
            point = point_metrics(labels, scores[method], accepted[method])
            metrics.append({
                "method": method,
                "development_FMR_target": target,
                "frozen_threshold": thresholds[(method, target)],
                **point,
                **intervals[method],
                "FMR_point_and_upper_bound_pass_target": bool(
                    point["FMR"] <= target and intervals[method]["FMR_upper_95_one_sided"] <= target
                ),
            })
        for left, right in comparison_pairs:
            comparisons.append({
                "target_development_FMR": target,
                "contrast": f"{right} minus {left}",
                "primary_comparison": bool(target == 0.01 and left == "qmagface50"),
                **deltas[(left, right)],
            })

    for index, row in enumerate(pairs):
        output_row: dict[str, Any] = {
            "pair_id": row["pair_id"],
            "reference_identity": row["reference_identity"],
            "probe_identity": row["probe_identity"],
            "label": row["label"],
        }
        for method in METHODS:
            output_row[f"{method}_score"] = float(scores[method][index])
            for target, suffix in ((0.01, "1pct"), (0.005, "0_5pct")):
                threshold = thresholds[(method, target)]
                output_row[f"{method}_threshold_{suffix}"] = threshold
                output_row[f"{method}_accept_{suffix}"] = int(scores[method][index] >= threshold)
        prediction_row.append(output_row)

    write_csv(OUT / "head_to_head_metrics.csv", metrics)
    write_csv(OUT / "paired_comparisons.csv", comparisons)
    write_csv(OUT / "pair_predictions.csv", prediction_row)
    report = [
        "# Frozen QMagFace comparison on a new SurvFace cohort",
        "",
        "This is a post-selection, identity-disjoint 1:1 validation within QMUL-SurvFace. Earlier exploratory results informed the quality-gap candidate, so this is not a study-wide preregistered confirmation. The original study title, primary method, and prior results remain unchanged.",
        "",
        "The primary contrast is the frozen buffalo_l quality-gap adapter minus QMagFace-iResNet50 at the 1.00% development-FMR target. The 0.50% operating point and other contrasts are secondary. Every scalar threshold was selected on the existing identity-held-out SurvFace calibration partition and frozen before any score from these 600 new identities was generated.",
        "",
        "QMagFace and buffalo_l use different recognition backbones and training data; their comparison is system-level. MagFace cosine versus QMagFace isolates the published QMagFace score transform on the MagFace encoder. Pair-mean versus quality-gap adapter isolates the added gap features while keeping buffalo_l fixed.",
        "",
        "See `head_to_head_metrics.csv` for TAR/FMR/AUC and cluster-bootstrap intervals, `paired_comparisons.csv` for paired TAR differences, `pair_predictions.csv` for per-pair scores and decisions, and `protocol_lock.json` / `threshold_lock.json` for frozen inputs and thresholds.",
        "",
        "A point FMR below the target does not by itself establish that the population FMR is below target; the one-sided 95% identity-cluster bootstrap upper bound is reported separately.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    inputs = [
        OUT / "protocol_lock.json", OUT / "frozen_thresholds.csv", OUT / "threshold_lock.json",
        OUT / "test_identities.csv", OUT / "test_images.csv", OUT / "test_pairs.csv",
        OUT / "test_scores.csv", OUT / "test_image_features.csv", OUT / "test_embeddings.npy",
        OUT / "test_scores_manifest.json", OUT / "test_magface" / "extract_manifest.json",
        OUT / "test_magface" / "magface_image_features.csv", OUT / "test_magface" / "magface_embeddings.npy",
        MEAN_MODEL, GAP_MODEL, ROOT / "research/qmagface_extract_embeddings.py",
        ROOT / "research/analyze_qmagface_survface_comparison.py",
    ]
    manifest = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_lock_sha256_at_evaluation": sha256(protocol_path),
        "threshold_lock_sha256": sha256(threshold_lock_path),
        "test_pair_count": len(pairs),
        "test_identity_count": len({row["identity"] for row in read_csv(OUT / "test_identities.csv")}),
        "method_order": list(METHODS),
        "targets": list(TARGETS),
        "primary_comparison": "buffalo_l_quality_gap_adapter minus qmagface50 at development-FMR target 0.01",
        "bootstrap": {"method": "identity-cluster resampling; genuine weight by identity multiplicity; impostor weight by endpoint multiplicity product", "replicates": N_BOOTSTRAP, "seed": BOOTSTRAP_SEED},
        "inputs_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in inputs},
        "outputs_sha256": {
            name: sha256(OUT / name)
            for name in ("head_to_head_metrics.csv", "paired_comparisons.csv", "pair_predictions.csv", "REPORT.md")
        },
    }
    write_json(OUT / "results_manifest.json", manifest)
    return {"metrics": metrics, "comparisons": comparisons, "manifest": manifest}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze-thresholds", "evaluate"))
    args = parser.parse_args()
    result = freeze_thresholds() if args.command == "freeze-thresholds" else evaluate()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
