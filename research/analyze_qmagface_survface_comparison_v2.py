"""Select conservative thresholds on the old calibration cohort and evaluate once.

The threshold-freezing command reads only the already-used calibration cohort.
The evaluation command refuses to run until thresholds and the analysis lock
have been written. No threshold is selected using v2 holdout scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import analyze_qmagface_survface_comparison as prior  # noqa: E402
from research import symmetric_quality_adapter_exploratory as mean_base  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap_base  # noqa: E402


OUT = ROOT / "research/outputs/qmagface_survface_comparison_v2"
CALIB = ROOT / "research/outputs/survface_calib"
MEAN_MODEL = ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2/symmetric_adapter_model.json"
GAP_MODEL = ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1/symmetric_gap_adapter_model.json"
METHODS = prior.METHODS
TARGETS = (0.01, 0.005)
N_BOOTSTRAP = 5000
THRESHOLD_BOOTSTRAP_SEED = 20261107
EVALUATION_BOOTSTRAP_SEED = 20261108


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    return prior.read_csv(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    prior.write_csv(path, rows)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def calibration_bootstrap_multiplicities(
    pairs: list[dict[str, str]], identities: list[str]
) -> tuple[np.ndarray, dict[str, Any]]:
    identity_index = {identity: index for index, identity in enumerate(identities)}
    pair_identities = {
        value
        for row in pairs
        for value in (row["reference_identity"], row["probe_identity"])
    }
    if not pair_identities.issubset(identity_index):
        raise RuntimeError("Calibration pair list references identities outside its locked identity list")

    rng = np.random.default_rng(THRESHOLD_BOOTSTRAP_SEED)
    draws = rng.integers(0, len(identities), size=(N_BOOTSTRAP, len(identities)), dtype=np.int32)
    counts = np.zeros((N_BOOTSTRAP, len(identities)), dtype=np.uint16)
    row_index = np.repeat(np.arange(N_BOOTSTRAP, dtype=np.int32), len(identities))
    np.add.at(counts, (row_index, draws.reshape(-1)), 1)
    metadata = {
        "replicates": N_BOOTSTRAP,
        "seed": THRESHOLD_BOOTSTRAP_SEED,
        "identity_order_sha256": hashlib.sha256("\0".join(identities).encode()).hexdigest(),
        "multiplicity_matrix_sha256": hashlib.sha256(counts.tobytes()).hexdigest(),
        "resampling": "draw 600 calibration identities with replacement; genuine pair weight is endpoint multiplicity; impostor pair weight is the endpoint multiplicity product",
    }
    return counts, metadata


def conservative_threshold(
    pairs: list[dict[str, str]],
    scores: np.ndarray,
    bootstrap_counts: np.ndarray,
    identities: list[str],
    target: float,
) -> dict[str, Any]:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.fromiter((int(row["label"]) for row in pairs), dtype=np.int8)
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise RuntimeError("Calibration scores are invalid or misaligned")
    genuine_scores = scores[labels == 1]
    impostor_scores = scores[labels == 0]
    if len(genuine_scores) == 0 or len(impostor_scores) == 0:
        raise RuntimeError("Calibration cohort must contain genuine and impostor pairs")

    # Every distinct score changes at least one decision; nextafter(max, +inf)
    # represents the reject-all operating point. Candidates are descending so
    # the first equal-TAR solution is the highest (most conservative) threshold.
    candidates = np.concatenate((
        np.asarray([np.nextafter(float(scores.max()), np.inf)]),
        np.unique(scores)[::-1],
    ))
    sorted_impostor = np.sort(impostor_scores)[::-1]
    accepted_impostor_counts = np.searchsorted(-sorted_impostor, -candidates, side="right")
    point_fmr = accepted_impostor_counts / len(impostor_scores)
    sorted_genuine = np.sort(genuine_scores)[::-1]
    accepted_genuine_counts = np.searchsorted(-sorted_genuine, -candidates, side="right")
    point_tar = accepted_genuine_counts / len(genuine_scores)

    identity_index = {identity: index for index, identity in enumerate(identities)}
    impostor_rows = [row for row in pairs if int(row["label"]) == 0]
    ref = np.fromiter((identity_index[row["reference_identity"]] for row in impostor_rows), dtype=np.int32)
    probe = np.fromiter((identity_index[row["probe_identity"]] for row in impostor_rows), dtype=np.int32)
    score_order = np.argsort(-impostor_scores, kind="mergesort")
    fmr_bootstrap = np.full((len(bootstrap_counts), len(candidates)), np.nan, dtype=np.float32)
    valid_replicates = 0
    batch_size = 100
    for start in range(0, len(bootstrap_counts), batch_size):
        stop = min(start + batch_size, len(bootstrap_counts))
        count_batch = bootstrap_counts[start:stop]
        ref_weight = count_batch[:, ref].astype(np.float64, copy=False)
        probe_weight = count_batch[:, probe].astype(np.float64, copy=False)
        pair_weight = ref_weight * probe_weight
        denominator = pair_weight.sum(axis=1)
        valid = denominator > 0
        if not valid.any():
            continue
        valid_replicates += int(valid.sum())
        cumulative = np.empty((int(valid.sum()), len(impostor_scores) + 1), dtype=np.float64)
        cumulative[:, 0] = 0.0
        np.cumsum(pair_weight[valid][:, score_order], axis=1, out=cumulative[:, 1:])
        numerator = cumulative[:, accepted_impostor_counts]
        fmr_bootstrap[start:stop][valid] = (numerator / denominator[valid, None]).astype(np.float32)
    if valid_replicates < int(0.99 * N_BOOTSTRAP):
        raise RuntimeError(
            f"Only {valid_replicates}/{N_BOOTSTRAP} valid calibration bootstrap replicates"
        )
    upper_fmr = np.nanquantile(fmr_bootstrap, 0.95, axis=0)

    feasible = (point_fmr <= target) & (upper_fmr <= target)
    if not feasible.any():
        raise RuntimeError(f"No threshold candidate satisfies both FMR constraints at {target:.3%}")
    feasible_indices = np.flatnonzero(feasible)
    best_tar = float(point_tar[feasible_indices].max())
    # Candidates are in descending threshold order; argmax returns the first tie.
    best_index = int(feasible_indices[np.argmax(point_tar[feasible_indices])])
    return {
        "score_threshold": float(candidates[best_index]),
        "calibration_FMR": float(point_fmr[best_index]),
        "calibration_TAR": best_tar,
        "calibration_FMR_upper_95_one_sided": float(upper_fmr[best_index]),
        "target": float(target),
        "feasible_threshold_count": int(feasible.sum()),
        "candidate_threshold_count": int(len(candidates)),
        "false_matches": int(accepted_impostor_counts[best_index]),
        "impostor_pairs": int(len(impostor_scores)),
        "genuine_accepts": int(accepted_genuine_counts[best_index]),
        "genuine_pairs": int(len(genuine_scores)),
        "bootstrap_valid_replicates": int(valid_replicates),
        "rule": "maximize calibration TAR subject to empirical FMR <= target and one-sided 95% identity-cluster bootstrap upper FMR <= target; highest threshold breaks ties",
    }


def freeze_thresholds() -> dict[str, Any]:
    protocol_path = OUT / "protocol_lock.json"
    threshold_csv = OUT / "frozen_thresholds.csv"
    threshold_lock_path = OUT / "threshold_robustness_lock.json"
    if threshold_csv.exists() or threshold_lock_path.exists():
        raise FileExistsError("Conservative threshold lock already exists; refusing to replace it")
    if (OUT / "test_scores.csv").exists() or (OUT / "test_magface" / "magface_embeddings.npy").exists():
        raise RuntimeError("New-cohort scoring artifacts exist before threshold lock; stop and audit the sequence")

    protocol = read_json(protocol_path)
    if sha256(OUT / "test_pairs.csv") != protocol["pair_protocol"]["pair_file_sha256"]:
        raise RuntimeError("New cohort pair list changed after its protocol lock")
    pairs, scores, calibration_meta = prior.calibration_scores()
    locked_calibration = protocol["input_sha256"]
    for relative, expected in locked_calibration.items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"A previously locked input changed before threshold selection: {relative}")
    identities = sorted(row["identity"] for row in read_csv(CALIB / "test_identities.csv"))
    bootstrap_counts, bootstrap_meta = calibration_bootstrap_multiplicities(pairs, identities)

    table: list[dict[str, Any]] = []
    selected: dict[str, dict[str, float]] = {}
    for method in METHODS:
        selected[method] = {}
        for target in TARGETS:
            result = conservative_threshold(pairs, scores[method], bootstrap_counts, identities, target)
            selected[method][str(target)] = result["score_threshold"]
            table.append({
                "method": method,
                "target_development_FMR": target,
                **result,
                "decision_rule": "accept same identity iff score >= score_threshold",
                "calibration_source": "existing 600-identity SurvFace threshold-calibration partition",
                "new_cohort_scores_used": False,
            })

    write_csv(threshold_csv, table)
    threshold_lock = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "system-specific thresholds frozen on the existing calibration identities before any v2 holdout score generation",
        "calibration": calibration_meta,
        "bootstrap": bootstrap_meta,
        "targets": list(TARGETS),
        "selected_thresholds": selected,
        "selection_rule": "maximize calibration TAR subject to both empirical FMR <= target and one-sided 95% identity-cluster bootstrap upper FMR <= target; highest-threshold tie rule",
        "threshold_csv_sha256": sha256(threshold_csv),
        "new_cohort_scores_used_for_selection": False,
    }
    write_json(threshold_lock_path, threshold_lock)

    protocol["status"] = "cohort, pair protocol, conservative operating points, and evaluation plan locked before v2 holdout scoring"
    protocol["threshold_protocol"]["thresholds"] = selected
    protocol["threshold_protocol"]["threshold_file"] = threshold_csv.relative_to(ROOT).as_posix()
    protocol["threshold_protocol"]["threshold_file_sha256"] = sha256(threshold_csv)
    protocol["threshold_protocol"]["threshold_lock_file"] = threshold_lock_path.relative_to(ROOT).as_posix()
    protocol["threshold_protocol"]["threshold_lock_sha256"] = sha256(threshold_lock_path)
    protocol["threshold_protocol"]["calibration_inputs_sha256"] = calibration_meta["inputs_sha256"]
    protocol["threshold_protocol"]["bootstrap"] = bootstrap_meta
    protocol["threshold_protocol"]["new_cohort_scores_used_for_threshold_selection"] = False
    protocol["evaluation_uncertainty"] = {
        "method": "identity-cluster bootstrap; genuine pair weight is endpoint identity multiplicity; impostor pair weight is endpoint multiplicity product",
        "replicates": N_BOOTSTRAP,
        "seed": EVALUATION_BOOTSTRAP_SEED,
        "TAR_and_FMR_intervals": "two-sided percentile 95% intervals",
        "FMR_upper_bound": "one-sided 95th percentile",
        "paired_TAR_difference": "two-sided percentile 95% interval",
    }
    protocol["execution_scripts_sha256"] = {
        "research/prepare_qmagface_survface_comparison_v2.py": sha256(ROOT / "research/prepare_qmagface_survface_comparison_v2.py"),
        "research/analyze_qmagface_survface_comparison_v2.py": sha256(Path(__file__)),
        "research/qmagface_extract_embeddings.py": sha256(ROOT / "research/qmagface_extract_embeddings.py"),
    }
    write_json(protocol_path, protocol)
    return threshold_lock


def evaluate() -> dict[str, Any]:
    protocol_path = OUT / "protocol_lock.json"
    protocol = read_json(protocol_path)
    threshold_csv = OUT / "frozen_thresholds.csv"
    threshold_lock_path = OUT / "threshold_robustness_lock.json"
    if not threshold_csv.is_file() or not threshold_lock_path.is_file():
        raise RuntimeError("Conservative thresholds are not locked; run freeze-thresholds first")
    if sha256(threshold_csv) != protocol["threshold_protocol"]["threshold_file_sha256"]:
        raise RuntimeError("Frozen threshold table does not match the protocol lock")
    if sha256(threshold_lock_path) != protocol["threshold_protocol"]["threshold_lock_sha256"]:
        raise RuntimeError("Threshold robustness lock does not match the protocol lock")
    if sha256(OUT / "test_pairs.csv") != protocol["pair_protocol"]["pair_file_sha256"]:
        raise RuntimeError("New cohort pair list changed after its protocol lock")

    required = [
        OUT / "test_scores.csv", OUT / "test_image_features.csv", OUT / "test_embeddings.npy",
        OUT / "test_scores_manifest.json", OUT / "test_magface" / "magface_image_features.csv",
        OUT / "test_magface" / "magface_embeddings.npy", OUT / "test_magface" / "extract_manifest.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing new-cohort score inputs: " + ", ".join(missing))

    original = mean_base.prepare_rows(OUT, "test", mode="original", split_override="test")
    pair_mean = mean_base.prepare_rows(OUT, "test", mode="pair_mean", split_override="test")
    gap = gap_base.prepare_gap_rows(OUT, "test", split_override="test")
    pairs, mag_cosine, qmag = prior.magface_pair_scores(
        OUT / "test_pairs.csv",
        OUT / "test_magface" / "magface_image_features.csv",
        OUT / "test_magface" / "magface_embeddings.npy",
    )
    pair_ids = [row.pair_id for row in original]
    if pair_ids != [row.pair_id for row in pair_mean] or pair_ids != [row.pair_id for row in gap]:
        raise RuntimeError("New Buffalo-L method scores use different pair ordering")
    if pair_ids != [row["pair_id"] for row in pairs]:
        raise RuntimeError("MagFace scores use different pair ordering")
    expected = protocol["pair_protocol"]
    if len(pairs) != expected["genuine_pairs"] + expected["impostor_pairs"]:
        raise RuntimeError("New cohort pair count differs from its locked protocol")
    if sum(int(row["label"]) == 1 for row in pairs) != expected["genuine_pairs"]:
        raise RuntimeError("New cohort genuine-pair count differs from its locked protocol")
    score_manifest = read_json(OUT / "test_scores_manifest.json")
    mag_manifest = read_json(OUT / "test_magface" / "extract_manifest.json")
    if score_manifest.get("processed") != len(pairs) or score_manifest.get("failed") != 0:
        raise RuntimeError("Buffalo-L processing failures found; no comparison table was generated")
    image_count = len(read_csv(OUT / "test_images.csv"))
    if mag_manifest.get("image_hashes_verified") is not True or mag_manifest.get("image_count") != image_count:
        raise RuntimeError("MagFace extraction manifest does not cover the locked image list")
    if mag_manifest.get("source_image_manifest_sha256") != sha256(OUT / "test_images.csv"):
        raise RuntimeError("MagFace embeddings were extracted from a different image manifest")
    if mag_manifest.get("checkpoint_sha256") != protocol["systems"]["magface50_cosine"]["checkpoint_sha256"]:
        raise RuntimeError("MagFace evaluation checkpoint does not match the protocol lock")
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
    thresholds = {
        (row["method"], float(row["target_development_FMR"])): float(row["score_threshold"])
        for row in threshold_rows
    }
    if len(thresholds) != len(METHODS) * len(TARGETS):
        raise RuntimeError("Frozen threshold table is incomplete or has duplicate method-target rows")

    metrics: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for target in TARGETS:
        accepted = {method: scores[method] >= thresholds[(method, target)] for method in METHODS}
        comparison_pairs = [
            ("buffalo_l_pair_mean_adapter", "buffalo_l_quality_gap_adapter"),
            ("qmagface50", "buffalo_l_quality_gap_adapter"),
            ("magface50_cosine", "qmagface50"),
            ("buffalo_l_global_cosine", "buffalo_l_quality_gap_adapter"),
        ]
        intervals, deltas = prior.cluster_bootstrap(
            pairs,
            accepted,
            comparison_pairs,
            n_bootstrap=N_BOOTSTRAP,
            seed=EVALUATION_BOOTSTRAP_SEED,
        )
        for method in METHODS:
            point = prior.point_metrics(labels, scores[method], accepted[method])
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
        for comparison_index, (left, right) in enumerate(comparison_pairs):
            comparisons.append({
                "target_development_FMR": target,
                "contrast": f"{right} minus {left}",
                "primary_comparison": bool(target == 0.01 and comparison_index == 0),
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
        prediction_rows.append(output_row)

    write_csv(OUT / "head_to_head_metrics.csv", metrics)
    write_csv(OUT / "paired_comparisons.csv", comparisons)
    write_csv(OUT / "pair_predictions.csv", prediction_rows)
    report = [
        "# Conservative-threshold comparison on a new SurvFace cohort",
        "",
        "This additive study evaluates the existing 1:1 face-verification method and title. It does not replace prior results or change the project scope. The v2 identities were excluded from every prior identity, image, and pair manifest; this is an identity-disjoint internal validation from the same QMUL-SurvFace source. Because the candidate method was informed by earlier analyses, it is post-selection validation rather than a study-wide preregistered confirmation.",
        "",
        "The primary contrast is the buffalo_l quality-gap adapter minus the buffalo_l pair-mean adapter at the 1.00% target. This keeps the backbone fixed and isolates the quality-gap feature extension. The QMagFace comparison is secondary and system-level because it uses a different encoder and training data.",
        "",
        "Each system-specific threshold was chosen using only the original 600-identity calibration partition. Selection maximized calibration TAR while requiring both empirical FMR and the one-sided 95% identity-cluster bootstrap upper bound to be at or below the target. Thresholds were frozen before v2 holdout scoring.",
        "",
        "See `head_to_head_metrics.csv` for TAR, FMR, AUC, and uncertainty intervals; `paired_comparisons.csv` for paired TAR differences; `frozen_thresholds.csv` and `threshold_robustness_lock.json` for calibration operating points; and `protocol_lock.json` for the locked cohort and analysis plan.",
        "",
        "The validation remains limited to the SurvFace source and does not establish transfer to a new camera, site, or dataset.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    input_paths = [
        protocol_path, threshold_csv, threshold_lock_path,
        OUT / "test_identities.csv", OUT / "test_images.csv", OUT / "test_pairs.csv",
        OUT / "test_scores.csv", OUT / "test_image_features.csv", OUT / "test_embeddings.npy",
        OUT / "test_scores_manifest.json", OUT / "test_magface" / "extract_manifest.json",
        OUT / "test_magface" / "magface_image_features.csv", OUT / "test_magface" / "magface_embeddings.npy",
        MEAN_MODEL, GAP_MODEL, ROOT / "research/qmagface_extract_embeddings.py", Path(__file__),
    ]
    manifest = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_lock_sha256_at_evaluation": sha256(protocol_path),
        "threshold_lock_sha256": sha256(threshold_lock_path),
        "test_pair_count": len(pairs),
        "test_identity_count": len({row["identity"] for row in read_csv(OUT / "test_identities.csv")}),
        "method_order": list(METHODS),
        "targets": list(TARGETS),
        "primary_comparison": "buffalo_l_quality_gap_adapter minus buffalo_l_pair_mean_adapter at development-FMR target 0.01",
        "bootstrap": {
            "method": "identity-cluster resampling; genuine weight by identity multiplicity; impostor weight by endpoint multiplicity product",
            "replicates": N_BOOTSTRAP,
            "seed": EVALUATION_BOOTSTRAP_SEED,
        },
        "inputs_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in input_paths},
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
