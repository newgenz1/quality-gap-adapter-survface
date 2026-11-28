"""Retrospective cross-benchmark analysis of the frozen quality-gap adapter.

The adapter and all operating thresholds are loaded from existing frozen
artifacts. This script does not fit a model or select a threshold. The
benchmark outcomes and earlier methods have already been inspected, so this
analysis is descriptive/retrospective and is not confirmatory validation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import symmetric_quality_adapter_exploratory as mean_base  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap_base  # noqa: E402
from research.evaluate_survface_identity_validation import load_adapter  # noqa: E402


OUT = ROOT / "research/outputs/frozen_quality_gap_benchmark_reanalysis_v1"
N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 20261028
DATASETS = {
    "LFW": ROOT / "research/outputs/main_experiment",
    "XQLFW": ROOT / "research/outputs/xqlfw_experiment",
    "QMUL-SurvFace official test": ROOT / "research/outputs/survface_experiment",
}
OLD_MODEL = ROOT / (
    "research/outputs/survface_holdout_adapter_split_v1/adapter/metric_adapter_model.json"
)
MEAN_DIR = ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2"
GAP_DIR = ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1"
VALIDATION_LOCK = ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1/protocol_lock.json"
BOOTSTRAP_IMPL = ROOT / "research/evaluate_survface_identity_validation.py"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def auc_rank(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for ties."""
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    positive = int(labels.sum())
    negative = len(labels) - positive
    if positive == 0 or negative == 0:
        return float("nan")
    rank_sum = 0.0
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        average_rank = ((i + 1) + j) / 2.0  # one-based inclusive rank interval
        rank_sum += average_rank * int(sorted_labels[i:j].sum())
        i = j
    return (rank_sum - positive * (positive + 1) / 2.0) / (positive * negative)


def point_metrics(rows: list[Any], accepted: np.ndarray) -> dict[str, Any]:
    genuine = np.asarray([row.label == 1 for row in rows], dtype=bool)
    impostor_ok = np.asarray(
        [row.label == 0 and row.processed for row in rows], dtype=bool
    )
    genuine_processed = np.asarray(
        [row.label == 1 and row.processed for row in rows], dtype=bool
    )
    g_n = int(genuine.sum())
    i_n = int(impostor_ok.sum())
    g_accept = int((genuine & genuine_processed & accepted).sum())
    i_accept = int((impostor_ok & accepted).sum())
    return {
        "TAR": g_accept / g_n if g_n else float("nan"),
        "FMR": i_accept / i_n if i_n else float("nan"),
        "genuine_accepts": g_accept,
        "genuine_attempts": g_n,
        "false_accepts": i_accept,
        "impostor_attempts": i_n,
        "genuine_processing_failures": int((genuine & ~genuine_processed).sum()),
        "impostor_processing_failures": int(
            sum(row.label == 0 and not row.processed for row in rows)
        ),
    }


def identity_cluster_bootstrap(
    rows: list[Any],
    decisions: dict[str, np.ndarray],
    *,
    seed: int,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    identities = sorted(
        {row.ref_identity for row in rows} | {row.probe_identity for row in rows}
    )
    identity_index = {identity: i for i, identity in enumerate(identities)}
    ref = np.asarray([identity_index[row.ref_identity] for row in rows], dtype=np.int32)
    probe = np.asarray([identity_index[row.probe_identity] for row in rows], dtype=np.int32)
    genuine = np.asarray([row.label == 1 for row in rows], dtype=bool)
    impostor_ok = np.asarray(
        [row.label == 0 and row.processed for row in rows], dtype=bool
    )
    genuine_processed = np.asarray(
        [row.label == 1 and row.processed for row in rows], dtype=bool
    )
    names = list(decisions)
    tar_samples = {name: np.empty(N_BOOTSTRAP) for name in names}
    fmr_samples = {name: np.empty(N_BOOTSTRAP) for name in names}
    deltas = {
        (left, right): np.empty(N_BOOTSTRAP)
        for left in names for right in names if left != right
    }
    rng = np.random.default_rng(seed)
    valid = 0
    for _ in range(N_BOOTSTRAP):
        draws = rng.integers(0, len(identities), size=len(identities))
        weights = np.bincount(draws, minlength=len(identities)).astype(np.float64)
        g_weight = weights[ref[genuine]]
        i_weight = weights[ref[impostor_ok]] * weights[probe[impostor_ok]]
        g_den = float(g_weight.sum())
        i_den = float(i_weight.sum())
        if g_den == 0 or i_den == 0:
            continue
        for name, accepted in decisions.items():
            tar = float(
                (g_weight * accepted[genuine] * genuine_processed[genuine]).sum() / g_den
            )
            fmr = float((i_weight * accepted[impostor_ok]).sum() / i_den)
            tar_samples[name][valid] = tar
            fmr_samples[name][valid] = fmr
        for (left, right), samples in deltas.items():
            samples[valid] = tar_samples[right][valid] - tar_samples[left][valid]
        valid += 1
    if valid < int(0.99 * N_BOOTSTRAP):
        raise RuntimeError(f"Only {valid}/{N_BOOTSTRAP} valid bootstrap samples")

    intervals: dict[str, dict[str, float]] = {}
    for name in names:
        tar = tar_samples[name][:valid]
        fmr = fmr_samples[name][:valid]
        intervals[name] = {
            "TAR_ci_low_95": float(np.quantile(tar, 0.025)),
            "TAR_ci_high_95": float(np.quantile(tar, 0.975)),
            "FMR_ci_low_95": float(np.quantile(fmr, 0.025)),
            "FMR_ci_high_95": float(np.quantile(fmr, 0.975)),
            "FMR_upper_95_one_sided": float(np.quantile(fmr, 0.95)),
        }
    contrasts: dict[str, dict[str, float]] = {}
    for (left, right), samples in deltas.items():
        diff = samples[:valid]
        contrasts[f"{right}_minus_{left}"] = {
            "delta_TAR": float(
                point_metrics(rows, decisions[right])["TAR"]
                - point_metrics(rows, decisions[left])["TAR"]
            ),
            "delta_TAR_ci_low_95": float(np.quantile(diff, 0.025)),
            "delta_TAR_ci_high_95": float(np.quantile(diff, 0.975)),
            "valid_bootstrap_replicates": valid,
        }
    return intervals, contrasts


def evaluate_dataset(
    dataset: str,
    directory: Path,
    adapters: dict[str, Any],
    thresholds: dict[str, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    original = mean_base.prepare_rows(
        directory, "test", mode="original", split_override="test"
    )
    pair_mean = mean_base.prepare_rows(
        directory, "test", mode="pair_mean", split_override="test"
    )
    gap = gap_base.prepare_gap_rows(
        directory, "test", split_override="test"
    )
    if not (len(original) == len(pair_mean) == len(gap)):
        raise RuntimeError(f"Pair count mismatch in {dataset}")
    pair_ids = [row.pair_id for row in original]
    if pair_ids != [row.pair_id for row in pair_mean] or pair_ids != [row.pair_id for row in gap]:
        raise RuntimeError(f"Pair order mismatch in {dataset}")

    probabilities = {
        "global_cosine": np.asarray([row.score for row in original], dtype=float),
        "original_adapter": adapters["original_adapter"].predict_proba(original),
        "symmetric_pair_mean": adapters["symmetric_pair_mean"].predict_proba(pair_mean),
        "symmetric_mean_plus_gap": adapters["symmetric_mean_plus_gap"].predict_proba(gap),
    }
    accepted: dict[str, np.ndarray] = {}
    for name, scores in probabilities.items():
        # Global cosine has its own frozen cosine operating point. Adapter
        # thresholds are frozen from the same SurvFace development protocol.
        threshold = thresholds[name]
        processed = np.asarray([row.processed for row in original], dtype=bool)
        accepted[name] = (scores >= threshold) & processed

    intervals, contrasts = identity_cluster_bootstrap(
        original, accepted, seed=BOOTSTRAP_SEED
    )
    metrics: list[dict[str, Any]] = []
    labels = np.asarray([row.label for row in original], dtype=int)
    for name in probabilities:
        point = point_metrics(original, accepted[name])
        valid_score = np.asarray(
            [row.processed for row in original], dtype=bool
        ) & np.isfinite(probabilities[name])
        point.update({
            "dataset": dataset,
            "method": name,
            "threshold": thresholds[name],
            "AUC": auc_rank(labels[valid_score], probabilities[name][valid_score]),
            "processed_pairs_for_AUC": int(valid_score.sum()),
            "total_pairs": len(original),
            **intervals[name],
        })
        metrics.append(point)

    contrast_rows = [
        {"dataset": dataset, "contrast": name, **values}
        for name, values in contrasts.items()
        if name in {
            "symmetric_mean_plus_gap_minus_global_cosine",
            "symmetric_mean_plus_gap_minus_original_adapter",
            "symmetric_mean_plus_gap_minus_symmetric_pair_mean",
        }
    ]
    prediction_rows: list[dict[str, Any]] = []
    for i, row in enumerate(original):
        record: dict[str, Any] = {
            "dataset": dataset,
            "pair_id": row.pair_id,
            "label": row.label,
            "reference_identity": row.ref_identity,
            "probe_identity": row.probe_identity,
            "processed": row.processed,
            "failure_reason": "" if row.processed else "processing failure",
        }
        for name in probabilities:
            record[f"{name}_score"] = float(probabilities[name][i])
            record[f"{name}_accept"] = bool(accepted[name][i])
        prediction_rows.append(record)
    return metrics, contrast_rows, prediction_rows


def main() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing output: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)

    val_lock = read_json(VALIDATION_LOCK)
    thresholds = {
        "global_cosine": float(val_lock["frozen_thresholds"]["global_cosine"]),
        "original_adapter": float(val_lock["frozen_thresholds"]["original_adapter"]),
        "symmetric_pair_mean": float(val_lock["frozen_thresholds"]["symmetric_pair_mean"]),
        "symmetric_mean_plus_gap": float(val_lock["frozen_thresholds"]["symmetric_mean_plus_gap"]),
    }
    adapters = {
        "original_adapter": load_adapter(OLD_MODEL),
        "symmetric_pair_mean": load_adapter(MEAN_DIR / "symmetric_adapter_model.json"),
        "symmetric_mean_plus_gap": load_adapter(GAP_DIR / "symmetric_gap_adapter_model.json"),
    }

    sources = [
        Path(__file__),
        Path(mean_base.__file__),
        Path(gap_base.__file__),
        ROOT / "research/metric_adapter.py",
        BOOTSTRAP_IMPL,
        OLD_MODEL,
        MEAN_DIR / "symmetric_adapter_model.json",
        GAP_DIR / "symmetric_gap_adapter_model.json",
        VALIDATION_LOCK,
        MEAN_DIR / "symmetric_adapter_threshold.json",
        GAP_DIR / "symmetric_gap_adapter_threshold.json",
    ]
    for directory in DATASETS.values():
        sources.extend(directory / f"test_{suffix}" for suffix in (
            "scores.csv", "image_features.csv", "embeddings.npy", "pairs.csv"
        ))
    input_hashes = {str(path): sha256(path) for path in sources}
    protocol = {
        "analysis_id": "frozen_quality_gap_benchmark_reanalysis_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "retrospective descriptive reanalysis; benchmark outcomes were previously inspected",
        "research_scope": "1:1 face verification; frozen backbone, four frozen scoring methods, and SurvFace-development thresholds",
        "threshold_policy": "use the previously frozen global cosine, original adapter, symmetric pair-mean, and symmetric mean-plus-gap thresholds; no threshold refitting on benchmark datasets",
        "thresholds": thresholds,
        "primary_question": "Does the new frozen quality-gap adapter retain ranking and operating-point behavior on existing LFW, XQLFW, and official SurvFace test artifacts?",
        "processing_failure_policy": "failed genuine attempts count as non-accepts; failed impostor attempts are excluded from FMR denominator; all failures are reported",
        "uncertainty": {
            "method": "identity-cluster bootstrap; impostor pair weight is product of endpoint identity weights",
            "replicates": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
        },
        "caveats": [
            "This is not a confirmatory external validation: the benchmark results and earlier methods were already inspected.",
            "All adapter operating thresholds were selected on SurvFace development data; cross-dataset FMR/TAR therefore measure threshold transfer, not per-dataset calibrated performance.",
            "AUC is reported as a threshold-independent ranking diagnostic and does not replace the frozen-threshold operating-point metrics.",
        ],
        "input_sha256": input_hashes,
        "frozen_model_sha256": {
            str(OLD_MODEL): sha256(OLD_MODEL),
            str(MEAN_DIR / "symmetric_adapter_model.json"): sha256(MEAN_DIR / "symmetric_adapter_model.json"),
            str(GAP_DIR / "symmetric_gap_adapter_model.json"): sha256(GAP_DIR / "symmetric_gap_adapter_model.json"),
        },
    }
    write_json(OUT / "protocol_lock.json", protocol)

    metrics: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for dataset, directory in DATASETS.items():
        dataset_metrics, dataset_contrasts, dataset_predictions = evaluate_dataset(
            dataset, directory, adapters, thresholds
        )
        metrics.extend(dataset_metrics)
        contrasts.extend(dataset_contrasts)
        predictions.extend(dataset_predictions)

    changed = [str(path) for path, digest in input_hashes.items() if sha256(Path(path)) != digest]
    if changed:
        raise RuntimeError(f"An input changed during analysis: {changed}")

    write_csv(OUT / "benchmark_metrics.csv", metrics)
    write_csv(OUT / "paired_TAR_contrasts.csv", contrasts)
    write_csv(OUT / "pair_predictions.csv", predictions)

    lines = [
        "# Frozen quality-gap adapter: retrospective benchmark reanalysis",
        "",
        "This run applies the already-frozen adapters and thresholds to existing LFW, XQLFW, and official QMUL-SurvFace test artifacts. It does not fit models or choose dataset-specific thresholds. Since benchmark outcomes and earlier methods had already been inspected, this is descriptive evidence only, not confirmatory validation.",
        "",
        "The fixed-threshold TAR/FMR values measure transfer of the SurvFace-development operating point. AUC is included as a separate ranking diagnostic. Failed genuine pairs count as non-accepts; failed impostor pairs are excluded from the FMR denominator and are reported.",
        "",
        "See `benchmark_metrics.csv` for TAR, FMR, AUC, confidence intervals, and failure counts; `paired_TAR_contrasts.csv` for paired identity-cluster-bootstrap TAR differences; and `pair_predictions.csv` for reproducible per-pair scores and decisions.",
        "",
    ]
    for dataset in DATASETS:
        lines.append(f"## {dataset}")
        lines.append("")
        for row in [r for r in metrics if r["dataset"] == dataset]:
            lines.append(
                f"- {row['method']}: TAR {row['TAR']:.4%}, FMR {row['FMR']:.4%}, "
                f"AUC {row['AUC']:.4f}; TAR 95% CI "
                f"[{row['TAR_ci_low_95']:.4%}, {row['TAR_ci_high_95']:.4%}]; "
                f"failed genuine/impostor {row['genuine_processing_failures']}/"
                f"{row['impostor_processing_failures']}."
            )
        for row in [r for r in contrasts if r["dataset"] == dataset and r["contrast"] == "symmetric_mean_plus_gap_minus_symmetric_pair_mean"]:
            lines.append(
                f"- Primary contrast, mean-plus-gap minus pair-mean: "
                f"{row['delta_TAR']:+.4%} pp as rate difference; 95% CI "
                f"[{row['delta_TAR_ci_low_95']:+.4%}, {row['delta_TAR_ci_high_95']:+.4%}]."
            )
        lines.append("")
    report_path = OUT / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    write_json(OUT / "manifest.json", {
        "analysis_id": protocol["analysis_id"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": str(OUT / "protocol_lock.json"),
        "metrics": str(OUT / "benchmark_metrics.csv"),
        "contrasts": str(OUT / "paired_TAR_contrasts.csv"),
        "pair_predictions": str(OUT / "pair_predictions.csv"),
        "report": str(report_path),
        "status": "completed retrospective analysis; prior artifacts preserved",
    })
    return {"output": str(OUT), "metrics": metrics, "primary_contrasts": contrasts}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
