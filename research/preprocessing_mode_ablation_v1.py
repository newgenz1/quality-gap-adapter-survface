"""Three-way, pair-matched preprocessing ablation for LFW and XQLFW.

Reads existing aligned/no-detect scores plus the new detect-crop-no-align
scores. It fits no model and does not calibrate a deployable threshold.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from research.discriminability import d_prime, equal_error_rate, operating_point_at_fmr, roc_auc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/outputs/detect_crop_noalign_ablation_v1"
BOOTSTRAPS = 5000
SEED = 20261028
TARGET_FMR = 0.01
PIPELINES = {
    "detect_align": "detect + five-point alignment",
    "detect_crop_no_align": "detect + bbox crop, no alignment",
    "no_detect": "whole-frame resize, no detection",
}
SCORE_PATHS = {
    "LFW": {
        "detect_align": ROOT / "research/outputs/main_experiment/test_scores.csv",
        "detect_crop_no_align": OUT / "lfw/test_scores.csv",
        "no_detect": ROOT / "research/outputs/lfw_nodetect_ablation/test_scores.csv",
    },
    "XQLFW": {
        "detect_align": ROOT / "research/outputs/xqlfw_experiment/test_scores.csv",
        "detect_crop_no_align": OUT / "xqlfw/test_scores.csv",
        "no_detect": ROOT / "research/outputs/xqlfw_nodetect_ablation/test_scores.csv",
    },
}


def read_scores(path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing score file: {path}")
    records: dict[str, dict[str, Any]] = {}
    failures = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("condition", "clean") != "clean":
                continue
            if row.get("processing_success", "0") != "1":
                failures += 1
                continue
            key = row["pair_id"]
            if key in records:
                raise ValueError(f"Duplicate clean pair id {key!r} in {path}")
            records[key] = {
                "pair_id": key,
                "label": int(row["label"]),
                "reference_identity": row["reference_identity"],
                "probe_identity": row["probe_identity"],
                "score": float(row["similarity_score"]),
            }
    return records, failures


def point_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    genuine = scores[labels == 1]
    impostor = scores[labels == 0]
    op = operating_point_at_fmr(genuine, impostor, TARGET_FMR)
    return {
        "AUC": float(roc_auc(genuine, impostor)),
        "EER": float(equal_error_rate(genuine, impostor)["eer"]),
        "d_prime": float(d_prime(genuine, impostor)),
        "TAR_at_empirical_1pct_FMR": float(op["tar"]),
        "achieved_empirical_FMR": float(op["achieved_fmr"]),
        "diagnostic_threshold": float(op["threshold"]),
    }


def weighted_auc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    positive = labels == 1
    negative = ~positive
    positive_total = float(weights[positive].sum())
    negative_total = float(weights[negative].sum())
    if positive_total <= 0 or negative_total <= 0:
        return float("nan")
    _, groups = np.unique(scores, return_inverse=True)
    group_count = int(groups.max()) + 1
    positive_by_score = np.bincount(groups[positive], weights=weights[positive], minlength=group_count)
    negative_by_score = np.bincount(groups[negative], weights=weights[negative], minlength=group_count)
    negative_below = np.cumsum(negative_by_score) - negative_by_score
    numerator = float(np.sum(positive_by_score * (negative_below + 0.5 * negative_by_score)))
    return numerator / (positive_total * negative_total)


def weighted_dprime(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    values = []
    for mask in (labels == 1, labels == 0):
        w = weights[mask]
        x = scores[mask]
        total = float(w.sum())
        if total <= 0:
            return float("nan")
        mean = float(np.dot(w, x) / total)
        variance = float(np.dot(w, (x - mean) ** 2) / total)
        values.append((mean, variance))
    pooled = (values[0][1] + values[1][1]) / 2.0
    return (values[0][0] - values[1][0]) / np.sqrt(pooled) if pooled > 0 else float("nan")


def weighted_tar_at_fmr(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    sorted_weights = weights[order]
    boundaries = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, len(scores)]
    g_by_score = np.add.reduceat(sorted_weights * (sorted_labels == 1), boundaries[:-1])
    i_by_score = np.add.reduceat(sorted_weights * (sorted_labels == 0), boundaries[:-1])
    g_total, i_total = float(g_by_score.sum()), float(i_by_score.sum())
    if g_total <= 0 or i_total <= 0:
        return float("nan")
    g_tail = np.cumsum(g_by_score[::-1])[::-1]
    i_tail = np.cumsum(i_by_score[::-1])[::-1]
    feasible = np.flatnonzero(i_tail / i_total <= TARGET_FMR + 1e-12)
    if feasible.size == 0:
        return 0.0
    return float(np.max(g_tail[feasible] / g_total))


def bootstrap_contrasts(
    identities: list[str], labels: np.ndarray, refs: np.ndarray, probes: np.ndarray,
    scores: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    index = {name: i for i, name in enumerate(identities)}
    ref_idx = np.asarray([index[name] for name in refs], dtype=np.int32)
    probe_idx = np.asarray([index[name] for name in probes], dtype=np.int32)
    methods = list(scores)
    samples = {
        metric: {m: np.empty(BOOTSTRAPS, dtype=np.float64) for m in methods}
        for metric in ("AUC", "d_prime", "TAR_at_empirical_1pct_FMR")
    }
    rng = np.random.default_rng(SEED)
    for b in range(BOOTSTRAPS):
        draws = rng.integers(0, len(identities), size=len(identities))
        identity_weights = np.bincount(draws, minlength=len(identities)).astype(np.float64)
        weights = np.where(labels == 1, identity_weights[ref_idx], identity_weights[ref_idx] * identity_weights[probe_idx])
        for method in methods:
            score = scores[method]
            samples["AUC"][method][b] = weighted_auc(labels, score, weights)
            samples["d_prime"][method][b] = weighted_dprime(labels, score, weights)
            samples["TAR_at_empirical_1pct_FMR"][method][b] = weighted_tar_at_fmr(labels, score, weights)
    contrasts: dict[str, dict[str, float]] = {}
    for left, right in (("detect_align", "detect_crop_no_align"), ("detect_crop_no_align", "no_detect")):
        key = f"{right}_minus_{left}"
        contrasts[key] = {}
        for metric, by_method in samples.items():
            delta = by_method[right] - by_method[left]
            contrasts[key][f"{metric}_bootstrap_median"] = float(np.nanmedian(delta))
            contrasts[key][f"{metric}_ci_low_95"] = float(np.nanquantile(delta, 0.025))
            contrasts[key][f"{metric}_ci_high_95"] = float(np.nanquantile(delta, 0.975))
    return contrasts


def analyze_dataset(dataset: str, paths: dict[str, Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    loaded = {method: read_scores(path) for method, path in paths.items()}
    common = set.intersection(*(set(rows) for rows, _ in loaded.values()))
    if not common:
        raise ValueError(f"No common successfully processed pairs for {dataset}")
    pair_ids = sorted(common)
    ref_ids: list[str] = []
    probe_ids: list[str] = []
    labels: list[int] = []
    for pair_id in pair_ids:
        reference = loaded["detect_align"][0][pair_id]
        for method in PIPELINES:
            row = loaded[method][0][pair_id]
            for key in ("label", "reference_identity", "probe_identity"):
                if row[key] != reference[key]:
                    raise ValueError(f"Pair metadata mismatch for {dataset} {pair_id} ({method})")
        labels.append(reference["label"])
        ref_ids.append(reference["reference_identity"])
        probe_ids.append(reference["probe_identity"])
    label_array = np.asarray(labels, dtype=np.int8)
    score_arrays = {
        method: np.asarray([loaded[method][0][pid]["score"] for pid in pair_ids], dtype=np.float64)
        for method in PIPELINES
    }
    metric_rows = []
    for method, description in PIPELINES.items():
        metrics = point_metrics(label_array, score_arrays[method])
        metric_rows.append({
            "dataset": dataset,
            "pipeline": method,
            "description": description,
            "common_pair_count": len(pair_ids),
            "genuine_pairs": int(np.sum(label_array == 1)),
            "impostor_pairs": int(np.sum(label_array == 0)),
            **metrics,
            "note": "TAR at empirical 1% FMR is fitted and measured on the same benchmark scores; diagnostic only.",
        })
    ids = sorted(set(ref_ids) | set(probe_ids))
    contrasts = bootstrap_contrasts(
        ids, label_array, np.asarray(ref_ids), np.asarray(probe_ids), score_arrays
    )
    contrast_rows = []
    for contrast, values in contrasts.items():
        if contrast == "detect_crop_no_align_minus_detect_align":
            left, right = "detect_align", "detect_crop_no_align"
        else:
            left, right = "detect_crop_no_align", "no_detect"
        point_by_method = {row["pipeline"]: row for row in metric_rows}
        values = dict(values)
        for metric in ("AUC", "d_prime", "TAR_at_empirical_1pct_FMR"):
            values[f"{metric}_point_delta"] = point_by_method[right][metric] - point_by_method[left][metric]
        contrast_rows.append({"dataset": dataset, "contrast": contrast, **values})
    counts = {
        "dataset": dataset,
        "pair_ids_in_protocol": len(next(iter(loaded.values()))[0]) + next(iter(loaded.values()))[1],
        "triple_common_successful_pairs": len(pair_ids),
        "identities_in_common_pairs": len(ids),
    }
    for method, (rows, failures) in loaded.items():
        counts[f"{method}_successful_pairs"] = len(rows)
        counts[f"{method}_failed_pairs"] = failures
    return metric_rows, contrast_rows, counts


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    metric_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    count_rows: list[dict[str, Any]] = []
    for dataset, paths in SCORE_PATHS.items():
        metrics, contrasts, counts = analyze_dataset(dataset, paths)
        metric_rows.extend(metrics)
        contrast_rows.extend(contrasts)
        count_rows.append(counts)
    write_csv(OUT / "preprocessing_metrics.csv", metric_rows)
    write_csv(OUT / "paired_preprocessing_contrasts.csv", contrast_rows)
    write_csv(OUT / "pair_processing_counts.csv", count_rows)
    protocol_path = OUT / "protocol_lock.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol["uncertainty"] = {
        "method": "paired identity-cluster bootstrap; genuine weight=reference identity multiplicity, impostor weight=product of endpoint identity multiplicities",
        "replicates": BOOTSTRAPS,
        "seed": SEED,
        "interval": "percentile 95% CI for paired differences",
    }
    input_paths = [Path(__file__), ROOT / "research/features.py", protocol_path]
    input_paths.extend(path for dataset_paths in SCORE_PATHS.values() for path in dataset_paths.values())
    input_sha = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths}
    protocol["scored_artifact_sha256"] = input_sha
    protocol_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Detect-Crop-No-Align Preprocessing Ablation",
        "",
        "This is an exploratory, pair-matched 1:1 verification analysis on existing LFW and XQLFW clean pairs. It separates five-point alignment from face cropping as far as the available images permit.",
        "",
        "The three pipelines are detect+align, detect+bounding-box-crop without alignment, and whole-frame no-detect resize. Every comparison uses only the identical pair IDs successfully processed by all three pipelines.",
        "",
        "AUC, EER, and d-prime describe score separability. TAR at empirical 1% FMR uses the same benchmark impostor scores to choose and measure the operating point; treat it only as a diagnostic ceiling, not a deployable result.",
        "",
        "## Pair-matched results",
        "",
        "| Dataset | Pipeline | Common pairs | AUC | EER | d-prime | TAR at test-matched 1% FMR |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in metric_rows:
        lines.append(
            f"| {row['dataset']} | {row['description']} | {row['common_pair_count']} | {row['AUC']:.4f} | "
            f"{row['EER']:.2%} | {row['d_prime']:.3f} | {row['TAR_at_empirical_1pct_FMR']:.2%} |"
        )
    lines += ["", "## Paired preprocessing contrasts", "", "| Dataset | Contrast | ΔAUC (95% CI) | Δd-prime (95% CI) | ΔTAR at test-matched 1% FMR (95% CI) |", "|---|---|---:|---:|---:|"]
    for row in contrast_rows:
        def fmt(metric: str, scale: float = 1.0) -> str:
            value = float(row[f"{metric}_point_delta"]) * scale
            low = float(row[f"{metric}_ci_low_95"]) * scale
            high = float(row[f"{metric}_ci_high_95"]) * scale
            return f"{value:+.3f} [{low:+.3f}, {high:+.3f}]"
        lines.append(
            f"| {row['dataset']} | {row['contrast']} | {fmt('AUC')} | {fmt('d_prime')} | "
            f"{fmt('TAR_at_empirical_1pct_FMR', 100)} pp |"
        )
    lines += ["", "## Processing counts", "", "| Dataset | Pair IDs | Detect+align successful / failed | Crop-no-align successful / failed | Whole-frame successful / failed | Common successful pairs |", "|---|---:|---:|---:|---:|---:|"]
    for row in count_rows:
        lines.append(
            f"| {row['dataset']} | {row['pair_ids_in_protocol']} | "
            f"{row['detect_align_successful_pairs']} / {row['detect_align_failed_pairs']} | "
            f"{row['detect_crop_no_align_successful_pairs']} / {row['detect_crop_no_align_failed_pairs']} | "
            f"{row['no_detect_successful_pairs']} / {row['no_detect_failed_pairs']} | {row['triple_common_successful_pairs']} |"
        )
    lines += ["", "### Limits", "", "- Results are retrospective and descriptive because the benchmark outcomes were previously inspected.", "- Whole-frame LFW/XQLFW resizing includes background; detect-crop-no-align is the closest available face-crop comparison, but detector boxes may differ from the original dataset crop.", "- These results do not isolate image quality from camera, pose, illumination, compression, or acquisition domain, and do not replace the primary frozen-threshold adapter evaluation.", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {
        "analysis_id": "detect_crop_noalign_ablation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed retrospective exploratory analysis",
        "protocol": str(protocol_path),
        "metrics": str(OUT / "preprocessing_metrics.csv"),
        "contrasts": str(OUT / "paired_preprocessing_contrasts.csv"),
        "processing_counts": str(OUT / "pair_processing_counts.csv"),
        "report": str(OUT / "REPORT.md"),
        "scored_artifact_sha256": input_sha,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(OUT / "REPORT.md")


if __name__ == "__main__":
    main()
