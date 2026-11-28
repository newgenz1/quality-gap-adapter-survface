"""Post-hoc camera-stratum audit on the official SurvFace test pairs.

Uses the frozen 1.00% development-FMR operating points from the separate
benchmark reanalysis. This is descriptive and retrospective.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import reanalyze_frozen_quality_gap_benchmarks as analysis  # noqa: E402
from research import symmetric_quality_adapter_exploratory as mean_base  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap_base  # noqa: E402


OUT = ROOT / "research/outputs/survface_official_quality_gap_camera_audit_v1"
DATA_DIR = analysis.DATASETS["QMUL-SurvFace official test"]
PREDICTIONS = ROOT / "research/outputs/frozen_quality_gap_operating_points_v1/pair_predictions.csv"
THRESHOLD_TABLE = ROOT / "research/outputs/frozen_quality_gap_operating_points_v1/frozen_thresholds.csv"
ALPHA = 0.01
CAMERA_RE = re.compile(r"cam(\d+)_")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing output: {OUT}")

    methods = (
        "global_cosine", "original_adapter", "symmetric_pair_mean",
        "symmetric_mean_plus_gap",
    )
    threshold_rows = [
        row for row in read_csv(THRESHOLD_TABLE)
        if float(row["development_fmr_target"]) == ALPHA
    ]
    thresholds = {row["method"]: float(row["selected_threshold"]) for row in threshold_rows}
    pair_rows = read_csv(DATA_DIR / "test_pairs.csv")
    prediction_rows = {
        row["pair_id"]: row for row in read_csv(PREDICTIONS)
        if row["dataset"] == "QMUL-SurvFace official test"
        and float(row["development_fmr_target"]) == ALPHA
    }
    if set(prediction_rows) != {row["pair_id"] for row in pair_rows}:
        raise RuntimeError("Official-test pairs and frozen prediction rows do not match")

    rows = mean_base.prepare_rows(DATA_DIR, "test", mode="original", split_override="test")
    by_id = {row.pair_id: row for row in rows}
    groups: dict[str, str] = {}
    camera_counts: dict[tuple[str, str], int] = {}
    for pair in pair_rows:
        cams = []
        for field in ("reference_path", "probe_path"):
            match = CAMERA_RE.search(pair[field])
            cams.append(match.group(1) if match else "unknown")
        group = "unknown_camera" if "unknown" in cams else (
            "same_camera" if cams[0] == cams[1] else "cross_camera"
        )
        groups[pair["pair_id"]] = group
        camera_pair = "-".join(sorted(cams))
        label = "genuine" if pair["label"] == "1" else "impostor"
        camera_counts[(camera_pair, label)] = camera_counts.get((camera_pair, label), 0) + 1

    metrics: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    counts: list[dict[str, Any]] = []
    for (camera_pair, label), count in sorted(camera_counts.items()):
        counts.append({"camera_pair": camera_pair, "pair_label": label, "pair_count": count})

    for stratum in ("same_camera", "cross_camera", "unknown_camera"):
        subset = [row for row in rows if groups[row.pair_id] == stratum]
        if not subset:
            continue
        accepted = {
            method: np.asarray([
                prediction_rows[row.pair_id][f"{method}_accept"].lower() == "true"
                for row in subset
            ], dtype=bool)
            for method in methods
        }
        intervals, pairwise = analysis.identity_cluster_bootstrap(
            subset, accepted, seed=analysis.BOOTSTRAP_SEED
        )
        for method in methods:
            point = analysis.point_metrics(subset, accepted[method])
            score_field = f"{method}_score"
            labels = np.asarray([row.label for row in subset], dtype=int)
            score_values = np.asarray([
                float(prediction_rows[row.pair_id][score_field]) for row in subset
            ])
            processed = np.asarray([row.processed for row in subset], dtype=bool)
            point.update({
                "camera_stratum": stratum,
                "method": method,
                "threshold": thresholds[method],
                "AUC": analysis.auc_rank(labels[processed], score_values[processed]),
                "pair_count": len(subset),
                "genuine_pairs": sum(row.label == 1 for row in subset),
                "impostor_pairs": sum(row.label == 0 for row in subset),
                **intervals[method],
            })
            metrics.append(point)
        for contrast_name in (
            "symmetric_mean_plus_gap_minus_symmetric_pair_mean",
            "symmetric_mean_plus_gap_minus_global_cosine",
        ):
            contrasts.append({
                "camera_stratum": stratum,
                "contrast": contrast_name,
                **pairwise[contrast_name],
            })

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "camera_stratified_metrics.csv", metrics)
    write_csv(OUT / "camera_stratified_TAR_contrasts.csv", contrasts)
    write_csv(OUT / "camera_pair_counts.csv", counts)
    source_paths = [
        Path(__file__),
        PREDICTIONS,
        THRESHOLD_TABLE,
        DATA_DIR / "test_pairs.csv",
        DATA_DIR / "test_scores.csv",
        DATA_DIR / "test_image_features.csv",
        DATA_DIR / "test_embeddings.npy",
        analysis.OLD_MODEL,
        analysis.MEAN_DIR / "symmetric_adapter_model.json",
        analysis.GAP_DIR / "symmetric_gap_adapter_model.json",
    ]
    manifest = {
        "analysis_id": "survface_official_quality_gap_camera_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "post-hoc descriptive audit; no model or threshold selection",
        "operating_target": ALPHA,
        "camera_extraction": "parse cam<number> token from each source filename; pairs without both tags go to unknown_camera",
        "processing_failure_policy": "failed genuine attempts count as non-accepts; failed impostor attempts are excluded from FMR denominator and reported",
        "bootstrap": {
            "method": "identity-cluster bootstrap; impostor pair weight is product of endpoint identity weights",
            "replicates": analysis.N_BOOTSTRAP,
            "seed": analysis.BOOTSTRAP_SEED,
        },
        "caveat": "Camera-stratified estimates are secondary post-hoc analyses and do not establish causal quality effects or generalization to another site.",
        "input_sha256": {str(path): analysis.sha256(path) for path in source_paths},
    }
    analysis.write_json(OUT / "audit_manifest.json", manifest)
    return {"metrics": metrics, "contrasts": contrasts, "camera_pair_counts": counts}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
