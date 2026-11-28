"""Descriptive camera-stratum audit for the frozen SurvFace quality-gap result."""

from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import symmetric_quality_adapter_exploratory as mean_adapter  # noqa: E402
from research import symmetric_quality_gap_exploratory as gap_adapter  # noqa: E402


COHORT = ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1"
OUT = ROOT / "research/outputs/survface_quality_gap_camera_audit_v1"


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> dict:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite audit directory: {OUT}")
    lock = json.loads((COHORT / "protocol_lock.json").read_text(encoding="utf-8"))
    thresholds = lock["frozen_thresholds"]
    rows = mean_adapter.prepare_rows(COHORT, "test", mode="original", split_override="test")
    mean_rows = mean_adapter.prepare_rows(COHORT, "test", mode="pair_mean", split_override="test")
    gap_rows = gap_adapter.prepare_gap_rows(COHORT, "test", split_override="test")
    mean_model = mean_adapter.load_adapter(
        ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2/symmetric_adapter_model.json"
    )
    gap_model = mean_adapter.load_adapter(
        ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1/symmetric_gap_adapter_model.json"
    )
    processed = np.asarray([row.processed for row in rows], dtype=bool)
    global_accept = np.asarray([row.score >= float(thresholds["global_cosine"]) for row in rows]) & processed
    mean_accept = (
        mean_model.predict_proba(mean_rows) >= float(thresholds["symmetric_pair_mean"])
    ) & processed
    gap_accept = (
        gap_model.predict_proba(gap_rows) >= float(thresholds["symmetric_mean_plus_gap"])
    ) & processed

    pairs = {row["pair_id"]: row for row in mean_adapter.read_csv(COHORT / "test_pairs.csv")}
    group_by_pair: dict[str, str] = {}
    camera_pair_by_pair: dict[str, str] = {}
    camera_pattern = re.compile(r"cam(\d+)_")
    for pair_id, pair in pairs.items():
        found = []
        for key in ("reference_path", "probe_path"):
            match = camera_pattern.search(pair[key])
            found.append(match.group(1) if match else "unknown")
        a, b = found
        group = "unknown_camera" if "unknown" in found else (
            "same_camera" if a == b else "cross_camera"
        )
        group_by_pair[pair_id] = group
        camera_pair_by_pair[pair_id] = "-".join(sorted(found))

    stratum_rows: list[dict] = []
    group_masks: dict[str, np.ndarray] = {}
    bootstrap_by_group: dict[str, tuple[dict, dict]] = {}
    for group in ("same_camera", "cross_camera", "unknown_camera"):
        mask = np.asarray([group_by_pair[row.pair_id] == group for row in rows], dtype=bool)
        group_masks[group] = mask
        subset = [row for row, keep in zip(rows, mask) if keep]
        if not subset:
            continue
        idx = np.flatnonzero(mask)
        intervals = None
        if group != "unknown_camera":
            intervals, paired = mean_adapter.bootstrap(
                subset,
                {"global": mean_accept[idx], "adapter": gap_accept[idx]},
                n_replicates=int(lock["uncertainty"]["replicates"]),
                seed=int(lock["uncertainty"]["seed"]),
            )
            bootstrap_by_group[group] = (intervals, paired)
        for name, decisions in (
            ("global_cosine", global_accept[idx]),
            ("symmetric_pair_mean", mean_accept[idx]),
            ("symmetric_mean_plus_gap", gap_accept[idx]),
        ):
            point = mean_adapter.point_metrics(subset, decisions)
            record = {"camera_stratum": group, "method": name, **point}
            if intervals is not None and name == "symmetric_mean_plus_gap":
                record.update(intervals["adapter"])
            stratum_rows.append(record)

    contrast_rows: list[dict] = []
    count_rows: list[dict] = []
    for group, mask in group_masks.items():
        subset = [row for row, keep in zip(rows, mask) if keep]
        idx = np.flatnonzero(mask)
        if not subset:
            continue
        if group != "unknown_camera":
            _, paired = bootstrap_by_group[group]
            delta = mean_adapter.point_metrics(subset, gap_accept[idx])["TAR"] - mean_adapter.point_metrics(subset, mean_accept[idx])["TAR"]
            contrast_rows.append({
                "camera_stratum": group,
                "contrast": "quality_gap_minus_pair_mean_TAR",
                "delta_TAR": delta,
                "delta_TAR_ci_low_95": paired["paired_TAR_delta_ci_low_95_two_sided"],
                "delta_TAR_ci_high_95": paired["paired_TAR_delta_ci_high_95_two_sided"],
                "genuine_pairs": sum(row.label == 1 for row in subset),
                "impostor_pairs": sum(row.label == 0 for row in subset),
            })

    raw = mean_adapter.read_csv(COHORT / "test_pairs.csv")
    camera_counts: dict[tuple[str, str], int] = {}
    for row in raw:
        key = (camera_pair_by_pair[row["pair_id"]], "genuine" if row["label"] == "1" else "impostor")
        camera_counts[key] = camera_counts.get(key, 0) + 1
    for (camera_pair, label), count in sorted(camera_counts.items()):
        count_rows.append({"camera_pair": camera_pair, "label": label, "pairs": count})

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "camera_stratified_metrics.csv", stratum_rows)
    write_csv(OUT / "camera_stratified_contrasts.csv", contrast_rows)
    write_csv(OUT / "camera_pair_counts.csv", count_rows)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "secondary descriptive audit; model and thresholds remain frozen",
        "cohort_experiment_id": lock["experiment_id"],
        "camera_extraction": "parse cam<number> token from the source image filename; untagged filenames go to unknown_camera",
        "primary_strata": ["same_camera", "cross_camera"],
        "bootstrap": lock["uncertainty"],
        "input_sha256": {
            str(path): mean_adapter.sha256(path)
            for path in (
                COHORT / "protocol_lock.json", COHORT / "test_pairs.csv", COHORT / "test_scores.csv",
                COHORT / "test_image_features.csv", COHORT / "test_embeddings.npy",
                ROOT / "research/outputs/survface_symmetric_adapter_exploratory_v2/symmetric_adapter_model.json",
                ROOT / "research/outputs/survface_symmetric_quality_gap_exploratory_v1/symmetric_gap_adapter_model.json",
                Path(__file__),
            )
        },
    }
    (OUT / "audit_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"strata": stratum_rows, "contrasts": contrast_rows, "camera_pair_counts": count_rows}


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
