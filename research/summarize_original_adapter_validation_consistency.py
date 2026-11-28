"""Summarize frozen original-adapter results across identity-disjoint cohorts."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from research.evaluate_survface_identity_validation import bootstrap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/outputs/original_adapter_validation_consistency_v1"
COHORT_DIRS = {
    "first_internal_validation": ROOT / "research/outputs/survface_identity_validation_v1",
    "feature_ablation_validation": ROOT / "research/outputs/survface_ablation_validation_v1",
    "quality_gap_validation": ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1",
    "quality_gap_replication": ROOT / "research/outputs/survface_symmetric_quality_gap_replication_v1",
    "new_original_adapter_confirmation": ROOT / "research/outputs/survface_original_adapter_confirmation_v1",
}
GLOBAL_THRESHOLD = 0.592734336853
ADAPTER_THRESHOLD = 0.902681002966


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def metric_row(path: Path, key: str, value: str) -> dict[str, str]:
    matches = [row for row in read_csv(path) if row[key] == value]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {key}={value!r} row in {path}; got {len(matches)}")
    return matches[0]


def check_thresholds(global_tau: str | float, adapter_tau: str | float, label: str) -> None:
    if abs(float(global_tau) - GLOBAL_THRESHOLD) > 1e-10:
        raise RuntimeError(f"Global threshold changed for {label}: {global_tau}")
    if abs(float(adapter_tau) - ADAPTER_THRESHOLD) > 1e-10:
        raise RuntimeError(f"Adapter threshold changed for {label}: {adapter_tau}")


def comparison_row(
    name: str,
    identities: int,
    global_result: dict[str, str],
    adapter_result: dict[str, str],
    delta: float,
    ci_low: float,
    ci_high: float,
    ci_note: str,
) -> dict[str, Any]:
    check_thresholds(global_result["threshold"], adapter_result["threshold"], name)
    if int(global_result["genuine_attempts"]) != int(adapter_result["genuine_attempts"]):
        raise RuntimeError(f"Genuine denominators differ for {name}")
    if int(global_result["impostor_attempts"]) != int(adapter_result["impostor_attempts"]):
        raise RuntimeError(f"Impostor denominators differ for {name}")
    return {
        "cohort": name,
        "identity_count": identities,
        "genuine_attempts": int(adapter_result["genuine_attempts"]),
        "impostor_attempts": int(adapter_result["impostor_attempts"]),
        "global_TAR": float(global_result["TAR"]),
        "global_FMR": float(global_result["FMR"]),
        "adapter_TAR": float(adapter_result["TAR"]),
        "adapter_FMR": float(adapter_result["FMR"]),
        "adapter_FMR_upper_95_one_sided": float(
            adapter_result.get("FMR_upper_95_one_sided", adapter_result.get("FMR_upper_95", "nan"))
        ),
        "delta_TAR_adapter_minus_global_pp": delta * 100.0,
        "paired_delta_CI_low_95_pp": ci_low * 100.0,
        "paired_delta_CI_high_95_pp": ci_high * 100.0,
        "paired_CI_excludes_zero": ci_low > 0 or ci_high < 0,
        "paired_CI_status": ci_note,
    }


def summarize_first_validation() -> dict[str, Any]:
    out = COHORT_DIRS["first_internal_validation"]
    global_row = metric_row(out / "validation_metrics.csv", "method", "Global cosine")
    adapter_row = metric_row(out / "validation_metrics.csv", "method", "Quality-Aware Metric Adapter")
    comparison = json.loads((out / "validation_comparison.json").read_text(encoding="utf-8"))
    return comparison_row(
        "first_internal_validation", comparison["identity_count"], global_row, adapter_row,
        comparison["paired_TAR_delta_adapter_minus_global"],
        comparison["paired_TAR_delta_ci_low_95_two_sided"],
        comparison["paired_TAR_delta_ci_high_95_two_sided"], "previously reported paired CI",
    )


def summarize_ablation_validation() -> dict[str, Any]:
    out = COHORT_DIRS["feature_ablation_validation"]
    path = out / "ablation_validation_metrics.csv"
    global_row = next(row for row in read_csv(path)
                      if float(row["alpha_target"]) == 0.005 and row["variant"] == "global_cosine")
    adapter_row = next(row for row in read_csv(path)
                       if float(row["alpha_target"]) == 0.005 and row["variant"] == "full_12")
    contrast = next(row for row in read_csv(out / "ablation_paired_TAR_contrasts.csv")
                    if float(row["alpha_target"]) == 0.005
                    and row["contrast"] == "full_12_minus_global_cosine")
    global_metric = {
        "threshold": global_row["frozen_threshold"], "TAR": global_row["validation_TAR"],
        "FMR": global_row["validation_FMR"], "genuine_attempts": global_row["genuine_trials"],
        "impostor_attempts": global_row["impostor_trials"],
    }
    adapter_metric = {
        "threshold": adapter_row["frozen_threshold"], "TAR": adapter_row["validation_TAR"],
        "FMR": adapter_row["validation_FMR"],
        "genuine_attempts": adapter_row["genuine_trials"],
        "impostor_attempts": adapter_row["impostor_trials"],
        "FMR_upper_95_one_sided": adapter_row["validation_FMR_upper_95_one_sided"],
    }
    identity_count = len(read_csv(out / "test_identities.csv"))
    return comparison_row(
        "feature_ablation_validation", identity_count, global_metric, adapter_metric,
        float(contrast["delta_TAR"]), float(contrast["delta_TAR_ci_low_95"]),
        float(contrast["delta_TAR_ci_high_95"]), "previously reported paired CI",
    )


def summarize_quality_gap_validation() -> dict[str, Any]:
    out = COHORT_DIRS["quality_gap_validation"]
    path = out / "validation_metrics.csv"
    global_row = metric_row(path, "method", "global_cosine")
    adapter_row = metric_row(path, "method", "original_adapter")
    return comparison_row(
        "quality_gap_validation", len(read_csv(out / "test_identities.csv")), global_row,
        adapter_row, float(adapter_row["delta_TAR_vs_global"]),
        float(adapter_row["delta_TAR_ci_low_95"]), float(adapter_row["delta_TAR_ci_high_95"]),
        "previously reported paired CI",
    )


def summarize_quality_gap_replication() -> dict[str, Any]:
    out = COHORT_DIRS["quality_gap_replication"]
    global_row = metric_row(out / "replication_metrics.csv", "method", "global_cosine")
    adapter_row = metric_row(out / "replication_metrics.csv", "method", "original_adapter")
    predictions = read_csv(out / "pair_predictions.csv")
    rows = [SimpleNamespace(
        ref_identity=row["reference_identity"],
        probe_identity=row["probe_identity"],
        label=int(row["label"]),
        processed=row["processed"].lower() == "true",
    ) for row in predictions]
    accepted = {
        "global": np.asarray([row["global_cosine_accept"].lower() == "true" for row in predictions]),
        "adapter": np.asarray([row["original_adapter_accept"].lower() == "true" for row in predictions]),
    }
    lock = json.loads((out / "protocol_lock.json").read_text(encoding="utf-8"))
    _, paired = bootstrap(
        rows, accepted,
        n_replicates=int(lock["uncertainty"]["replicates"]),
        seed=int(lock["uncertainty"]["seed"]),
    )
    return comparison_row(
        "quality_gap_replication", paired["identity_count"], global_row, adapter_row,
        paired["paired_TAR_delta_adapter_minus_global"],
        paired["paired_TAR_delta_ci_low_95_two_sided"],
        paired["paired_TAR_delta_ci_high_95_two_sided"],
        "secondary paired contrast computed retrospectively; not the cohort's primary comparison",
    )


def summarize_new_confirmation() -> dict[str, Any]:
    out = COHORT_DIRS["new_original_adapter_confirmation"]
    global_row = metric_row(out / "validation_metrics.csv", "method", "Global cosine")
    adapter_row = metric_row(out / "validation_metrics.csv", "method", "Quality-Aware Metric Adapter")
    comparison = json.loads((out / "validation_comparison.json").read_text(encoding="utf-8"))
    return comparison_row(
        "new_original_adapter_confirmation", comparison["identity_count"], global_row,
        adapter_row, comparison["paired_TAR_delta_adapter_minus_global"],
        comparison["paired_TAR_delta_ci_low_95_two_sided"],
        comparison["paired_TAR_delta_ci_high_95_two_sided"], "predeclared paired CI",
    )


def main() -> dict[str, Any]:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {OUT}")
    missing = [str(path) for folder in COHORT_DIRS.values()
               for path in (folder / "test_identities.csv",) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing identity lists: " + ", ".join(missing))

    identity_sets = {
        name: {row["identity"] for row in read_csv(folder / "test_identities.csv")}
        for name, folder in COHORT_DIRS.items()
    }
    overlaps: dict[str, int] = {}
    names = list(identity_sets)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            count = len(identity_sets[left] & identity_sets[right])
            overlaps[f"{left}__{right}"] = count
            if count:
                raise RuntimeError(f"Identity overlap between {left} and {right}: {count}")

    rows = [
        summarize_first_validation(),
        summarize_ablation_validation(),
        summarize_quality_gap_validation(),
        summarize_quality_gap_replication(),
        summarize_new_confirmation(),
    ]
    if any(row["adapter_FMR_upper_95_one_sided"] > 0.01 for row in rows):
        raise RuntimeError("At least one cohort's adapter FMR upper bound exceeds 1%")

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "cohort_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    sources = [
        folder / filename
        for folder in COHORT_DIRS.values()
        for filename in ("test_identities.csv", "test_pairs.csv", "test_scores.csv")
    ]
    manifest = {
        "analysis": "Frozen original 12-feature adapter versus global cosine across existing SurvFace identity-disjoint cohorts",
        "cohort_count": len(rows),
        "all_pairwise_identity_overlaps_zero": all(value == 0 for value in overlaps.values()),
        "pairwise_identity_overlap_counts": overlaps,
        "thresholds": {"global_cosine": GLOBAL_THRESHOLD, "original_adapter": ADAPTER_THRESHOLD},
        "adapter_paired_CI_excludes_zero_count": sum(row["paired_CI_excludes_zero"] for row in rows),
        "adapter_FMR_upper_bound_at_most_1pct_count": sum(
            row["adapter_FMR_upper_95_one_sided"] <= 0.01 for row in rows
        ),
        "replication_contrast_note": rows[3]["paired_CI_status"],
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in sources},
        "output": csv_path.name,
        "interpretation_limit": (
            "These are identity-disjoint cohorts from the same SurvFace source, not external camera/site validations. "
            "The original-adapter versus global contrast in the quality-gap replication cohort is secondary and was "
            "computed retrospectively; do not interpret the five-cohort tally as a pooled confirmatory test."
        ),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    significant = manifest["adapter_paired_CI_excludes_zero_count"]
    report = (
        "# Frozen Original-Adapter Consistency Audit\n\n"
        "This audit compares the original 12-feature adapter with global cosine at the same frozen development-derived "
        "thresholds across five previously generated SurvFace identity-disjoint cohorts. It does not refit the adapter "
        "or retune thresholds.\n\n"
        f"The adapter has a positive TAR difference in **{sum(row['delta_TAR_adapter_minus_global_pp'] > 0 for row in rows)} of 5 cohorts**. "
        f"Its paired 95% TAR-difference CI excludes zero in **{significant} of 5 cohorts**. "
        f"The one-sided 95% FMR upper bound is at most 1% in **{manifest['adapter_FMR_upper_bound_at_most_1pct_count']} of 5 cohorts**.\n\n"
        "The secondary original-adapter versus global contrast in the quality-gap replication cohort has a positive point "
        "difference, but its retrospectively calculated paired interval crosses zero. The cohort's predeclared primary "
        "comparison was for a different adapter variant.\n\n"
        "These results are consistent internal evidence from disjoint identities within the same SurvFace source. They "
        "are not external camera/site validation, and the five-cohort tally is descriptive rather than a pooled or "
        "study-wide confirmatory test. See `cohort_comparison.csv` for cohort-level values and `manifest.json` for input hashes.\n"
    )
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
