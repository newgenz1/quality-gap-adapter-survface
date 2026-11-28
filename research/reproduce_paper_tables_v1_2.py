"""Rebuild the v1.2 manuscript tables from saved experiment artifacts.

This reporting utility does not rerun inference, fit models, or select
thresholds. It writes a separate reproducibility snapshot and input hashes.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/outputs/paper_tables_v1.2"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def one(rows: Iterable[dict[str, str]], **criteria: str) -> dict[str, str]:
    matches = [r for r in rows if all(r.get(k) == v for k, v in criteria.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {criteria}; found {len(matches)}")
    return matches[0]


def pct(value: str | float, digits: int = 2) -> str:
    return f"{100.0 * float(value):.{digits}f}%"


def signed_pp(value: str | float, digits: int = 2) -> str:
    return f"{100.0 * float(value):+.{digits}f}"


def ci_pp(row: dict[str, str]) -> str:
    return f"[{signed_pp(row['delta_TAR_ci_low_95'])}, {signed_pp(row['delta_TAR_ci_high_95'])}]"


def main() -> Path:
    inputs = {
        "operating_metrics": ROOT / "research/outputs/frozen_quality_gap_operating_points_v1/benchmark_metrics.csv",
        "operating_contrasts": ROOT / "research/outputs/frozen_quality_gap_operating_points_v1/paired_TAR_contrasts.csv",
        "validation_metrics": ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1/validation_metrics.csv",
        "validation_contrasts": ROOT / "research/outputs/survface_symmetric_quality_gap_validation_v1/paired_contrasts.csv",
        "replication_metrics": ROOT / "research/outputs/survface_symmetric_quality_gap_replication_v1/replication_metrics.csv",
        "replication_contrasts": ROOT / "research/outputs/survface_symmetric_quality_gap_replication_v1/paired_TAR_contrasts.csv",
        "ablation_metrics": ROOT / "research/outputs/survface_quality_gap_feature_ablation_v1/ablation_metrics.csv",
        "ablation_contrasts": ROOT / "research/outputs/survface_quality_gap_feature_ablation_v1/paired_TAR_contrasts.csv",
        "camera_metrics": ROOT / "research/outputs/survface_official_quality_gap_camera_audit_v1/camera_stratified_metrics.csv",
        "camera_contrasts": ROOT / "research/outputs/survface_official_quality_gap_camera_audit_v1/camera_stratified_TAR_contrasts.csv",
        "adapter_consistency": ROOT / "research/outputs/original_adapter_validation_consistency_v1/cohort_comparison.csv",
        "preprocessing_metrics": ROOT / "research/outputs/detect_crop_noalign_ablation_v1/preprocessing_metrics.csv",
        "preprocessing_contrasts": ROOT / "research/outputs/detect_crop_noalign_ablation_v1/paired_preprocessing_contrasts.csv",
    }
    data = {name: read_csv(path) for name, path in inputs.items()}

    datasets = [
        ("LFW pooled", "LFW"),
        ("XQLFW", "XQLFW"),
        ("QMUL-SurvFace official", "QMUL-SurvFace official test"),
    ]
    methods = [
        ("global_cosine", "Global"),
        ("original_adapter", "Earlier adapter"),
        ("symmetric_pair_mean", "Pair-mean"),
        ("symmetric_mean_plus_gap", "Pair-mean + gaps"),
    ]
    sections = [
        "# Reproduced Manuscript Tables — v1.2",
        "",
        "Generated from saved, versioned CSV artifacts. No inference, model fitting, or threshold selection is performed by this script.",
        "",
        "## Table 1A — Primary benchmark TAR at the frozen 1.00% development-FMR target",
        "",
        "| Benchmark | Global TAR | Earlier adapter TAR | Pair-mean TAR | Pair-mean + gaps TAR | ΔTAR vs. pair-mean (95% CI) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, dataset in datasets:
        vals = {
            method: one(data["operating_metrics"], dataset=dataset, method=method, development_fmr_target="0.01")
            for method, _ in methods
        }
        delta = one(
            data["operating_contrasts"], dataset=dataset,
            contrast="symmetric_mean_plus_gap_minus_symmetric_pair_mean",
            development_fmr_target="0.01",
        )
        sections.append(
            f"| {label} | {pct(vals['global_cosine']['TAR'])} | {pct(vals['original_adapter']['TAR'])} | "
            f"{pct(vals['symmetric_pair_mean']['TAR'])} | {pct(vals['symmetric_mean_plus_gap']['TAR'])} | "
            f"{signed_pp(delta['delta_TAR'])} pp {ci_pp(delta)} |"
        )

    sections += [
        "",
        "## Table 1B — Frozen-threshold FMR and AUC at the same operating point",
        "",
        "| Benchmark | Global FMR | Earlier adapter FMR | Pair-mean FMR | Pair-mean + gaps FMR | AUC: global / earlier / pair-mean / gaps |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for label, dataset in datasets:
        vals = {
            method: one(data["operating_metrics"], dataset=dataset, method=method, development_fmr_target="0.01")
            for method, _ in methods
        }
        fmrs = " / ".join(pct(vals[m]["FMR"]) for m, _ in methods)
        aucs = " / ".join(f"{float(vals[m]['AUC']):.4f}" for m, _ in methods)
        sections.append(f"| {label} | " + " | ".join(pct(vals[m]["FMR"]) for m, _ in methods) + f" | {aucs} |")

    sections += [
        "",
        "## Table 2 — Frozen 0.50% candidate on disjoint SurvFace cohorts",
        "",
        "| Cohort | Pair-mean TAR | Pair-mean + gaps TAR | ΔTAR (95% CI) | Gap FMR | One-sided 95% FMR upper bound |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    cohort_sources = [
        ("Internal validation 1", "validation_metrics", "validation_contrasts", None),
        ("Internal replication 2", "replication_metrics", "replication_contrasts", None),
    ]
    for label, metrics_key, contrasts_key, _ in cohort_sources:
        pair = one(data[metrics_key], method="symmetric_pair_mean")
        gap = one(data[metrics_key], method="symmetric_mean_plus_gap")
        delta = one(data[contrasts_key], contrast="symmetric_mean_plus_gap_minus_symmetric_pair_mean")
        sections.append(
            f"| {label} | {pct(pair['TAR'])} | {pct(gap['TAR'])} | {signed_pp(delta['delta_TAR'])} pp {ci_pp(delta)} | "
            f"{pct(gap['FMR'])} | {pct(gap['FMR_upper_95_one_sided'])} |"
        )
    off_pair = one(data["operating_metrics"], dataset="QMUL-SurvFace official test", method="symmetric_pair_mean", development_fmr_target="0.005")
    off_gap = one(data["operating_metrics"], dataset="QMUL-SurvFace official test", method="symmetric_mean_plus_gap", development_fmr_target="0.005")
    off_delta = one(data["operating_contrasts"], dataset="QMUL-SurvFace official test", contrast="symmetric_mean_plus_gap_minus_symmetric_pair_mean", development_fmr_target="0.005")
    sections.append(
        f"| Official SurvFace test (retrospective) | {pct(off_pair['TAR'])} | {pct(off_gap['TAR'])} | "
        f"{signed_pp(off_delta['delta_TAR'])} pp {ci_pp(off_delta)} | {pct(off_gap['FMR'])} | {pct(off_gap['FMR_upper_95_one_sided'])} |"
    )
    sections += [
        "",
        "The official test row is retrospective and descriptive; the FMR rule was prospectively locked only for the internal identity cohorts.",
        "",
        "## Table 3 — Individual quality-gap ablation at the frozen 0.50% target",
        "",
        "| Variant | Replication TAR | Replication FMR | ΔTAR vs. pair-mean (95% CI) | Official TAR | Official FMR | Official ΔTAR (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    ablation_variants = [
        ("pair_mean", "Pair-mean only"),
        ("pair_mean_plus_blur_gap", "+ blur gap"),
        ("pair_mean_plus_brightness_gap", "+ brightness gap"),
        ("pair_mean_plus_contrast_gap", "+ contrast gap"),
        ("pair_mean_plus_all_gaps", "+ all three gaps"),
    ]
    for method, label in ablation_variants:
        rep = one(data["ablation_metrics"], dataset="second_gap_replication", method=method)
        official = one(data["ablation_metrics"], dataset="official_survface_test", method=method)
        if method == "pair_mean":
            rep_delta = official_delta = "—"
        else:
            rep_ci = one(data["ablation_contrasts"], dataset="second_gap_replication", contrast=f"{method}_minus_pair_mean")
            off_ci = one(data["ablation_contrasts"], dataset="official_survface_test", contrast=f"{method}_minus_pair_mean")
            rep_delta = f"{signed_pp(rep_ci['delta_TAR'])} pp {ci_pp(rep_ci)}"
            official_delta = f"{signed_pp(off_ci['delta_TAR'])} pp {ci_pp(off_ci)}"
        sections.append(
            f"| {label} | {pct(rep['TAR'])} | {pct(rep['FMR'])} | {rep_delta} | "
            f"{pct(official['TAR'])} | {pct(official['FMR'])} | {official_delta} |"
        )

    sections += [
        "",
        "Table 3 confidence intervals use the exploratory ablation run's bootstrap seed; the primary cohort tables use their locked evaluation seeds.",
        "",
        "## Table 4 — Official SurvFace camera strata at the frozen 1.00% target",
        "",
        "| Pair stratum | Pair-mean TAR | Pair-mean + gaps TAR | ΔTAR (95% CI) | Gap FMR | Gap one-sided 95% FMR upper bound |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for stratum, label in (("same_camera", "Same camera"), ("cross_camera", "Cross camera")):
        pair = one(data["camera_metrics"], camera_stratum=stratum, method="symmetric_pair_mean")
        gap = one(data["camera_metrics"], camera_stratum=stratum, method="symmetric_mean_plus_gap")
        delta = one(data["camera_contrasts"], camera_stratum=stratum, contrast="symmetric_mean_plus_gap_minus_symmetric_pair_mean")
        sections.append(
            f"| {label} | {pct(pair['TAR'])} | {pct(gap['TAR'])} | {signed_pp(delta['delta_TAR'])} pp {ci_pp(delta)} | "
            f"{pct(gap['FMR'])} | {pct(gap['FMR_upper_95_one_sided'])} |"
        )
    sections += [
        "",
        "The 171 pairs with missing or unknown camera tags are excluded from the same-camera and cross-camera rows.",
        "",
        "## Table 5 — Frozen original 12-feature adapter across identity-disjoint SurvFace cohorts",
        "",
        "| Cohort | Global TAR | Original adapter TAR | ΔTAR (95% CI) | Adapter FMR | One-sided 95% FMR upper bound |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    consistency_labels = {
        "first_internal_validation": "Internal validation 1",
        "feature_ablation_validation": "Feature-ablation validation",
        "quality_gap_validation": "Quality-gap validation 1",
        "quality_gap_replication": "Quality-gap replication 2†",
        "new_original_adapter_confirmation": "New frozen confirmation",
    }
    for row in data["adapter_consistency"]:
        delta = float(row["delta_TAR_adapter_minus_global_pp"])
        low = float(row["paired_delta_CI_low_95_pp"])
        high = float(row["paired_delta_CI_high_95_pp"])
        sections.append(
            f"| {consistency_labels[row['cohort']]} | {pct(row['global_TAR'])} | {pct(row['adapter_TAR'])} | "
            f"{delta:+.2f} pp [{low:+.2f}, {high:+.2f}] | {pct(row['adapter_FMR'])} | "
            f"{pct(row['adapter_FMR_upper_95_one_sided'])} |"
        )
    sections += [
        "",
        "All rows use the same frozen development-derived thresholds and 600-identity cohorts with 1,500 genuine and 5,000 impostor pairs. The feature-ablation validation's full_12 scores reproduced the frozen adapter with zero maximum probability difference. Intervals are nominal and were not multiplicity-adjusted.",
        "",
        "† The original-adapter versus global contrast in the quality-gap replication cohort is secondary to that cohort's predeclared comparison. Its paired interval was computed retrospectively and includes zero.",
        "",
        "## Table 6 — Pair-matched preprocessing ablation on LFW and XQLFW",
        "",
        "| Dataset | Common pairs | Detect + align AUC | Detect + bbox crop, no align AUC | Whole-frame no-detect AUC | ΔAUC crop/no-align vs align (95% CI) | ΔAUC no-detect vs crop/no-align (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    preprocessing_contrasts = {
        (row["dataset"], row["contrast"]): row
        for row in data["preprocessing_contrasts"]
    }
    for dataset in ("LFW", "XQLFW"):
        metrics = {
            row["pipeline"]: row for row in data["preprocessing_metrics"]
            if row["dataset"] == dataset
        }
        first = preprocessing_contrasts[(dataset, "detect_crop_no_align_minus_detect_align")]
        second = preprocessing_contrasts[(dataset, "no_detect_minus_detect_crop_no_align")]
        fmt_delta = lambda row: (
            f"{float(row['AUC_point_delta']):+.3f} "
            f"[{float(row['AUC_ci_low_95']):+.3f}, {float(row['AUC_ci_high_95']):+.3f}]"
        )
        sections.append(
            f"| {dataset} | {int(metrics['detect_align']['common_pair_count'])} | "
            f"{float(metrics['detect_align']['AUC']):.4f} | "
            f"{float(metrics['detect_crop_no_align']['AUC']):.4f} | "
            f"{float(metrics['no_detect']['AUC']):.4f} | {fmt_delta(first)} | {fmt_delta(second)} |"
        )
    sections += [
        "",
        "All three pipelines use the same successfully processed pair IDs within each dataset. The crop/no-align pipeline reused the saved detector boxes and omitted landmark alignment; whole-frame no-detect resizing also removes face cropping and includes background. This is a retrospective within-dataset diagnostic, not evidence that preprocessing alone explains between-dataset differences. TAR at a threshold selected and measured on the same test impostor scores is omitted because it is diagnostic only.",
    ]
    sections += [
        "",
        "## Source artifacts",
        "",
        *[f"- `{path.relative_to(ROOT).as_posix()}`" for path in inputs.values()],
        "",
    ]

    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "REPRODUCED_TABLES.md"
    output.write_text("\n".join(sections), encoding="utf-8")
    hashes = {}
    for path in [Path(__file__), *inputs.values()]:
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "analysis_id": "paper_tables_v1.2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "tables reconstructed from saved artifacts; retrospective analyses remain descriptive",
        "output": str(output),
        "input_sha256": hashes,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(output)
    return output


if __name__ == "__main__":
    main()
