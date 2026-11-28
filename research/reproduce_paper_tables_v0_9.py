"""Rebuild the manuscript tables from the frozen v0.9 experiment outputs.

This is a reporting utility, not an experiment runner: it reads only saved CSV
and JSON artifacts and writes a separate Markdown snapshot under outputs/.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "research" / "outputs" / "paper_tables_v0.9"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def one(rows: Iterable[dict[str, str]], **criteria: str) -> dict[str, str]:
    matches = [row for row in rows if all(row.get(key) == value for key, value in criteria.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {criteria}, found {len(matches)}")
    return matches[0]


def pct(value: str, digits: int = 2) -> str:
    return f"{100.0 * float(value):.{digits}f}"


def signed(value: float, digits: int = 2) -> str:
    return f"{value:+.{digits}f}"


def table1() -> str:
    pairs = [
        ("LFW (pooled clean + synthetic 32-pixel low-resolution)", "main_experiment"),
        ("XQLFW (supplied cross-quality pairs)", "xqlfw_experiment"),
        ("QMUL-SurvFace", "survface_experiment"),
    ]
    adapter_rows = read_csv(ROOT / "research/outputs/survface_holdout_adapter_split_v1/adapter/metric_adapter_metrics.csv")
    paired = read_csv(ROOT / "research/outputs/survface_holdout_adapter_split_v1/paired_delta/paired_delta.csv")
    official_sf = read_csv(ROOT / "research/outputs/paper_comparability_audit_v1/survface_frozen_threshold_rates.csv")
    lines = [
        "| Test benchmark | Global cosine TAR | Quality-conditioned TAR | Proposed adapter TAR | ΔTAR vs. global (95% CI) | Observed FMR (global → adapter) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, dataset in pairs:
        baseline = read_csv(ROOT / f"research/outputs/survface_holdout_adapter_split_v1/baselines/{dataset}/test_metrics.csv")
        global_row = one(baseline, strategy="global", alpha="0.01", condition="POOLED", evaluation_mode="end_to_end")
        quality_row = one(baseline, strategy="quality_conditioned", alpha="0.01", condition="POOLED", evaluation_mode="end_to_end")
        adapter = one(adapter_rows, method="metric_adapter", target_dataset=dataset, condition="POOLED", evaluation_mode="end_to_end", alpha="0.01")
        contrast = one(paired, target_dataset=dataset, method_a="global", method_b="proposed_metric_adapter", metric="TAR")
        delta_pp = 100 * float(contrast["delta"])
        low_pp = 100 * float(contrast["ci_low"])
        high_pp = 100 * float(contrast["ci_high"])
        if dataset == "survface_experiment":
            global_fmr = one(official_sf, method="global")["FMR_archive_rows_including_duplicate"]
            adapter_fmr = one(official_sf, method="adapter")["FMR_archive_rows_including_duplicate"]
        else:
            global_fmr = global_row["observed_FMR"]
            adapter_fmr = adapter["observed_FMR"]
        fmr = f"{pct(global_fmr)}% → {pct(adapter_fmr)}%"
        delta_ci = f"{signed(delta_pp)} pp [{signed(low_pp)}, {signed(high_pp)}]"
        lines.append(
            f"| {label} | {pct(global_row['observed_TAR'])}% | {pct(quality_row['observed_TAR'])}% | "
            f"**{pct(adapter['observed_TAR'])}%** | **{delta_ci}** | {fmr} |"
        )
    return "\n".join(lines)


def table2() -> str:
    rows = read_csv(ROOT / "research/outputs/survface_identity_validation_v1/validation_metrics.csv")
    lines = [
        "| Method | Frozen threshold | TAR (95% CI) | FMR | One-sided 95% FMR upper bound | False accepts | Passes FMR rule |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        tar_ci = f"{pct(row['TAR'])}% ({pct(row['TAR_ci_low_95_two_sided'])}–{pct(row['TAR_ci_high_95_two_sided'])})"
        false_accepts = f"{row['false_accepts']}/{row['impostor_attempts']}"
        passed = "Yes" if row["passes_predeclared_FMR_criterion"].lower() == "true" else "No"
        lines.append(
            f"| {row['method']} | {float(row['threshold']):.6f} | {tar_ci} | {pct(row['FMR'])}% | "
            f"{pct(row['FMR_upper_95_one_sided'])}% | {false_accepts} | {passed} |"
        )
    comparison = json.loads((ROOT / "research/outputs/survface_identity_validation_v1/validation_comparison.json").read_text(encoding="utf-8"))
    delta = 100 * comparison["paired_TAR_delta_adapter_minus_global"]
    low = 100 * comparison["paired_TAR_delta_ci_low_95_two_sided"]
    high = 100 * comparison["paired_TAR_delta_ci_high_95_two_sided"]
    lines += ["", f"Paired adapter-minus-global ΔTAR: {signed(delta, 2)} pp (95% CI [{signed(low, 2)}, {signed(high, 2)}])."]
    return "\n".join(lines)


def table3() -> str:
    rows = read_csv(ROOT / "research/outputs/survface_ablation_validation_v1/ablation_validation_metrics.csv")
    names = {
        "global_cosine": "Global cosine",
        "cosine_only": "Cosine only",
        "cosine_plus_pair_statistics": "Cosine + pair statistics",
        "cosine_plus_quality": "Cosine + quality",
        "cosine_pair_quality_no_interactions": "Pair + quality, no interactions",
        "full_12": "Full 12-feature adapter",
    }
    lines = [
        "| Alpha target | Variant | Threshold | TAR (95% CI) | FMR | FMR upper 95% | AUC |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for alpha in ("0.005", "0.01"):
        for variant in names:
            row = one(rows, alpha_target=alpha, variant=variant)
            tar_ci = f"{pct(row['validation_TAR'], 3)} [{pct(row['validation_TAR_ci_low_95'], 3)}, {pct(row['validation_TAR_ci_high_95'], 3)}]"
            lines.append(
                f"| {100 * float(alpha):.2f}% | {names[variant]} | {float(row['frozen_threshold']):.6f} | {tar_ci} | "
                f"{pct(row['validation_FMR'], 3)} | {pct(row['validation_FMR_upper_95_one_sided'], 3)} | {float(row['validation_AUC']):.4f} |"
            )
    return "\n".join(lines)


def table4() -> str:
    rows = read_csv(ROOT / "research/outputs/survface_ablation_validation_v1/ablation_paired_TAR_contrasts.csv")
    lines = [
        "| Alpha target | Full 12 minus cosine + pair statistics, ΔTAR (95% CI) |",
        "|---:|---:|",
    ]
    for alpha in ("0.001", "0.005", "0.01", "0.02"):
        row = one(rows, alpha_target=alpha, contrast="full_12_minus_cosine_plus_pair_statistics")
        delta, low, high = (100 * float(row[key]) for key in ("delta_TAR", "delta_TAR_ci_low_95", "delta_TAR_ci_high_95"))
        lines.append(f"| {100 * float(alpha):.2f}% | {signed(delta, 3)} pp [{signed(low, 3)}, {signed(high, 3)}] |")
    return "\n".join(lines)


def numeric_claims() -> str:
    root = ROOT / "research/outputs/survface_holdout_adapter_split_v1"
    diagnostics = read_csv(root / "adapter_score_diagnostics.csv")
    paired = read_csv(root / "paired_delta/paired_delta.csv")
    adapter_rows = read_csv(root / "adapter/metric_adapter_metrics.csv")
    lfw_baselines = read_csv(root / "baselines/main_experiment/test_metrics.csv")
    lines = [
        "### Additional numeric claims reported in the text",
        "",
        "| Claim | Reproduced value | Source |",
        "|---|---:|---|",
    ]
    for dataset, label in (("main_experiment", "LFW"), ("xqlfw_experiment", "XQLFW"), ("survface_experiment", "QMUL-SurvFace")):
        row = one(diagnostics, target_dataset=dataset)
        lines.append(f"| {label} AUC, cosine → adapter | {float(row['cosine_AUC']):.4f} → {float(row['adapter_AUC']):.4f} | `adapter_score_diagnostics.csv` |")

    for condition, label in (("clean", "LFW clean"), ("low_resolution_32px_area-linear", "LFW synthetic 32-pixel")):
        baseline = one(lfw_baselines, strategy="global", alpha="0.01", condition=condition, evaluation_mode="end_to_end")
        adapter = one(adapter_rows, method="metric_adapter", target_dataset="main_experiment", condition=condition, evaluation_mode="end_to_end", alpha="0.01")
        lines.append(f"| {label} TAR, global → adapter | {pct(baseline['observed_TAR'])}% → {pct(adapter['observed_TAR'])}% | LFW baseline and adapter `test_metrics.csv` |")

    official_sf = read_csv(ROOT / "research/outputs/paper_comparability_audit_v1/survface_frozen_threshold_rates.csv")
    sf_global = one(official_sf, method="global")
    sf_adapter = one(official_sf, method="adapter")
    lines.append(
        "| SurvFace official-scorer FMR, global → adapter | "
        f"{sf_global['false_accepts']}/{sf_global['impostor_attempts_archive_rows_including_duplicate']} "
        f"({100*float(sf_global['FMR_archive_rows_including_duplicate']):.4f}%) → "
        f"{sf_adapter['false_accepts']}/{sf_adapter['impostor_attempts_archive_rows_including_duplicate']} "
        f"({100*float(sf_adapter['FMR_archive_rows_including_duplicate']):.4f}%) | `survface_frozen_threshold_rates.csv` |"
    )

    contrast = one(paired, target_dataset="survface_experiment", method_a="quality_conditioned", method_b="proposed_metric_adapter", metric="TAR")
    delta, low, high = (100 * float(contrast[key]) for key in ("delta", "ci_low", "ci_high"))
    lines.append(f"| SurvFace adapter − quality-conditioned ΔTAR (95% CI) | {signed(delta, 2)} pp [{signed(low, 2)}, {signed(high, 2)}] | `paired_delta.csv` |")
    return "\n".join(lines)


def main() -> None:
    artifacts = [
        "research/outputs/survface_holdout_adapter_split_v1/experiment_manifest.json",
        "research/outputs/survface_identity_validation_v1/validation_evaluation_manifest.json",
        "research/outputs/survface_ablation_validation_v1/ablation_evaluation_manifest.json",
        "research/outputs/paper_comparability_audit_v1/survface_frozen_threshold_rates.csv",
    ]
    sections = [
        "# Reproduced Manuscript Tables — v0.9",
        "",
        "Generated from saved experiment CSV/JSON outputs; this utility does not rerun model inference, fit models, or choose thresholds.",
        "",
        "## Table 1 — Primary benchmark results",
        "",
        table1(),
        "",
        "SurvFace FMR in this table uses all 5,320 released archive rows, including the repeated impostor pair. The paired FMR interval uses 5,319 unique impostor pairs, matching the saved paired-comparison artifact.",
        "",
        "## Table 2 — First internal validation cohort",
        "",
        table2(),
        "",
        "## Table 3 — Second-cohort feature ablation",
        "",
        table3(),
        "",
        "## Table 4 — Primary paired ablation contrast",
        "",
        table4(),
        "",
        "## Supporting numeric claims",
        "",
        numeric_claims(),
        "",
        "## Source manifests",
        "",
        *[f"- `{path}`" for path in artifacts],
        "",
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUT_DIR / "REPRODUCED_TABLES.md"
    output.write_text("\n".join(sections), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
