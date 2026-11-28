# Reproduced Manuscript Tables — v1.0

Generated from saved, versioned CSV artifacts. No inference, model fitting, or threshold selection is performed by this script.

## Table 1A — Primary benchmark TAR at the frozen 1.00% development-FMR target

| Benchmark | Global TAR | Earlier adapter TAR | Pair-mean TAR | Pair-mean + gaps TAR | ΔTAR vs. pair-mean (95% CI) |
|---|---:|---:|---:|---:|---:|
| LFW pooled | 43.13% | 44.23% | 54.27% | 51.43% | -2.83 pp [-4.03, -1.66] |
| XQLFW | 15.90% | 18.90% | 31.63% | 29.47% | -2.17 pp [-3.31, -0.95] |
| QMUL-SurvFace official | 12.50% | 12.78% | 12.97% | 17.20% | +4.23 pp [+3.50, +4.94] |

## Table 1B — Frozen-threshold FMR and AUC at the same operating point

| Benchmark | Global FMR | Earlier adapter FMR | Pair-mean FMR | Pair-mean + gaps FMR | AUC: global / earlier / pair-mean / gaps |
|---|---:|---:|---:|---:|---|
| LFW pooled | 0.00% | 0.00% | 0.00% | 0.00% | 0.9796 / 0.9778 / 0.9740 / 0.9552 |
| XQLFW | 0.00% | 0.00% | 0.00% | 0.07% | 0.9625 / 0.9513 / 0.9246 / 0.8738 |
| QMUL-SurvFace official | 1.11% | 1.07% | 0.96% | 0.77% | 0.7457 / 0.7460 / 0.7448 / 0.7868 |

## Table 2 — Frozen 0.50% candidate on disjoint SurvFace cohorts

| Cohort | Pair-mean TAR | Pair-mean + gaps TAR | ΔTAR (95% CI) | Gap FMR | One-sided 95% FMR upper bound |
|---|---:|---:|---:|---:|---:|
| Internal validation 1 | 8.27% | 13.40% | +5.13 pp [+3.82, +6.49] | 0.48% | 0.80% |
| Internal replication 2 | 9.07% | 13.73% | +4.67 pp [+3.45, +5.98] | 0.34% | 0.59% |
| Official SurvFace test (retrospective) | 7.61% | 12.52% | +4.91 pp [+4.25, +5.61] | 0.49% | 0.79% |

The official test row is retrospective and descriptive; the FMR rule was prospectively locked only for the internal identity cohorts.

## Table 3 — Individual quality-gap ablation at the frozen 0.50% target

| Variant | Replication TAR | Replication FMR | ΔTAR vs. pair-mean (95% CI) | Official TAR | Official FMR | Official ΔTAR (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Pair-mean only | 9.07% | 0.36% | — | 7.61% | 0.47% | — |
| + blur gap | 10.07% | 0.36% | +1.00 pp [+0.14, +1.87] | 8.70% | 0.43% | +1.09 pp [+0.62, +1.56] |
| + brightness gap | 12.80% | 0.38% | +3.73 pp [+2.65, +4.83] | 10.86% | 0.41% | +3.25 pp [+2.70, +3.83] |
| + contrast gap | 12.13% | 0.52% | +3.07 pp [+2.09, +4.13] | 11.02% | 0.58% | +3.40 pp [+2.88, +3.95] |
| + all three gaps | 13.73% | 0.34% | +4.67 pp [+3.39, +5.94] | 12.52% | 0.49% | +4.91 pp [+4.23, +5.59] |

Table 3 confidence intervals use the exploratory ablation run's bootstrap seed; the primary cohort tables use their locked evaluation seeds.

## Table 4 — Official SurvFace camera strata at the frozen 1.00% target

| Pair stratum | Pair-mean TAR | Pair-mean + gaps TAR | ΔTAR (95% CI) | Gap FMR | Gap one-sided 95% FMR upper bound |
|---|---:|---:|---:|---:|---:|
| Same camera | 25.36% | 35.10% | +9.74 pp [+7.86, +11.65] | 0.64% | 1.23% |
| Cross camera | 8.80% | 11.29% | +2.48 pp [+1.77, +3.22] | 0.87% | 1.40% |

The 171 pairs with missing or unknown camera tags are excluded from the same-camera and cross-camera rows.

## Source artifacts

- `research/outputs/frozen_quality_gap_operating_points_v1/benchmark_metrics.csv`
- `research/outputs/frozen_quality_gap_operating_points_v1/paired_TAR_contrasts.csv`
- `research/outputs/survface_symmetric_quality_gap_validation_v1/validation_metrics.csv`
- `research/outputs/survface_symmetric_quality_gap_validation_v1/paired_contrasts.csv`
- `research/outputs/survface_symmetric_quality_gap_replication_v1/replication_metrics.csv`
- `research/outputs/survface_symmetric_quality_gap_replication_v1/paired_TAR_contrasts.csv`
- `research/outputs/survface_quality_gap_feature_ablation_v1/ablation_metrics.csv`
- `research/outputs/survface_quality_gap_feature_ablation_v1/paired_TAR_contrasts.csv`
- `research/outputs/survface_official_quality_gap_camera_audit_v1/camera_stratified_metrics.csv`
- `research/outputs/survface_official_quality_gap_camera_audit_v1/camera_stratified_TAR_contrasts.csv`
