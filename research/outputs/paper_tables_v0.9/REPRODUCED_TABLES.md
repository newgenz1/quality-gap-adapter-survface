# Reproduced Manuscript Tables — v0.9

Generated from saved experiment CSV/JSON outputs; this utility does not rerun model inference, fit models, or choose thresholds.

## Table 1 — Primary benchmark results

| Test benchmark | Global cosine TAR | Quality-conditioned TAR | Proposed adapter TAR | ΔTAR vs. global (95% CI) | Observed FMR (global → adapter) |
|---|---:|---:|---:|---:|---:|
| LFW (pooled clean + synthetic 32-pixel low-resolution) | 43.13% | 43.17% | **44.23%** | **+1.10 pp [+0.57, +1.60]** | 0.00% → 0.00% |
| XQLFW (supplied cross-quality pairs) | 15.90% | 15.73% | **18.90%** | **+3.00 pp [+2.29, +3.69]** | 0.00% → 0.00% |
| QMUL-SurvFace | 12.50% | 12.14% | **12.78%** | **+0.28 pp [-0.10, +0.67]** | 1.11% → 1.07% |

SurvFace FMR in this table uses all 5,320 released archive rows, including the repeated impostor pair. The paired FMR interval uses 5,319 unique impostor pairs, matching the saved paired-comparison artifact.

## Table 2 — First internal validation cohort

| Method | Frozen threshold | TAR (95% CI) | FMR | One-sided 95% FMR upper bound | False accepts | Passes FMR rule |
|---|---:|---:|---:|---:|---:|---|
| Global cosine | 0.592734 | 7.13% (5.75–8.55) | 0.42% | 0.72% | 21/5000 | Yes |
| Quality-Aware Metric Adapter | 0.902681 | 8.07% (6.54–9.64) | 0.40% | 0.69% | 20/5000 | Yes |

Paired adapter-minus-global ΔTAR: +0.93 pp (95% CI [+0.33, +1.61]).

## Table 3 — Second-cohort feature ablation

| Alpha target | Variant | Threshold | TAR (95% CI) | FMR | FMR upper 95% | AUC |
|---:|---|---:|---:|---:|---:|---:|
| 0.50% | Global cosine | 0.592734 | 7.200 [5.735, 8.675] | 0.480 | 0.800 | 0.7463 |
| 0.50% | Cosine only | 0.893729 | 7.200 [5.735, 8.675] | 0.480 | 0.800 | 0.7463 |
| 0.50% | Cosine + pair statistics | 0.901151 | 8.133 [6.569, 9.648] | 0.540 | 0.883 | 0.7465 |
| 0.50% | Cosine + quality | 0.888819 | 8.333 [6.745, 9.918] | 0.520 | 0.846 | 0.7476 |
| 0.50% | Pair + quality, no interactions | 0.905779 | 7.933 [6.384, 9.454] | 0.440 | 0.745 | 0.7476 |
| 0.50% | Full 12-feature adapter | 0.902681 | 8.533 [6.963, 10.114] | 0.460 | 0.762 | 0.7482 |
| 1.00% | Global cosine | 0.525594 | 13.200 [11.268, 15.023] | 1.420 | 1.967 | 0.7463 |
| 1.00% | Cosine only | 0.850695 | 13.200 [11.268, 15.023] | 1.420 | 1.967 | 0.7463 |
| 1.00% | Cosine + pair statistics | 0.859871 | 13.200 [11.272, 15.059] | 1.400 | 1.940 | 0.7465 |
| 1.00% | Cosine + quality | 0.855133 | 13.600 [11.685, 15.461] | 1.360 | 1.881 | 0.7476 |
| 1.00% | Pair + quality, no interactions | 0.861911 | 14.000 [12.033, 15.887] | 1.400 | 1.918 | 0.7476 |
| 1.00% | Full 12-feature adapter | 0.859352 | 14.067 [12.096, 15.985] | 1.320 | 1.843 | 0.7482 |

## Table 4 — Primary paired ablation contrast

| Alpha target | Full 12 minus cosine + pair statistics, ΔTAR (95% CI) |
|---:|---:|
| 0.10% | -0.133 pp [-0.646, +0.334] |
| 0.50% | +0.400 pp [-0.203, +1.025] |
| 1.00% | +0.867 pp [+0.131, +1.663] |
| 2.00% | +0.600 pp [-0.069, +1.293] |

## Supporting numeric claims

### Additional numeric claims reported in the text

| Claim | Reproduced value | Source |
|---|---:|---|
| LFW AUC, cosine → adapter | 0.9796 → 0.9778 | `adapter_score_diagnostics.csv` |
| XQLFW AUC, cosine → adapter | 0.9625 → 0.9513 | `adapter_score_diagnostics.csv` |
| QMUL-SurvFace AUC, cosine → adapter | 0.7457 → 0.7460 | `adapter_score_diagnostics.csv` |
| LFW clean TAR, global → adapter | 84.67% → 85.87% | LFW baseline and adapter `test_metrics.csv` |
| LFW synthetic 32-pixel TAR, global → adapter | 1.60% → 2.60% | LFW baseline and adapter `test_metrics.csv` |
| SurvFace official-scorer FMR, global → adapter | 59/5320 (1.1090%) → 57/5320 (1.0714%) | `survface_frozen_threshold_rates.csv` |
| SurvFace adapter − quality-conditioned ΔTAR (95% CI) | +0.64 pp [+0.24, +1.04] | `paired_delta.csv` |

## Source manifests

- `research/outputs/survface_holdout_adapter_split_v1/experiment_manifest.json`
- `research/outputs/survface_identity_validation_v1/validation_evaluation_manifest.json`
- `research/outputs/survface_ablation_validation_v1/ablation_evaluation_manifest.json`
- `research/outputs/paper_comparability_audit_v1/survface_frozen_threshold_rates.csv`
