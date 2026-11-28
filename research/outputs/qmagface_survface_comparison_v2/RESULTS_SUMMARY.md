# Results summary: conservative-threshold SurvFace validation

## What was evaluated

This additive analysis keeps the existing 1:1 verification task, title, backbone, and adapter design. It evaluates all 519 SurvFace identities that remained unused in the project's identity, image, and pair manifests. The cohort contains 1,725 images and 6,500 frozen pairs (1,500 genuine and 5,000 impostor). No identity overlap with earlier manifests was found, and all 1,725 images and 6,500 pairs processed successfully.

Before producing any score for this cohort, a system-specific threshold was selected from the existing 600-identity calibration partition. Threshold selection maximized calibration TAR while requiring both the calibration FMR point estimate and its one-sided 95% identity-cluster bootstrap upper bound to meet the target. The thresholds and analysis plan were then frozen. The new cohort was scored once; its results were not used to tune thresholds.

## Main same-backbone comparison

The primary comparison is the buffalo_l quality-gap adapter against the buffalo_l pair-mean adapter. This keeps the recognition backbone fixed and measures the contribution of adding the pairwise quality-gap features under the evaluated protocol.

| Development FMR target | System | TAR | FMR | One-sided 95% FMR upper bound | AUC |
|---|---|---:|---:|---:|---:|
| 1.00% | Pair-mean adapter | 11.67% | 0.72% | 1.12% | 0.7461 |
| 1.00% | Quality-gap adapter | **16.53%** | **0.38%** | **0.68%** | **0.7922** |
| 0.50% | Pair-mean adapter | 7.27% | 0.18% | 0.39% | 0.7461 |
| 0.50% | Quality-gap adapter | **12.67%** | 0.18% | **0.38%** | **0.7922** |

At the 1.00% target, the paired TAR difference (quality-gap minus pair-mean) is **+4.87 percentage points**, with a 95% identity-cluster bootstrap CI of **[+3.38, +6.35] pp**. At the 0.50% target, the difference is **+5.40 pp**, CI **[+4.11, +6.72] pp**. The quality-gap adapter's validation FMR point estimate and one-sided 95% upper bound are both below 1% at the primary operating point. The pair-mean adapter's point estimate is below 1%, but its upper bound is 1.12%, so it does not meet the same upper-bound criterion on this cohort.

At the 0.50% target, both adapters have the same observed FMR point estimate (0.18%); the quality-gap adapter accepts more genuine pairs while its one-sided upper bound remains below 0.50%.

## Comparisons with other systems

At the 1.00% target, the quality-gap adapter has TAR 16.53%, compared with 10.13% for global buffalo_l cosine and 6.60% for QMagFace-iResNet50. The paired TAR difference against QMagFace is +9.93 pp (95% CI [+7.66, +12.27] pp). Treat this as a **system-level secondary comparison** because QMagFace uses a different recognition encoder and training data; it does not isolate the adapter feature contribution.

The quality-gap adapter also has a higher observed AUC than pair-mean (0.7922 vs. 0.7461). AUC is a secondary point estimate here; this analysis does not provide an AUC confidence interval.

## Interpretation and limits

- This is positive, identity-disjoint internal validation from the same QMUL-SurvFace source, using identities not present in prior project manifests.
- The feature family and candidate method were informed by earlier exploratory analyses. This is therefore post-selection validation, not a study-wide preregistered confirmation.
- It supports the usefulness of the three quality-gap inputs relative to the pair-mean adapter for this tested 1:1 protocol. It does not establish transfer to a different camera, site, or dataset.
- FMR and its bootstrap upper bound describe this sampled protocol; they are not a universal guarantee for future deployments.
- Earlier results and draft files were not overwritten. This analysis is stored as a separate versioned artifact.

## Files

- `head_to_head_metrics.csv`: TAR, FMR, AUC, and identity-cluster intervals for all systems.
- `paired_comparisons.csv`: paired TAR contrasts and 95% confidence intervals.
- `frozen_thresholds.csv`: calibration thresholds and the conservative threshold-selection evidence.
- `protocol_lock.json`, `threshold_robustness_lock.json`, `results_manifest.json`: protocol, threshold, and result integrity records.
- `REPORT.md`: concise analysis report.
