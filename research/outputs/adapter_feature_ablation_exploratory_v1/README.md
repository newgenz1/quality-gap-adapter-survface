# Exploratory feature ablation for the 12-feature adapter

This report compares fixed feature groups for the current frozen-backbone 1:1 adapter. It fits on 600 SurvFace training identities, calibrates on a disjoint 600 identities at development FMR target 0.50%, and evaluates on 600 additional identity-disjoint SurvFace training identities.

**Interpretation limit:** the full-adapter and global-baseline results on this validation cohort had already been inspected before this feature ablation was planned. Treat all ablation results as exploratory. They are not independent confirmation and must not be used to select a final feature set while claiming the same cohort is untouched.

All model variants use the same fitting identities, calibration identities, logistic regression settings, and threshold-selection rule. Validation thresholds are frozen; no validation recalibration is performed. Confidence intervals use paired identity-cluster bootstrap with frozen models and thresholds. The contrast intervals are unadjusted for multiple comparisons.

Full-model probability reproduction error versus the saved 12-feature adapter: `0`.

## Validation results

| Variant | Features | Threshold | Calibration FMR | TAR (95% CI) | FMR | One-sided 95% FMR upper | AUC | False accepts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global_cosine | 1 | 0.592734 | 0.480% | 7.133% [5.735%, 8.581%] | 0.420% | 0.704% | 0.7364 | 21 |
| cosine_only | 1 | 0.893729 | 0.480% | 7.133% [5.735%, 8.581%] | 0.420% | 0.704% | 0.7364 | 21 |
| cosine_plus_pair_statistics | 7 | 0.901151 | 0.500% | 7.667% [6.224%, 9.182%] | 0.500% | 0.812% | 0.7363 | 25 |
| cosine_plus_quality | 4 | 0.888819 | 0.500% | 8.333% [6.792%, 9.902%] | 0.420% | 0.706% | 0.7394 | 21 |
| cosine_pair_quality_no_interactions | 10 | 0.905779 | 0.500% | 7.733% [6.225%, 9.296%] | 0.440% | 0.739% | 0.7392 | 22 |
| full_12 | 12 | 0.902681 | 0.500% | 8.067% [6.540%, 9.675%] | 0.400% | 0.686% | 0.7395 | 20 |

TAR/FMR values are empirical validation estimates at thresholds selected on the calibration identities. The listed upper bound is a one-sided 95% identity-cluster bootstrap percentile bound.

## Paired TAR contrasts (percentage points)

| Contrast | Difference | 95% CI |
|---|---:|---:|
| full_12_minus_cosine_only | +0.933 | [+0.328, +1.593] |
| full_12_minus_cosine_plus_pair_statistics | +0.400 | [-0.204, +1.031] |
| cosine_plus_quality_minus_cosine_only | +1.200 | [+0.535, +1.888] |
| no_interactions_minus_cosine_plus_pair_statistics | +0.067 | [-0.529, +0.644] |
| full_12_minus_no_interactions | +0.333 | [-0.002, +0.742] |

The primary descriptive contrast is `full_12_minus_cosine_plus_pair_statistics`; it estimates the incremental value of the image-quality measurements and their interactions over cosine similarity and pair statistics. A positive result on this cohort is not, by itself, proof of a general quality-feature benefit.

See `protocol_lock.json` for the pre-analysis variant list, thresholds, seeds, and input hashes; see `ablation_results.json` and the CSV files for machine-readable outputs.
