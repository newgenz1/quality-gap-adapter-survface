# SurvFace internal replication: feature ablation results

This analysis uses a newly reserved identity-disjoint cohort from the existing SurvFace training set. It remains within the current 1:1 study and adds no dataset benchmark.

**Selection-history caveat:** the primary contrast was chosen after earlier exploratory ablation results were seen. The new cohort, pair list, threshold table, and analysis plan were locked before feature extraction and scoring; this is a prospective internal replication of that contrast, not a study-wide preregistration or external validation.

## Primary result at 1.0% source-calibration FMR target

Primary contrast: `full_12_minus_cosine_plus_pair_statistics`. Δ TAR = +0.867% (paired identity-cluster 95% CI [+0.131%, +1.663%]).
Full adapter TAR = 14.067% (95% CI [12.096%, 15.985%]); FMR = 1.320% (one-sided 95% upper bound 1.843%).
The 1% FMR limit: point estimate above; one-sided upper bound above.

## Existing candidate at 0.5% source-calibration FMR target

Full adapter TAR = 8.533%; FMR = 0.460%; one-sided 95% FMR upper bound = 0.762%. The 1% FMR limit by point estimate is at or below; the one-sided upper bound is at or below.

## All frozen operating points

| Alpha | Variant | TAR | 95% CI | FMR | FMR upper 95% | AUC |
|---:|---|---:|---:|---:|---:|---:|
| 0.1% | global_cosine | 2.933% | [1.985%, 3.961%] | 0.080% | 0.208% | 0.7463 |
| 0.1% | cosine_only | 2.800% | [1.872%, 3.796%] | 0.060% | 0.178% | 0.7463 |
| 0.1% | cosine_plus_pair_statistics | 3.067% | [2.103%, 4.117%] | 0.080% | 0.208% | 0.7465 |
| 0.1% | cosine_plus_quality | 3.533% | [2.481%, 4.672%] | 0.120% | 0.286% | 0.7476 |
| 0.1% | cosine_pair_quality_no_interactions | 3.533% | [2.483%, 4.650%] | 0.120% | 0.286% | 0.7476 |
| 0.1% | full_12 | 2.933% | [1.956%, 3.971%] | 0.060% | 0.178% | 0.7482 |
| 0.5% | global_cosine | 7.200% | [5.735%, 8.675%] | 0.480% | 0.800% | 0.7463 |
| 0.5% | cosine_only | 7.200% | [5.735%, 8.675%] | 0.480% | 0.800% | 0.7463 |
| 0.5% | cosine_plus_pair_statistics | 8.133% | [6.569%, 9.648%] | 0.540% | 0.883% | 0.7465 |
| 0.5% | cosine_plus_quality | 8.333% | [6.745%, 9.918%] | 0.520% | 0.846% | 0.7476 |
| 0.5% | cosine_pair_quality_no_interactions | 7.933% | [6.384%, 9.454%] | 0.440% | 0.745% | 0.7476 |
| 0.5% | full_12 | 8.533% | [6.963%, 10.114%] | 0.460% | 0.762% | 0.7482 |
| 1.0% | global_cosine | 13.200% | [11.268%, 15.023%] | 1.420% | 1.967% | 0.7463 |
| 1.0% | cosine_only | 13.200% | [11.268%, 15.023%] | 1.420% | 1.967% | 0.7463 |
| 1.0% | cosine_plus_pair_statistics | 13.200% | [11.272%, 15.059%] | 1.400% | 1.940% | 0.7465 |
| 1.0% | cosine_plus_quality | 13.600% | [11.685%, 15.461%] | 1.360% | 1.881% | 0.7476 |
| 1.0% | cosine_pair_quality_no_interactions | 14.000% | [12.033%, 15.887%] | 1.400% | 1.918% | 0.7476 |
| 1.0% | full_12 | 14.067% | [12.096%, 15.985%] | 1.320% | 1.843% | 0.7482 |
| 2.0% | global_cosine | 18.667% | [16.502%, 20.765%] | 2.480% | 3.200% | 0.7463 |
| 2.0% | cosine_only | 18.667% | [16.502%, 20.765%] | 2.480% | 3.200% | 0.7463 |
| 2.0% | cosine_plus_pair_statistics | 18.667% | [16.501%, 20.809%] | 2.420% | 3.127% | 0.7465 |
| 2.0% | cosine_plus_quality | 18.533% | [16.402%, 20.659%] | 2.340% | 3.038% | 0.7476 |
| 2.0% | cosine_pair_quality_no_interactions | 18.800% | [16.564%, 20.934%] | 2.380% | 3.085% | 0.7476 |
| 2.0% | full_12 | 19.267% | [17.006%, 21.458%] | 2.360% | 3.053% | 0.7482 |

## Paired contrasts

| Alpha | Contrast | Δ TAR | Paired 95% CI |
|---:|---|---:|---:|
| 0.1% | full_12_minus_global_cosine | +0.000% | [-0.482%, +0.471%] |
| 0.1% | full_12_minus_cosine_plus_pair_statistics | -0.133% | [-0.646%, +0.334%] |
| 0.1% | cosine_plus_quality_minus_cosine_only | +0.733% | [+0.324%, +1.237%] |
| 0.5% | full_12_minus_global_cosine | +1.333% | [+0.713%, +1.997%] |
| 0.5% | full_12_minus_cosine_plus_pair_statistics | +0.400% | [-0.203%, +1.025%] |
| 0.5% | cosine_plus_quality_minus_cosine_only | +1.133% | [+0.489%, +1.789%] |
| 1.0% | full_12_minus_global_cosine | +0.867% | [+0.069%, +1.672%] |
| 1.0% | full_12_minus_cosine_plus_pair_statistics | +0.867% | [+0.131%, +1.663%] |
| 1.0% | cosine_plus_quality_minus_cosine_only | +0.400% | [-0.402%, +1.195%] |
| 2.0% | full_12_minus_global_cosine | +0.600% | [-0.132%, +1.332%] |
| 2.0% | full_12_minus_cosine_plus_pair_statistics | +0.600% | [-0.069%, +1.293%] |
| 2.0% | cosine_plus_quality_minus_cosine_only | -0.133% | [-0.872%, +0.603%] |

All thresholds came from the existing SurvFace calibration identities. Failed genuine attempts count as non-accepts for TAR; failed impostor attempts are excluded from FMR and reported. There were no processing failures in this cohort.
The confidence intervals condition on the fitted models and frozen thresholds. Secondary contrasts are unadjusted and exploratory. See `protocol_lock.json` and `ablation_evaluation_manifest.json` for the full protocol, hashes, and result record.
