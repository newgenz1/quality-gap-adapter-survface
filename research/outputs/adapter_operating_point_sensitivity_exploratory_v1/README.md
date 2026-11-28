# 1:1 adapter operating-point sensitivity (exploratory)

This analysis evaluates the existing adapter variants as forced-decision 1:1 face verification. Thresholds are selected on the existing SurvFace calibration identities and frozen before applying them to the existing identity-disjoint internal validation cohort.

**Interpretation limit:** the validation cohort and the 0.5% global/full-adapter result were inspected earlier. This is retrospective sensitivity evidence, not independent confirmation. It does not add a benchmark, change the thesis topic, or select a final feature variant.

The 1.0% target is the primary operating point in this sweep; 0.5% is the existing candidate point. The 0.1% and 2.0% rows are sensitivity points. FMR on the validation cohort may differ from the source calibration target; thresholds were not adjusted using validation outcomes.

## Fixed-threshold results

| Alpha target | Variant | Threshold | Calibration FMR | Validation TAR (95% CI) | Validation FMR (95% CI) | FMR upper 95% | AUC | FA / impostor trials |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.1% | global_cosine | 0.673327446 | 0.100% | 2.467% [1.650%, 3.327%] | 0.100% [0.000%, 0.308%] | 0.258% | 0.7364 | 5 / 5000 |
| 0.1% | cosine_only | 0.933066877 | 0.080% | 2.267% [1.467%, 3.106%] | 0.080% [0.000%, 0.261%] | 0.208% | 0.7364 | 4 / 5000 |
| 0.1% | cosine_plus_pair_statistics | 0.945044266 | 0.100% | 2.467% [1.653%, 3.311%] | 0.100% [0.000%, 0.308%] | 0.258% | 0.7363 | 5 / 5000 |
| 0.1% | cosine_plus_quality | 0.924851368 | 0.100% | 3.467% [2.479%, 4.463%] | 0.100% [0.000%, 0.302%] | 0.249% | 0.7394 | 5 / 5000 |
| 0.1% | cosine_pair_quality_no_interactions | 0.941008100 | 0.100% | 3.200% [2.261%, 4.164%] | 0.100% [0.000%, 0.302%] | 0.249% | 0.7392 | 5 / 5000 |
| 0.1% | full_12 | 0.946713400 | 0.080% | 2.733% [1.863%, 3.655%] | 0.060% [0.000%, 0.215%] | 0.177% | 0.7395 | 3 / 5000 |
| 0.5% | global_cosine | 0.592734337 | 0.480% | 7.133% [5.712%, 8.577%] | 0.420% [0.156%, 0.812%] | 0.725% | 0.7364 | 21 / 5000 |
| 0.5% | cosine_only | 0.893728511 | 0.480% | 7.133% [5.712%, 8.577%] | 0.420% [0.156%, 0.812%] | 0.725% | 0.7364 | 21 / 5000 |
| 0.5% | cosine_plus_pair_statistics | 0.901150754 | 0.500% | 7.667% [6.205%, 9.173%] | 0.500% [0.201%, 0.917%] | 0.830% | 0.7363 | 25 / 5000 |
| 0.5% | cosine_plus_quality | 0.888819459 | 0.500% | 8.333% [6.759%, 9.934%] | 0.420% [0.158%, 0.799%] | 0.723% | 0.7394 | 21 / 5000 |
| 0.5% | cosine_pair_quality_no_interactions | 0.905779364 | 0.500% | 7.733% [6.193%, 9.318%] | 0.440% [0.164%, 0.824%] | 0.746% | 0.7392 | 22 / 5000 |
| 0.5% | full_12 | 0.902681003 | 0.500% | 8.067% [6.501%, 9.671%] | 0.400% [0.141%, 0.780%] | 0.700% | 0.7395 | 20 / 5000 |
| 1.0% | global_cosine | 0.525594056 | 0.980% | 12.933% [11.059%, 14.810%] | 1.320% [0.796%, 1.998%] | 1.863% | 0.7364 | 66 / 5000 |
| 1.0% | cosine_only | 0.850694698 | 0.980% | 12.933% [11.059%, 14.810%] | 1.320% [0.796%, 1.998%] | 1.863% | 0.7364 | 66 / 5000 |
| 1.0% | cosine_plus_pair_statistics | 0.859870530 | 1.000% | 13.267% [11.327%, 15.306%] | 1.360% [0.823%, 2.044%] | 1.904% | 0.7363 | 68 / 5000 |
| 1.0% | cosine_plus_quality | 0.855132689 | 0.980% | 13.067% [11.234%, 14.884%] | 1.060% [0.609%, 1.640%] | 1.527% | 0.7394 | 53 / 5000 |
| 1.0% | cosine_pair_quality_no_interactions | 0.861911083 | 1.000% | 13.200% [11.373%, 15.067%] | 1.140% [0.654%, 1.744%] | 1.641% | 0.7392 | 57 / 5000 |
| 1.0% | full_12 | 0.859351550 | 1.000% | 12.867% [11.035%, 14.672%] | 1.140% [0.644%, 1.759%] | 1.641% | 0.7395 | 57 / 5000 |
| 2.0% | global_cosine | 0.480997920 | 2.000% | 18.600% [16.271%, 20.977%] | 2.340% [1.591%, 3.259%] | 3.097% | 0.7364 | 117 / 5000 |
| 2.0% | cosine_only | 0.814791215 | 2.000% | 18.600% [16.271%, 20.977%] | 2.340% [1.591%, 3.259%] | 3.097% | 0.7364 | 117 / 5000 |
| 2.0% | cosine_plus_pair_statistics | 0.821461659 | 1.980% | 18.600% [16.303%, 20.971%] | 2.360% [1.593%, 3.271%] | 3.104% | 0.7363 | 118 / 5000 |
| 2.0% | cosine_plus_quality | 0.815812264 | 1.980% | 18.533% [16.269%, 20.802%] | 2.340% [1.601%, 3.218%] | 3.084% | 0.7394 | 117 / 5000 |
| 2.0% | cosine_pair_quality_no_interactions | 0.822492177 | 2.000% | 18.600% [16.321%, 20.887%] | 2.340% [1.615%, 3.229%] | 3.070% | 0.7392 | 117 / 5000 |
| 2.0% | full_12 | 0.818321578 | 2.000% | 19.333% [17.048%, 21.685%] | 2.440% [1.690%, 3.341%] | 3.181% | 0.7395 | 122 / 5000 |

## Paired TAR contrasts

Positive values favor the first method in the contrast. Confidence intervals are paired by identity-cluster bootstrap, conditional on fitted models and frozen thresholds; intervals are unadjusted across comparisons.

| Alpha target | Contrast | Δ TAR | 95% CI |
|---:|---|---:|---:|
| 0.1% | full_12_minus_global_cosine | +0.267% | [+0.000%, +0.607%] |
| 0.1% | full_12_minus_cosine_plus_pair_statistics | +0.267% | [-0.066%, +0.672%] |
| 0.1% | cosine_plus_quality_minus_cosine_only | +1.200% | [+0.665%, +1.808%] |
| 0.5% | full_12_minus_global_cosine | +0.933% | [+0.335%, +1.604%] |
| 0.5% | full_12_minus_cosine_plus_pair_statistics | +0.400% | [-0.204%, +1.012%] |
| 0.5% | cosine_plus_quality_minus_cosine_only | +1.200% | [+0.528%, +1.907%] |
| 1.0% | full_12_minus_global_cosine | -0.067% | [-0.678%, +0.554%] |
| 1.0% | full_12_minus_cosine_plus_pair_statistics | -0.400% | [-1.091%, +0.275%] |
| 1.0% | cosine_plus_quality_minus_cosine_only | +0.133% | [-0.580%, +0.832%] |
| 2.0% | full_12_minus_global_cosine | +0.733% | [-0.070%, +1.543%] |
| 2.0% | full_12_minus_cosine_plus_pair_statistics | +0.733% | [-0.067%, +1.549%] |
| 2.0% | cosine_plus_quality_minus_cosine_only | -0.067% | [-0.998%, +0.852%] |

## Protocol notes

- Validation pair protocol: 1500 genuine and 5000 impostor attempts (6500 total). Processing failures, if any, are subsets of these attempts.
- Genuine processing failures remain in the TAR denominator and count as non-accepts. Failed impostor processing is excluded from the FMR denominator and reported in the lock file.
- Bootstrap: 5,000 identity-cluster replicates, seed 20261030; intervals condition on each fitted model and calibration threshold.
- Input hashes and the frozen selection rule are recorded in `protocol_lock.json`.
