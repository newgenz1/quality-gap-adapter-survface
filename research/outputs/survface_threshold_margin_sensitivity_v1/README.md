# SurvFace threshold-margin sensitivity — v1

## Purpose and scope

This addendum evaluates the already-generated development thresholds at FMR targets of 1.00%, 0.50%, and 0.25% on the released QMUL-SurvFace verification test pairs. It does not refit the face-recognition backbone or adapter, and it does not select or refit a threshold using test labels. The experiment remains 1:1 face verification under the existing thesis scope.

This is a **retrospective sensitivity analysis**, not blind confirmation: benchmark outcomes were examined in earlier analyses, and the stricter target sweep was initiated after that review. Keep the existing 1.00% development-target result as the primary v1 result; this table is an additive operating-point analysis.

## Results

FMR and TAR are percentages. The test rates count the repeated impostor pair as an additional attempt, matching the released archive/scorer. Confidence intervals are 95% identity-cluster percentile bootstrap intervals over frozen scores and thresholds. The paired TAR interval is adapter minus global at the same development target.

| Development FMR target | Method | Frozen threshold | Test TAR (95% CI) | Test FMR (95% CI) | ΔTAR adapter − global (95% CI) |
|---:|---|---:|---:|---:|---:|
| 1.00% | Global cosine | 0.525594 | 12.50% (11.58–13.43) | 1.109% (0.652–1.673) | +0.282 pp (−0.094 to +0.671) |
| 1.00% | Quality-Aware Metric Adapter | 0.859352 | 12.78% (11.86–13.73) | 1.071% (0.620–1.629) | +0.282 pp (−0.094 to +0.671) |
| 0.50% | Global cosine | 0.592734 | 6.86% (6.16–7.57) | 0.432% (0.169–0.788) | +0.583 pp (+0.228 to +0.924) |
| 0.50% | Quality-Aware Metric Adapter | 0.902681 | 7.44% (6.73–8.17) | 0.451% (0.185–0.825) | +0.583 pp (+0.228 to +0.924) |
| 0.25% | Global cosine | 0.635287 | 3.95% (3.41–4.49) | 0.226% (0.039–0.507) | +0.771 pp (+0.485 to +1.067) |
| 0.25% | Quality-Aware Metric Adapter | 0.923671 | 4.72% (4.13–5.29) | 0.244% (0.057–0.519) | +0.771 pp (+0.485 to +1.067) |

## Interpretation

- The 1.00% development target does not keep test FMR at or below 1%: adapter test FMR is 1.071%.
- The 0.50% development target is a plausible **candidate operating point** for the stated ≤1% FMR goal in this retrospective evaluation: adapter test FMR is 0.451%, and the two-sided 95% identity-bootstrap interval is 0.185–0.825%. Adapter TAR is 7.44%, lower than 12.78% at the 1.00% target.
- The 0.25% target reduces adapter FMR further to 0.244%, but TAR falls to 4.72%.
- At 0.50% and 0.25% development targets, the paired TAR difference favors the adapter in these fixed-score results. This does not establish general superiority or provide a blind confirmation.
- The intervals are conditional on the fitted model and selected threshold. They do not include uncertainty from refitting the adapter or recalibrating the threshold.

## Recommended use

Do not replace the current primary result with whichever operating point looks best on this already-reviewed test set. If the intended operational policy is FMR ≤1%, carry 0.50% development FMR as a candidate margin into a predeclared, identity-disjoint validation protocol. Confirm it on a new untouched test cohort if available. If no new cohort is available, report these numbers as retrospective sensitivity results and state that confirmatory evidence is still needed.

## Reproduction

Run `research/threshold_margin_survface.py`. The script reads the development-only threshold sweep, frozen SurvFace scores, and the released pair list; it refuses to overwrite a non-empty output directory. Machine-readable results and input hashes are in `threshold_margin_results.csv` and `threshold_margin_manifest.json`.
