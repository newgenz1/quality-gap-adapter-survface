# Original Quality-Aware Metric Adapter: Frozen-Cohort Confirmation

## Protocol

This run evaluated the original, frozen 12-feature Quality-Aware Metric Adapter against global cosine similarity on 600 previously unused SurvFace identities. The cohort contains 1,500 genuine and 5,000 impostor 1:1 pairs. Pair selection used identity and image metadata only. It was disjoint from adapter fitting, threshold calibration, the official test set, and all four earlier internal cohorts listed in `protocol_lock.json`.

Both thresholds were fixed before feature extraction using the existing development-set sweep at a 0.50% development-FMR target: global cosine 0.592734336853 and adapter 0.902681002966. No model fitting or threshold selection used this cohort. The predeclared adapter operating-point criterion was point FMR at most 1%, one-sided 95% identity-cluster-bootstrap FMR upper bound at most 1%, and a positive lower bound for the paired two-sided 95% TAR-difference interval. The bootstrap used 5,000 replicates and seed 20261230.

## Results

| Method | TAR (95% CI) | FMR | One-sided 95% FMR upper bound | FMR criterion |
|---|---:|---:|---:|---|
| Global cosine | 8.13% (6.62–9.78%) | 0.28% (14/5,000) | 0.511% | Pass |
| Quality-Aware Metric Adapter | 9.67% (7.89–11.53%) | 0.22% (11/5,000) | 0.424% | Pass |

The adapter-minus-global TAR difference was **+1.53 percentage points**, with paired identity-cluster-bootstrap 95% CI **[+0.75, +2.44] pp**. The lower bound is above zero, so the predeclared incremental-TAR criterion passed on this cohort. All 1,971 unique image features were successfully processed; no genuine or impostor pair was lost to processing failure.

## Interpretation and limits

This is positive evidence that the frozen adapter improves TAR at the frozen operating point while meeting the stated FMR criterion on this newly selected identity cohort. It is an internal confirmation from the SurvFace training source, not an external camera/site validation. Although this cohort was selected without reading its scores and the method and thresholds were frozen before scoring it, the broader project method-selection process remains retrospective. Treat the result as supporting evidence for the existing 1:1 thesis method, not as a replacement for the official benchmark result or proof of deployment performance.

The protocol, feature manifests, score manifest, metrics, paired comparison, and evaluation manifest are stored alongside this report. The thesis manuscript and prior result files were not changed.
