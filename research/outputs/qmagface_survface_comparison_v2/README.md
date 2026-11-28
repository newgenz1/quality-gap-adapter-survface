# Conservative-threshold QMagFace comparison, version 2

This additive internal validation uses all 519 identities that remained unused in the earlier project identity, image, and pair manifests. It contains 1,725 images and 6,500 pairs (1,500 genuine; 5,000 impostor). The cohort is now scored and analyzed.

All system thresholds were selected only from the existing 600-identity calibration partition and were frozen before scoring this cohort. Selection maximized calibration TAR while requiring both empirical FMR and its one-sided 95% identity-cluster bootstrap upper bound to meet the target.

The 1:1 task, existing title, and primary method remain unchanged. The quality-gap adapter improves TAR over the same-backbone pair-mean adapter at both evaluated operating points, with the primary 1.00% target difference at +4.87 percentage points (95% identity-cluster CI [+3.38, +6.35]). This remains post-selection validation within the SurvFace source, not external-site validation. See `RESULTS_SUMMARY.md` for interpretation and limits.
