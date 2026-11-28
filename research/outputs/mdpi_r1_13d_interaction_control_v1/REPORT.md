# 13-D no-blur-interaction control

This is a post-hoc exploratory analysis. Every evaluation cohort and prior model outcome had already been inspected; it is not confirmatory evidence.
Thresholds were selected using the same 600-identity SurvFace calibration partition for each system, with both empirical FMR and the one-sided 95% identity-cluster bootstrap upper bound constrained to the target.

## internal_validation_1

- 1.00% target, 12D_pair_mean: threshold 0.886256; TAR 10.27% (154/1500), FMR 0.740% (37/5000), one-sided 95% upper FMR 1.145%, AUC 0.7336.
- 1.00% target, 13D_no_blur_interactions: threshold 0.897692; TAR 14.47% (217/1500), FMR 0.600% (30/5000), one-sided 95% upper FMR 0.945%, AUC 0.7836.
- 1.00% target, 15D_with_gaps: threshold 0.897384; TAR 14.53% (218/1500), FMR 0.560% (28/5000), one-sided 95% upper FMR 0.886%, AUC 0.7836.
- 1.00% target, 13D_no_blur_interactions_minus_12D_pair_mean: ΔTAR +4.20 pp (95% CI [+2.93, +5.53] pp).
- 1.00% target, 15D_with_gaps_minus_13D_no_blur_interactions: ΔTAR +0.07 pp (95% CI [-0.34, +0.52] pp).
- 1.00% target, 15D_with_gaps_minus_12D_pair_mean: ΔTAR +4.27 pp (95% CI [+2.98, +5.59] pp).
- 0.50% target, 12D_pair_mean: threshold 0.919998; TAR 6.00% (90/1500), FMR 0.260% (13/5000), one-sided 95% upper FMR 0.485%, AUC 0.7336.
- 0.50% target, 13D_no_blur_interactions: threshold 0.929840; TAR 9.40% (141/1500), FMR 0.180% (9/5000), one-sided 95% upper FMR 0.370%, AUC 0.7836.
- 0.50% target, 15D_with_gaps: threshold 0.918937; TAR 11.07% (166/1500), FMR 0.260% (13/5000), one-sided 95% upper FMR 0.491%, AUC 0.7836.
- 0.50% target, 13D_no_blur_interactions_minus_12D_pair_mean: ΔTAR +3.40 pp (95% CI [+2.29, +4.53] pp).
- 0.50% target, 15D_with_gaps_minus_13D_no_blur_interactions: ΔTAR +1.67 pp (95% CI [+1.05, +2.31] pp).
- 0.50% target, 15D_with_gaps_minus_12D_pair_mean: ΔTAR +5.07 pp (95% CI [+3.80, +6.38] pp).

## internal_replication_2

- 1.00% target, 12D_pair_mean: threshold 0.886256; TAR 10.80% (162/1500), FMR 0.620% (31/5000), one-sided 95% upper FMR 0.971%, AUC 0.7454.
- 1.00% target, 13D_no_blur_interactions: threshold 0.897692; TAR 14.47% (217/1500), FMR 0.420% (21/5000), one-sided 95% upper FMR 0.710%, AUC 0.7919.
- 1.00% target, 15D_with_gaps: threshold 0.897384; TAR 14.53% (218/1500), FMR 0.440% (22/5000), one-sided 95% upper FMR 0.719%, AUC 0.7922.
- 1.00% target, 13D_no_blur_interactions_minus_12D_pair_mean: ΔTAR +3.67 pp (95% CI [+2.50, +4.86] pp).
- 1.00% target, 15D_with_gaps_minus_13D_no_blur_interactions: ΔTAR +0.07 pp (95% CI [-0.21, +0.34] pp).
- 1.00% target, 15D_with_gaps_minus_12D_pair_mean: ΔTAR +3.73 pp (95% CI [+2.55, +4.94] pp).
- 0.50% target, 12D_pair_mean: threshold 0.919998; TAR 7.00% (105/1500), FMR 0.160% (8/5000), one-sided 95% upper FMR 0.341%, AUC 0.7454.
- 0.50% target, 13D_no_blur_interactions: threshold 0.929840; TAR 10.13% (152/1500), FMR 0.180% (9/5000), one-sided 95% upper FMR 0.375%, AUC 0.7919.
- 0.50% target, 15D_with_gaps: threshold 0.918937; TAR 11.80% (177/1500), FMR 0.240% (12/5000), one-sided 95% upper FMR 0.471%, AUC 0.7922.
- 0.50% target, 13D_no_blur_interactions_minus_12D_pair_mean: ΔTAR +3.13 pp (95% CI [+2.11, +4.20] pp).
- 0.50% target, 15D_with_gaps_minus_13D_no_blur_interactions: ΔTAR +1.67 pp (95% CI [+1.03, +2.36] pp).
- 0.50% target, 15D_with_gaps_minus_12D_pair_mean: ΔTAR +4.80 pp (95% CI [+3.66, +6.01] pp).

## 519_identity_holdout

- 1.00% target, 12D_pair_mean: threshold 0.886256; TAR 11.67% (175/1500), FMR 0.720% (36/5000), one-sided 95% upper FMR 1.127%, AUC 0.7461.
- 1.00% target, 13D_no_blur_interactions: threshold 0.897692; TAR 16.53% (248/1500), FMR 0.420% (21/5000), one-sided 95% upper FMR 0.726%, AUC 0.7916.
- 1.00% target, 15D_with_gaps: threshold 0.897384; TAR 16.53% (248/1500), FMR 0.380% (19/5000), one-sided 95% upper FMR 0.678%, AUC 0.7922.
- 1.00% target, 13D_no_blur_interactions_minus_12D_pair_mean: ΔTAR +4.87 pp (95% CI [+3.47, +6.28] pp).
- 1.00% target, 15D_with_gaps_minus_13D_no_blur_interactions: ΔTAR +0.00 pp (95% CI [-0.47, +0.52] pp).
- 1.00% target, 15D_with_gaps_minus_12D_pair_mean: ΔTAR +4.87 pp (95% CI [+3.41, +6.39] pp).
- 0.50% target, 12D_pair_mean: threshold 0.919998; TAR 7.27% (109/1500), FMR 0.180% (9/5000), one-sided 95% upper FMR 0.383%, AUC 0.7461.
- 0.50% target, 13D_no_blur_interactions: threshold 0.929840; TAR 11.07% (166/1500), FMR 0.120% (6/5000), one-sided 95% upper FMR 0.300%, AUC 0.7916.
- 0.50% target, 15D_with_gaps: threshold 0.918937; TAR 12.67% (190/1500), FMR 0.180% (9/5000), one-sided 95% upper FMR 0.391%, AUC 0.7922.
- 0.50% target, 13D_no_blur_interactions_minus_12D_pair_mean: ΔTAR +3.80 pp (95% CI [+2.65, +4.98] pp).
- 0.50% target, 15D_with_gaps_minus_13D_no_blur_interactions: ΔTAR +1.60 pp (95% CI [+1.00, +2.27] pp).
- 0.50% target, 15D_with_gaps_minus_12D_pair_mean: ΔTAR +5.40 pp (95% CI [+4.11, +6.71] pp).

## official_survface_test_retrospective

- 1.00% target, 12D_pair_mean: threshold 0.886256; TAR 9.66% (514/5320), FMR 0.639% (34/5319), one-sided 95% upper FMR 0.980%, AUC 0.7448.
- 1.00% target, 13D_no_blur_interactions: threshold 0.897692; TAR 13.50% (718/5320), FMR 0.526% (28/5319), one-sided 95% upper FMR 0.846%, AUC 0.7862.
- 1.00% target, 15D_with_gaps: threshold 0.897384; TAR 13.36% (711/5320), FMR 0.564% (30/5319), one-sided 95% upper FMR 0.893%, AUC 0.7868.
- 1.00% target, 13D_no_blur_interactions_minus_12D_pair_mean: ΔTAR +3.83 pp (95% CI [+3.20, +4.52] pp).
- 1.00% target, 15D_with_gaps_minus_13D_no_blur_interactions: ΔTAR -0.13 pp (95% CI [-0.36, +0.08] pp).
- 1.00% target, 15D_with_gaps_minus_12D_pair_mean: ΔTAR +3.70 pp (95% CI [+3.06, +4.38] pp).
- 0.50% target, 12D_pair_mean: threshold 0.919998; TAR 5.38% (286/5320), FMR 0.226% (12/5319), one-sided 95% upper FMR 0.436%, AUC 0.7448.
- 0.50% target, 13D_no_blur_interactions: threshold 0.929840; TAR 8.82% (469/5320), FMR 0.282% (15/5319), one-sided 95% upper FMR 0.512%, AUC 0.7862.
- 0.50% target, 15D_with_gaps: threshold 0.918937; TAR 10.32% (549/5320), FMR 0.395% (21/5319), one-sided 95% upper FMR 0.669%, AUC 0.7868.
- 0.50% target, 13D_no_blur_interactions_minus_12D_pair_mean: ΔTAR +3.44 pp (95% CI [+2.88, +3.99] pp).
- 0.50% target, 15D_with_gaps_minus_13D_no_blur_interactions: ΔTAR +1.50 pp (95% CI [+1.18, +1.86] pp).
- 0.50% target, 15D_with_gaps_minus_12D_pair_mean: ΔTAR +4.94 pp (95% CI [+4.31, +5.59] pp).
