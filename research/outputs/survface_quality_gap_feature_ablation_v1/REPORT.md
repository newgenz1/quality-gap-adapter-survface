# SurvFace quality-gap feature ablation

This retrospective exploratory analysis compares pair-mean quality features with individual blur, brightness, and contrast gaps, and with all three gaps together. Each model is fitted on the existing SurvFace fit identities, and thresholds are selected on the disjoint SurvFace development calibration identities at the 0.50% target. The evaluation outcomes were previously inspected; these ablations are not confirmatory.

See `frozen_thresholds.csv`, `ablation_metrics.csv`, `paired_TAR_contrasts.csv`, and `pair_predictions.csv`.

## first_gap_validation

- pair_mean: TAR 8.27%, FMR 0.54% (27/5000 false accepts), AUC 0.7336.
- pair_mean_plus_blur_gap: TAR 9.47%, FMR 0.52% (26/5000 false accepts), AUC 0.7486.
- pair_mean_plus_brightness_gap: TAR 11.73%, FMR 0.52% (26/5000 false accepts), AUC 0.7720.
- pair_mean_plus_contrast_gap: TAR 12.00%, FMR 0.78% (39/5000 false accepts), AUC 0.7490.
- pair_mean_plus_all_gaps: TAR 13.40%, FMR 0.48% (24/5000 false accepts), AUC 0.7836.
- pair_mean_plus_blur_gap_minus_pair_mean: ΔTAR +1.20 pp (95% CI [+0.34, +2.10] pp).
- pair_mean_plus_brightness_gap_minus_pair_mean: ΔTAR +3.47 pp (95% CI [+2.43, +4.52] pp).
- pair_mean_plus_contrast_gap_minus_pair_mean: ΔTAR +3.73 pp (95% CI [+2.70, +4.77] pp).
- pair_mean_plus_all_gaps_minus_pair_mean: ΔTAR +5.13 pp (95% CI [+3.84, +6.47] pp).

## second_gap_replication

- pair_mean: TAR 9.07%, FMR 0.36% (18/5000 false accepts), AUC 0.7454.
- pair_mean_plus_blur_gap: TAR 10.07%, FMR 0.36% (18/5000 false accepts), AUC 0.7537.
- pair_mean_plus_brightness_gap: TAR 12.80%, FMR 0.38% (19/5000 false accepts), AUC 0.7855.
- pair_mean_plus_contrast_gap: TAR 12.13%, FMR 0.52% (26/5000 false accepts), AUC 0.7560.
- pair_mean_plus_all_gaps: TAR 13.73%, FMR 0.34% (17/5000 false accepts), AUC 0.7922.
- pair_mean_plus_blur_gap_minus_pair_mean: ΔTAR +1.00 pp (95% CI [+0.14, +1.87] pp).
- pair_mean_plus_brightness_gap_minus_pair_mean: ΔTAR +3.73 pp (95% CI [+2.65, +4.83] pp).
- pair_mean_plus_contrast_gap_minus_pair_mean: ΔTAR +3.07 pp (95% CI [+2.09, +4.13] pp).
- pair_mean_plus_all_gaps_minus_pair_mean: ΔTAR +4.67 pp (95% CI [+3.39, +5.94] pp).

## official_survface_test

- pair_mean: TAR 7.61%, FMR 0.47% (25/5319 false accepts), AUC 0.7448.
- pair_mean_plus_blur_gap: TAR 8.70%, FMR 0.43% (23/5319 false accepts), AUC 0.7558.
- pair_mean_plus_brightness_gap: TAR 10.86%, FMR 0.41% (22/5319 false accepts), AUC 0.7770.
- pair_mean_plus_contrast_gap: TAR 11.02%, FMR 0.58% (31/5319 false accepts), AUC 0.7584.
- pair_mean_plus_all_gaps: TAR 12.52%, FMR 0.49% (26/5319 false accepts), AUC 0.7868.
- pair_mean_plus_blur_gap_minus_pair_mean: ΔTAR +1.09 pp (95% CI [+0.62, +1.56] pp).
- pair_mean_plus_brightness_gap_minus_pair_mean: ΔTAR +3.25 pp (95% CI [+2.70, +3.83] pp).
- pair_mean_plus_contrast_gap_minus_pair_mean: ΔTAR +3.40 pp (95% CI [+2.88, +3.95] pp).
- pair_mean_plus_all_gaps_minus_pair_mean: ΔTAR +4.91 pp (95% CI [+4.23, +5.59] pp).
