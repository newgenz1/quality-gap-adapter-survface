# Symmetric feature-group ablation — exploratory results

All variants use the frozen buffalo_l backbone, the same pair lists, the same 600 fit identities, and the same disjoint 600 identity calibration partition. Each learned variant has its own threshold selected at the 0.50% development-FMR target; thresholds were frozen before evaluation files were parsed.

The sequence is cosine plus embedding-pair statistics, then symmetric quality means, then pair-mean blur interactions, then the three absolute quality gaps. All evaluated cohorts and full-model results were inspected previously, so these results are retrospective exploratory evidence, not independent confirmation. The bootstrap intervals are unadjusted for multiple contrasts.

See `protocol_lock.json` and `frozen_thresholds.csv` for the frozen design and thresholds; `group_ablation_metrics.csv` for operating-point metrics; `paired_group_contrasts.csv` for paired TAR differences; and `pair_predictions.csv` for per-pair outputs.

## internal_validation_1

- cosine_plus_embedding_statistics: TAR 8.13% (95% CI 6.67%–9.65%), FMR 0.68% (one-sided 95% upper bound 1.06%), AUC 0.7264.
- plus_quality_means: TAR 8.40% (95% CI 6.96%–9.97%), FMR 0.62% (one-sided 95% upper bound 0.98%), AUC 0.7335.
- plus_pair_mean_interactions: TAR 8.27% (95% CI 6.82%–9.79%), FMR 0.54% (one-sided 95% upper bound 0.87%), AUC 0.7336.
- plus_absolute_quality_gaps: TAR 13.40% (95% CI 11.54%–15.42%), FMR 0.48% (one-sided 95% upper bound 0.80%), AUC 0.7836.
- global_cosine: TAR 7.33% (95% CI 5.95%–8.77%), FMR 0.64% (one-sided 95% upper bound 1.01%), AUC 0.7257.
- cosine_plus_embedding_statistics_minus_global_cosine: ΔTAR +0.80 pp (95% CI [+0.39, +1.27] pp).
- plus_quality_means_minus_cosine_plus_embedding_statistics: ΔTAR +0.27 pp (95% CI [-0.40, +0.93] pp).
- plus_pair_mean_interactions_minus_plus_quality_means: ΔTAR -0.13 pp (95% CI [-0.53, +0.21] pp).
- plus_absolute_quality_gaps_minus_plus_pair_mean_interactions: ΔTAR +5.13 pp (95% CI [+3.81, +6.50] pp).
- plus_absolute_quality_gaps_minus_cosine_plus_embedding_statistics: ΔTAR +5.27 pp (95% CI [+3.88, +6.71] pp).

## internal_replication_2

- cosine_plus_embedding_statistics: TAR 9.40% (95% CI 7.75%–11.12%), FMR 0.36% (one-sided 95% upper bound 0.64%), AUC 0.7380.
- plus_quality_means: TAR 9.33% (95% CI 7.67%–11.09%), FMR 0.40% (one-sided 95% upper bound 0.69%), AUC 0.7449.
- plus_pair_mean_interactions: TAR 9.07% (95% CI 7.40%–10.77%), FMR 0.36% (one-sided 95% upper bound 0.64%), AUC 0.7454.
- plus_absolute_quality_gaps: TAR 13.73% (95% CI 11.79%–15.78%), FMR 0.34% (one-sided 95% upper bound 0.61%), AUC 0.7922.
- global_cosine: TAR 8.73% (95% CI 7.17%–10.41%), FMR 0.30% (one-sided 95% upper bound 0.55%), AUC 0.7380.
- cosine_plus_embedding_statistics_minus_global_cosine: ΔTAR +0.67 pp (95% CI [+0.27, +1.16] pp).
- plus_quality_means_minus_cosine_plus_embedding_statistics: ΔTAR -0.07 pp (95% CI [-0.75, +0.60] pp).
- plus_pair_mean_interactions_minus_plus_quality_means: ΔTAR -0.27 pp (95% CI [-0.75, +0.20] pp).
- plus_absolute_quality_gaps_minus_plus_pair_mean_interactions: ΔTAR +4.67 pp (95% CI [+3.42, +6.01] pp).
- plus_absolute_quality_gaps_minus_cosine_plus_embedding_statistics: ΔTAR +4.33 pp (95% CI [+3.11, +5.63] pp).

## official_survface_test_retrospective

- cosine_plus_embedding_statistics: TAR 7.69% (95% CI 6.94%–8.40%), FMR 0.43% (one-sided 95% upper bound 0.72%), AUC 0.7460.
- plus_quality_means: TAR 7.95% (95% CI 7.17%–8.68%), FMR 0.53% (one-sided 95% upper bound 0.84%), AUC 0.7443.
- plus_pair_mean_interactions: TAR 7.61% (95% CI 6.86%–8.35%), FMR 0.47% (one-sided 95% upper bound 0.77%), AUC 0.7448.
- plus_absolute_quality_gaps: TAR 12.52% (95% CI 11.61%–13.44%), FMR 0.49% (one-sided 95% upper bound 0.78%), AUC 0.7868.
- global_cosine: TAR 6.86% (95% CI 6.15%–7.56%), FMR 0.43% (one-sided 95% upper bound 0.72%), AUC 0.7457.
- cosine_plus_embedding_statistics_minus_global_cosine: ΔTAR +0.83 pp (95% CI [+0.59, +1.08] pp).
- plus_quality_means_minus_cosine_plus_embedding_statistics: ΔTAR +0.26 pp (95% CI [-0.15, +0.68] pp).
- plus_pair_mean_interactions_minus_plus_quality_means: ΔTAR -0.34 pp (95% CI [-0.57, -0.11] pp).
- plus_absolute_quality_gaps_minus_plus_pair_mean_interactions: ΔTAR +4.91 pp (95% CI [+4.24, +5.58] pp).
- plus_absolute_quality_gaps_minus_cosine_plus_embedding_statistics: ΔTAR +4.83 pp (95% CI [+4.12, +5.55] pp).
