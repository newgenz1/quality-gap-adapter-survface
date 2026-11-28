# Frozen quality-gap adapter: multi-operating-point reanalysis

The adapter weights remain frozen. Thresholds at 0.10%, 0.50%, 1.00%, and 2.00% were selected using the identity-disjoint SurvFace development calibration partition, then applied unchanged to the existing LFW, XQLFW, and official QMUL-SurvFace test artifacts. No benchmark threshold was selected from test labels.

This is retrospective, not confirmatory: these benchmark outcomes and earlier methods were already inspected, and the quality-gap variant was selected after exploratory comparisons. Cross-dataset metrics measure transfer of the SurvFace operating points. If zero false accepts are observed, the bootstrap interval is degenerate and must not be interpreted as a zero population FMR.

Files: `frozen_thresholds.csv`, `benchmark_metrics.csv`, `paired_TAR_contrasts.csv`, and `pair_predictions.csv`.

## LFW — primary 1.00% development target

- global_cosine: TAR 43.13%, FMR 0.00% (0/9925 false accepts), AUC 0.9796, TAR 95% CI [41.96%, 44.29%].
- original_adapter: TAR 44.23%, FMR 0.00% (0/9925 false accepts), AUC 0.9778, TAR 95% CI [43.05%, 45.42%].
- symmetric_pair_mean: TAR 54.27%, FMR 0.00% (0/9925 false accepts), AUC 0.9740, TAR 95% CI [52.82%, 55.72%].
- symmetric_mean_plus_gap: TAR 51.43%, FMR 0.00% (0/9925 false accepts), AUC 0.9552, TAR 95% CI [49.76%, 53.08%].
- Mean-plus-gap minus pair-mean ΔTAR: -2.83% pp (95% CI [-4.03%, -1.66%]).

## XQLFW — primary 1.00% development target

- global_cosine: TAR 15.90%, FMR 0.00% (0/2957 false accepts), AUC 0.9625, TAR 95% CI [14.36%, 17.40%].
- original_adapter: TAR 18.90%, FMR 0.00% (0/2957 false accepts), AUC 0.9513, TAR 95% CI [17.26%, 20.51%].
- symmetric_pair_mean: TAR 31.63%, FMR 0.00% (0/2957 false accepts), AUC 0.9246, TAR 95% CI [29.65%, 33.55%].
- symmetric_mean_plus_gap: TAR 29.47%, FMR 0.07% (2/2957 false accepts), AUC 0.8738, TAR 95% CI [27.57%, 31.34%].
- Mean-plus-gap minus pair-mean ΔTAR: -2.17% pp (95% CI [-3.31%, -0.95%]).

## QMUL-SurvFace official test — primary 1.00% development target

- global_cosine: TAR 12.50%, FMR 1.11% (59/5319 false accepts), AUC 0.7457, TAR 95% CI [11.60%, 13.44%].
- original_adapter: TAR 12.78%, FMR 1.07% (57/5319 false accepts), AUC 0.7460, TAR 95% CI [11.90%, 13.71%].
- symmetric_pair_mean: TAR 12.97%, FMR 0.96% (51/5319 false accepts), AUC 0.7448, TAR 95% CI [12.08%, 13.92%].
- symmetric_mean_plus_gap: TAR 17.20%, FMR 0.77% (41/5319 false accepts), AUC 0.7868, TAR 95% CI [16.20%, 18.24%].
- Mean-plus-gap minus pair-mean ΔTAR: +4.23% pp (95% CI [+3.50%, +4.94%]).
