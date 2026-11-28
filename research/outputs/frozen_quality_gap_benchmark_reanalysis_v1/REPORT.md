# Frozen quality-gap adapter: retrospective benchmark reanalysis

This run applies the already-frozen adapters and thresholds to existing LFW, XQLFW, and official QMUL-SurvFace test artifacts. It does not fit models or choose dataset-specific thresholds. Since benchmark outcomes and earlier methods had already been inspected, this is descriptive evidence only, not confirmatory validation.

The fixed-threshold TAR/FMR values measure transfer of the SurvFace-development operating point. AUC is included as a separate ranking diagnostic. Failed genuine pairs count as non-accepts; failed impostor pairs are excluded from the FMR denominator and are reported.

See `benchmark_metrics.csv` for TAR, FMR, AUC, confidence intervals, and failure counts; `paired_TAR_contrasts.csv` for paired identity-cluster-bootstrap TAR differences; and `pair_predictions.csv` for reproducible per-pair scores and decisions.

## LFW

- global_cosine: TAR 34.2667%, FMR 0.0000%, AUC 0.9796; TAR 95% CI [32.7518%, 35.6999%]; failed genuine/impostor 20/75.
- original_adapter: TAR 37.3333%, FMR 0.0000%, AUC 0.9778; TAR 95% CI [35.9695%, 38.6681%]; failed genuine/impostor 20/75.
- symmetric_pair_mean: TAR 45.4667%, FMR 0.0000%, AUC 0.9740; TAR 95% CI [44.2068%, 46.7624%]; failed genuine/impostor 20/75.
- symmetric_mean_plus_gap: TAR 43.3000%, FMR 0.0000%, AUC 0.9552; TAR 95% CI [41.7054%, 44.8553%]; failed genuine/impostor 20/75.
- Primary contrast, mean-plus-gap minus pair-mean: -2.1667% pp as rate difference; 95% CI [-3.2669%, -1.0074%].

## XQLFW

- global_cosine: TAR 7.2333%, FMR 0.0000%, AUC 0.9625; TAR 95% CI [6.2307%, 8.2788%]; failed genuine/impostor 60/43.
- original_adapter: TAR 9.6667%, FMR 0.0000%, AUC 0.9513; TAR 95% CI [8.4890%, 10.8904%]; failed genuine/impostor 60/43.
- symmetric_pair_mean: TAR 19.0000%, FMR 0.0000%, AUC 0.9246; TAR 95% CI [17.2799%, 20.6463%]; failed genuine/impostor 60/43.
- symmetric_mean_plus_gap: TAR 20.7000%, FMR 0.0000%, AUC 0.8738; TAR 95% CI [19.0608%, 22.2934%]; failed genuine/impostor 60/43.
- Primary contrast, mean-plus-gap minus pair-mean: +1.7000% pp as rate difference; 95% CI [+0.5764%, +2.7977%].

## QMUL-SurvFace official test

- global_cosine: TAR 6.8609%, FMR 0.4324%, AUC 0.7457; TAR 95% CI [6.1710%, 7.5715%]; failed genuine/impostor 0/0.
- original_adapter: TAR 7.4436%, FMR 0.4512%, AUC 0.7460; TAR 95% CI [6.7392%, 8.1602%]; failed genuine/impostor 0/0.
- symmetric_pair_mean: TAR 7.6128%, FMR 0.4700%, AUC 0.7448; TAR 95% CI [6.9004%, 8.3540%]; failed genuine/impostor 0/0.
- symmetric_mean_plus_gap: TAR 12.5188%, FMR 0.4888%, AUC 0.7868; TAR 95% CI [11.6279%, 13.4502%]; failed genuine/impostor 0/0.
- Primary contrast, mean-plus-gap minus pair-mean: +4.9060% pp as rate difference; 95% CI [+4.2525%, +5.6063%].
