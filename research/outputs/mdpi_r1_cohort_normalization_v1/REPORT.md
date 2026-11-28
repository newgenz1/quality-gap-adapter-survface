# Cohort score normalization baselines (Z-, T-, S-norm)

Post-hoc analysis for reviewer comment 1.4. Cohort: the 600-identity fitting partition (survface_calib dev, 1976 images), disjoint from calibration and all evaluation cohorts. Base scores: cosine and the logit of the frozen 12-feature pair-mean adapter. Thresholds: strict rule on the calibration partition.

## internal_validation_1

- 1.00%, cosine: TAR 9.07%, FMR 0.840% (42/5000), upper 1.280%, AUC 0.7257
- 1.00%, cosine_znorm: TAR 19.00%, FMR 0.660% (33/5000), upper 1.003%, AUC 0.7380
- 1.00%, cosine_tnorm: TAR 20.20%, FMR 0.860% (43/5000), upper 1.260%, AUC 0.7408
- 1.00%, cosine_snorm: TAR 21.47%, FMR 0.680% (34/5000), upper 1.033%, AUC 0.7522
- 1.00%, pair_mean_12d: TAR 10.27%, FMR 0.740% (37/5000), upper 1.133%, AUC 0.7336
- 1.00%, pair_mean_znorm: TAR 19.93%, FMR 0.600% (30/5000), upper 0.939%, AUC 0.7440
- 1.00%, pair_mean_tnorm: TAR 20.33%, FMR 0.840% (42/5000), upper 1.220%, AUC 0.7489
- 1.00%, pair_mean_snorm: TAR 22.87%, FMR 0.840% (42/5000), upper 1.232%, AUC 0.7598
- 1.00%, quality_gap_adapter_15d: TAR 14.53%, FMR 0.560% (28/5000), upper 0.897%, AUC 0.7836
- 1.00%, quality_gap_adapter_15d minus cosine: +5.47 pp [+4.09, +6.83]
- 1.00%, quality_gap_adapter_15d minus cosine_znorm: -4.47 pp [-6.49, -2.61]
- 1.00%, quality_gap_adapter_15d minus cosine_tnorm: -5.67 pp [-7.87, -3.65]
- 1.00%, quality_gap_adapter_15d minus cosine_snorm: -6.93 pp [-8.97, -5.00]
- 1.00%, quality_gap_adapter_15d minus pair_mean_12d: +4.27 pp [+2.96, +5.56]
- 1.00%, quality_gap_adapter_15d minus pair_mean_znorm: -5.40 pp [-7.31, -3.57]
- 1.00%, quality_gap_adapter_15d minus pair_mean_tnorm: -5.80 pp [-7.86, -3.83]
- 1.00%, quality_gap_adapter_15d minus pair_mean_snorm: -8.33 pp [-10.34, -6.50]
- 0.50%, cosine: TAR 5.47%, FMR 0.360% (18/5000), upper 0.629%, AUC 0.7257
- 0.50%, cosine_znorm: TAR 15.13%, FMR 0.380% (19/5000), upper 0.650%, AUC 0.7380
- 0.50%, cosine_tnorm: TAR 15.00%, FMR 0.240% (12/5000), upper 0.466%, AUC 0.7408
- 0.50%, cosine_snorm: TAR 18.20%, FMR 0.340% (17/5000), upper 0.592%, AUC 0.7522
- 0.50%, pair_mean_12d: TAR 6.00%, FMR 0.260% (13/5000), upper 0.485%, AUC 0.7336
- 0.50%, pair_mean_znorm: TAR 16.40%, FMR 0.360% (18/5000), upper 0.636%, AUC 0.7440
- 0.50%, pair_mean_tnorm: TAR 16.27%, FMR 0.400% (20/5000), upper 0.681%, AUC 0.7489
- 0.50%, pair_mean_snorm: TAR 17.67%, FMR 0.380% (19/5000), upper 0.647%, AUC 0.7598
- 0.50%, quality_gap_adapter_15d: TAR 11.07%, FMR 0.260% (13/5000), upper 0.491%, AUC 0.7836
- 0.50%, quality_gap_adapter_15d minus cosine: +5.60 pp [+4.23, +7.00]
- 0.50%, quality_gap_adapter_15d minus cosine_znorm: -4.07 pp [-6.08, -2.15]
- 0.50%, quality_gap_adapter_15d minus cosine_tnorm: -3.93 pp [-5.97, -1.96]
- 0.50%, quality_gap_adapter_15d minus cosine_snorm: -7.13 pp [-9.18, -5.18]
- 0.50%, quality_gap_adapter_15d minus pair_mean_12d: +5.07 pp [+3.80, +6.38]
- 0.50%, quality_gap_adapter_15d minus pair_mean_znorm: -5.33 pp [-7.27, -3.50]
- 0.50%, quality_gap_adapter_15d minus pair_mean_tnorm: -5.20 pp [-7.20, -3.29]
- 0.50%, quality_gap_adapter_15d minus pair_mean_snorm: -6.60 pp [-8.58, -4.73]

## internal_replication_2

- 1.00%, cosine: TAR 10.47%, FMR 0.500% (25/5000), upper 0.815%, AUC 0.7380
- 1.00%, cosine_znorm: TAR 20.20%, FMR 0.480% (24/5000), upper 0.777%, AUC 0.7433
- 1.00%, cosine_tnorm: TAR 21.67%, FMR 0.680% (34/5000), upper 1.064%, AUC 0.7394
- 1.00%, cosine_snorm: TAR 22.00%, FMR 0.620% (31/5000), upper 0.983%, AUC 0.7530
- 1.00%, pair_mean_12d: TAR 10.80%, FMR 0.620% (31/5000), upper 0.992%, AUC 0.7454
- 1.00%, pair_mean_znorm: TAR 20.00%, FMR 0.580% (29/5000), upper 0.909%, AUC 0.7516
- 1.00%, pair_mean_tnorm: TAR 21.87%, FMR 0.680% (34/5000), upper 1.064%, AUC 0.7465
- 1.00%, pair_mean_snorm: TAR 22.53%, FMR 0.700% (35/5000), upper 1.081%, AUC 0.7615
- 1.00%, quality_gap_adapter_15d: TAR 14.53%, FMR 0.440% (22/5000), upper 0.730%, AUC 0.7922
- 1.00%, quality_gap_adapter_15d minus cosine: +4.07 pp [+2.75, +5.43]
- 1.00%, quality_gap_adapter_15d minus cosine_znorm: -5.67 pp [-7.77, -3.63]
- 1.00%, quality_gap_adapter_15d minus cosine_tnorm: -7.13 pp [-9.28, -5.01]
- 1.00%, quality_gap_adapter_15d minus cosine_snorm: -7.47 pp [-9.54, -5.49]
- 1.00%, quality_gap_adapter_15d minus pair_mean_12d: +3.73 pp [+2.54, +4.96]
- 1.00%, quality_gap_adapter_15d minus pair_mean_znorm: -5.47 pp [-7.50, -3.52]
- 1.00%, quality_gap_adapter_15d minus pair_mean_tnorm: -7.33 pp [-9.42, -5.34]
- 1.00%, quality_gap_adapter_15d minus pair_mean_snorm: -8.00 pp [-9.96, -6.08]
- 0.50%, cosine: TAR 6.07%, FMR 0.120% (6/5000), upper 0.284%, AUC 0.7380
- 0.50%, cosine_znorm: TAR 16.40%, FMR 0.300% (15/5000), upper 0.552%, AUC 0.7433
- 0.50%, cosine_tnorm: TAR 17.13%, FMR 0.120% (6/5000), upper 0.281%, AUC 0.7394
- 0.50%, cosine_snorm: TAR 19.27%, FMR 0.280% (14/5000), upper 0.529%, AUC 0.7530
- 0.50%, pair_mean_12d: TAR 7.00%, FMR 0.160% (8/5000), upper 0.351%, AUC 0.7454
- 0.50%, pair_mean_znorm: TAR 17.33%, FMR 0.300% (15/5000), upper 0.539%, AUC 0.7516
- 0.50%, pair_mean_tnorm: TAR 18.13%, FMR 0.300% (15/5000), upper 0.552%, AUC 0.7465
- 0.50%, pair_mean_snorm: TAR 19.13%, FMR 0.320% (16/5000), upper 0.577%, AUC 0.7615
- 0.50%, quality_gap_adapter_15d: TAR 11.80%, FMR 0.240% (12/5000), upper 0.454%, AUC 0.7922
- 0.50%, quality_gap_adapter_15d minus cosine: +5.73 pp [+4.39, +7.09]
- 0.50%, quality_gap_adapter_15d minus cosine_znorm: -4.60 pp [-6.61, -2.70]
- 0.50%, quality_gap_adapter_15d minus cosine_tnorm: -5.33 pp [-7.31, -3.39]
- 0.50%, quality_gap_adapter_15d minus cosine_snorm: -7.47 pp [-9.50, -5.59]
- 0.50%, quality_gap_adapter_15d minus pair_mean_12d: +4.80 pp [+3.68, +5.98]
- 0.50%, quality_gap_adapter_15d minus pair_mean_znorm: -5.53 pp [-7.39, -3.82]
- 0.50%, quality_gap_adapter_15d minus pair_mean_tnorm: -6.33 pp [-8.27, -4.46]
- 0.50%, quality_gap_adapter_15d minus pair_mean_snorm: -7.33 pp [-9.22, -5.54]

## 519_identity_holdout

- 1.00%, cosine: TAR 10.13%, FMR 0.740% (37/5000), upper 1.170%, AUC 0.7352
- 1.00%, cosine_znorm: TAR 21.67%, FMR 0.400% (20/5000), upper 0.685%, AUC 0.7474
- 1.00%, cosine_tnorm: TAR 22.60%, FMR 0.780% (39/5000), upper 1.157%, AUC 0.7505
- 1.00%, cosine_snorm: TAR 24.40%, FMR 0.560% (28/5000), upper 0.866%, AUC 0.7602
- 1.00%, pair_mean_12d: TAR 11.67%, FMR 0.720% (36/5000), upper 1.128%, AUC 0.7461
- 1.00%, pair_mean_znorm: TAR 22.07%, FMR 0.400% (20/5000), upper 0.677%, AUC 0.7554
- 1.00%, pair_mean_tnorm: TAR 23.00%, FMR 0.800% (40/5000), upper 1.167%, AUC 0.7569
- 1.00%, pair_mean_snorm: TAR 24.93%, FMR 0.680% (34/5000), upper 1.027%, AUC 0.7690
- 1.00%, quality_gap_adapter_15d: TAR 16.53%, FMR 0.380% (19/5000), upper 0.685%, AUC 0.7922
- 1.00%, quality_gap_adapter_15d minus cosine: +6.40 pp [+4.79, +8.10]
- 1.00%, quality_gap_adapter_15d minus cosine_znorm: -5.13 pp [-7.25, -3.09]
- 1.00%, quality_gap_adapter_15d minus cosine_tnorm: -6.07 pp [-8.22, -4.02]
- 1.00%, quality_gap_adapter_15d minus cosine_snorm: -7.87 pp [-10.04, -5.84]
- 1.00%, quality_gap_adapter_15d minus pair_mean_12d: +4.87 pp [+3.41, +6.36]
- 1.00%, quality_gap_adapter_15d minus pair_mean_znorm: -5.53 pp [-7.56, -3.57]
- 1.00%, quality_gap_adapter_15d minus pair_mean_tnorm: -6.47 pp [-8.55, -4.47]
- 1.00%, quality_gap_adapter_15d minus pair_mean_snorm: -8.40 pp [-10.37, -6.47]
- 0.50%, cosine: TAR 5.67%, FMR 0.180% (9/5000), upper 0.366%, AUC 0.7352
- 0.50%, cosine_znorm: TAR 17.80%, FMR 0.240% (12/5000), upper 0.458%, AUC 0.7474
- 0.50%, cosine_tnorm: TAR 17.47%, FMR 0.300% (15/5000), upper 0.540%, AUC 0.7505
- 0.50%, cosine_snorm: TAR 20.53%, FMR 0.280% (14/5000), upper 0.507%, AUC 0.7602
- 0.50%, pair_mean_12d: TAR 7.27%, FMR 0.180% (9/5000), upper 0.391%, AUC 0.7461
- 0.50%, pair_mean_znorm: TAR 19.20%, FMR 0.260% (13/5000), upper 0.484%, AUC 0.7554
- 0.50%, pair_mean_tnorm: TAR 19.53%, FMR 0.400% (20/5000), upper 0.672%, AUC 0.7569
- 0.50%, pair_mean_snorm: TAR 21.20%, FMR 0.240% (12/5000), upper 0.455%, AUC 0.7690
- 0.50%, quality_gap_adapter_15d: TAR 12.67%, FMR 0.180% (9/5000), upper 0.392%, AUC 0.7922
- 0.50%, quality_gap_adapter_15d minus cosine: +7.00 pp [+5.56, +8.50]
- 0.50%, quality_gap_adapter_15d minus cosine_znorm: -5.13 pp [-7.27, -3.09]
- 0.50%, quality_gap_adapter_15d minus cosine_tnorm: -4.80 pp [-6.84, -2.75]
- 0.50%, quality_gap_adapter_15d minus cosine_snorm: -7.87 pp [-9.92, -5.84]
- 0.50%, quality_gap_adapter_15d minus pair_mean_12d: +5.40 pp [+4.13, +6.72]
- 0.50%, quality_gap_adapter_15d minus pair_mean_znorm: -6.53 pp [-8.54, -4.61]
- 0.50%, quality_gap_adapter_15d minus pair_mean_tnorm: -6.87 pp [-8.83, -4.93]
- 0.50%, quality_gap_adapter_15d minus pair_mean_snorm: -8.53 pp [-10.50, -6.64]

## official_survface_test_retrospective

- 1.00%, cosine: TAR 8.78%, FMR 0.564% (30/5319), upper 0.878%, AUC 0.7457
- 1.00%, cosine_znorm: TAR 21.33%, FMR 0.602% (32/5319), upper 0.923%, AUC 0.7690
- 1.00%, cosine_tnorm: TAR 23.16%, FMR 0.752% (40/5319), upper 1.103%, AUC 0.7468
- 1.00%, cosine_snorm: TAR 23.95%, FMR 0.696% (37/5319), upper 1.057%, AUC 0.7717
- 1.00%, pair_mean_12d: TAR 9.66%, FMR 0.639% (34/5319), upper 0.983%, AUC 0.7448
- 1.00%, pair_mean_znorm: TAR 21.69%, FMR 0.489% (26/5319), upper 0.799%, AUC 0.7736
- 1.00%, pair_mean_tnorm: TAR 22.76%, FMR 0.677% (36/5319), upper 1.040%, AUC 0.7469
- 1.00%, pair_mean_snorm: TAR 24.51%, FMR 0.658% (35/5319), upper 1.003%, AUC 0.7751
- 1.00%, quality_gap_adapter_15d: TAR 13.36%, FMR 0.564% (30/5319), upper 0.889%, AUC 0.7868
- 1.00%, quality_gap_adapter_15d minus cosine: +4.59 pp [+3.85, +5.32]
- 1.00%, quality_gap_adapter_15d minus cosine_znorm: -7.97 pp [-9.05, -6.92]
- 1.00%, quality_gap_adapter_15d minus cosine_tnorm: -9.79 pp [-10.85, -8.73]
- 1.00%, quality_gap_adapter_15d minus cosine_snorm: -10.58 pp [-11.65, -9.54]
- 1.00%, quality_gap_adapter_15d minus pair_mean_12d: +3.70 pp [+3.04, +4.37]
- 1.00%, quality_gap_adapter_15d minus pair_mean_znorm: -8.33 pp [-9.35, -7.32]
- 1.00%, quality_gap_adapter_15d minus pair_mean_tnorm: -9.40 pp [-10.45, -8.36]
- 1.00%, quality_gap_adapter_15d minus pair_mean_snorm: -11.15 pp [-12.19, -10.14]
- 0.50%, cosine: TAR 4.12%, FMR 0.226% (12/5319), upper 0.445%, AUC 0.7457
- 0.50%, cosine_znorm: TAR 17.95%, FMR 0.244% (13/5319), upper 0.457%, AUC 0.7690
- 0.50%, cosine_tnorm: TAR 18.50%, FMR 0.188% (10/5319), upper 0.380%, AUC 0.7468
- 0.50%, cosine_snorm: TAR 21.20%, FMR 0.301% (16/5319), upper 0.533%, AUC 0.7717
- 0.50%, pair_mean_12d: TAR 5.38%, FMR 0.226% (12/5319), upper 0.433%, AUC 0.7448
- 0.50%, pair_mean_znorm: TAR 18.59%, FMR 0.301% (16/5319), upper 0.545%, AUC 0.7736
- 0.50%, pair_mean_tnorm: TAR 19.32%, FMR 0.282% (15/5319), upper 0.515%, AUC 0.7469
- 0.50%, pair_mean_snorm: TAR 20.77%, FMR 0.282% (15/5319), upper 0.512%, AUC 0.7751
- 0.50%, quality_gap_adapter_15d: TAR 10.32%, FMR 0.395% (21/5319), upper 0.668%, AUC 0.7868
- 0.50%, quality_gap_adapter_15d minus cosine: +6.20 pp [+5.53, +6.90]
- 0.50%, quality_gap_adapter_15d minus cosine_znorm: -7.63 pp [-8.65, -6.63]
- 0.50%, quality_gap_adapter_15d minus cosine_tnorm: -8.18 pp [-9.20, -7.18]
- 0.50%, quality_gap_adapter_15d minus cosine_snorm: -10.88 pp [-11.94, -9.87]
- 0.50%, quality_gap_adapter_15d minus pair_mean_12d: +4.94 pp [+4.34, +5.57]
- 0.50%, quality_gap_adapter_15d minus pair_mean_znorm: -8.27 pp [-9.28, -7.27]
- 0.50%, quality_gap_adapter_15d minus pair_mean_tnorm: -9.00 pp [-10.02, -8.04]
- 0.50%, quality_gap_adapter_15d minus pair_mean_snorm: -10.45 pp [-11.44, -9.44]

## fresh_never_scored_cohort

- 1.00%, cosine: TAR 8.48%, FMR 1.280% (64/5000), upper 1.812%, AUC 0.6314
- 1.00%, cosine_znorm: TAR 9.35%, FMR 0.460% (23/5000), upper 0.754%, AUC 0.6516
- 1.00%, cosine_tnorm: TAR 11.60%, FMR 0.620% (31/5000), upper 0.967%, AUC 0.6489
- 1.00%, cosine_snorm: TAR 11.69%, FMR 0.660% (33/5000), upper 1.014%, AUC 0.6577
- 1.00%, pair_mean_12d: TAR 8.92%, FMR 1.140% (57/5000), upper 1.651%, AUC 0.6578
- 1.00%, pair_mean_znorm: TAR 10.13%, FMR 0.440% (22/5000), upper 0.723%, AUC 0.6682
- 1.00%, pair_mean_tnorm: TAR 12.03%, FMR 0.720% (36/5000), upper 1.093%, AUC 0.6692
- 1.00%, pair_mean_snorm: TAR 13.59%, FMR 0.780% (39/5000), upper 1.195%, AUC 0.6780
- 1.00%, quality_gap_adapter_15d: TAR 12.55%, FMR 0.700% (35/5000), upper 1.085%, AUC 0.7243
- 1.00%, quality_gap_adapter_15d minus cosine: +4.07 pp [+2.23, +5.96]
- 1.00%, quality_gap_adapter_15d minus cosine_znorm: +3.20 pp [+1.41, +4.99]
- 1.00%, quality_gap_adapter_15d minus cosine_tnorm: +0.95 pp [-1.08, +2.88]
- 1.00%, quality_gap_adapter_15d minus cosine_snorm: +0.87 pp [-0.92, +2.63]
- 1.00%, quality_gap_adapter_15d minus pair_mean_12d: +3.64 pp [+2.07, +5.18]
- 1.00%, quality_gap_adapter_15d minus pair_mean_znorm: +2.42 pp [+0.64, +4.21]
- 1.00%, quality_gap_adapter_15d minus pair_mean_tnorm: +0.52 pp [-1.41, +2.44]
- 1.00%, quality_gap_adapter_15d minus pair_mean_snorm: -1.04 pp [-2.83, +0.71]
- 0.50%, cosine: TAR 4.24%, FMR 0.380% (19/5000), upper 0.658%, AUC 0.6314
- 0.50%, cosine_znorm: TAR 6.49%, FMR 0.200% (10/5000), upper 0.405%, AUC 0.6516
- 0.50%, cosine_tnorm: TAR 7.01%, FMR 0.120% (6/5000), upper 0.280%, AUC 0.6489
- 0.50%, cosine_snorm: TAR 9.09%, FMR 0.220% (11/5000), upper 0.440%, AUC 0.6577
- 0.50%, pair_mean_12d: TAR 5.37%, FMR 0.440% (22/5000), upper 0.765%, AUC 0.6578
- 0.50%, pair_mean_znorm: TAR 8.05%, FMR 0.200% (10/5000), upper 0.404%, AUC 0.6682
- 0.50%, pair_mean_tnorm: TAR 9.26%, FMR 0.260% (13/5000), upper 0.488%, AUC 0.6692
- 0.50%, pair_mean_snorm: TAR 9.35%, FMR 0.260% (13/5000), upper 0.488%, AUC 0.6780
- 0.50%, quality_gap_adapter_15d: TAR 9.61%, FMR 0.440% (22/5000), upper 0.736%, AUC 0.7243
- 0.50%, quality_gap_adapter_15d minus cosine: +5.37 pp [+3.66, +7.14]
- 0.50%, quality_gap_adapter_15d minus cosine_znorm: +3.12 pp [+1.38, +4.85]
- 0.50%, quality_gap_adapter_15d minus cosine_tnorm: +2.60 pp [+0.77, +4.45]
- 0.50%, quality_gap_adapter_15d minus cosine_snorm: +0.52 pp [-1.20, +2.17]
- 0.50%, quality_gap_adapter_15d minus pair_mean_12d: +4.24 pp [+2.79, +5.69]
- 0.50%, quality_gap_adapter_15d minus pair_mean_znorm: +1.56 pp [+0.00, +3.18]
- 0.50%, quality_gap_adapter_15d minus pair_mean_tnorm: +0.35 pp [-1.40, +1.99]
- 0.50%, quality_gap_adapter_15d minus pair_mean_snorm: +0.26 pp [-1.36, +1.80]

