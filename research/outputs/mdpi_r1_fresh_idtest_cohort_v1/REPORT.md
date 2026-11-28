# Fresh never-scored SurvFace cohort — locked evaluation

Cohort: 423 identities, 1155 genuine and 5000 impostor pairs. Models, thresholds, success rule, and analysis plan were fixed in `protocol_lock.json` before scoring.

**All pre-specified success criteria met: False**

- MET: the lower bound of the two-sided 95% identity-cluster bootstrap interval for paired TAR(15D) - TAR(12D) at the 1.00% target is above 0 (value 2.1126%)
- MET: the 15D adapter's observed FMR at the 1.00% target is <= 1.00% (value 0.7000%)
- NOT MET: the one-sided 95% identity-cluster bootstrap upper bound of the 15D adapter's FMR at the 1.00% target is <= 1.00% (value 1.0792%)

## Systems

- 1.00% target, buffalo_l_global_cosine: TAR 8.48% (98/1155), FMR 1.280% (64/5000), one-sided 95% upper FMR 1.818%, AUC 0.6314
- 1.00% target, buffalo_l_pair_mean_adapter: TAR 8.92% (103/1155), FMR 1.140% (57/5000), one-sided 95% upper FMR 1.629%, AUC 0.6578
- 1.00% target, buffalo_l_13d_no_blur_interactions: TAR 12.90% (149/1155), FMR 0.760% (38/5000), one-sided 95% upper FMR 1.162%, AUC 0.7236
- 1.00% target, buffalo_l_quality_gap_adapter: TAR 12.55% (145/1155), FMR 0.700% (35/5000), one-sided 95% upper FMR 1.079%, AUC 0.7243
- 1.00% target, magface50_cosine: TAR 6.49% (75/1155), FMR 1.220% (61/5000), one-sided 95% upper FMR 1.733%, AUC 0.6056
- 1.00% target, qmagface50: TAR 6.49% (75/1155), FMR 1.220% (61/5000), one-sided 95% upper FMR 1.733%, AUC 0.6036
- 1.00% target, buffalo_l_quality_gap_adapter minus buffalo_l_pair_mean_adapter: ΔTAR +3.64 pp (95% CI [+2.11, +5.20])
- 1.00% target, buffalo_l_quality_gap_adapter minus buffalo_l_13d_no_blur_interactions: ΔTAR -0.35 pp (95% CI [-0.88, +0.18])
- 1.00% target, buffalo_l_quality_gap_adapter minus buffalo_l_global_cosine: ΔTAR +4.07 pp (95% CI [+2.31, +5.92])
- 1.00% target, buffalo_l_quality_gap_adapter minus qmagface50: ΔTAR +6.06 pp (95% CI [+3.81, +8.44])
- 1.00% target, qmagface50 minus magface50_cosine: ΔTAR +0.00 pp (95% CI [+0.00, +0.00])

- 0.50% target, buffalo_l_global_cosine: TAR 4.24% (49/1155), FMR 0.380% (19/5000), one-sided 95% upper FMR 0.668%, AUC 0.6314
- 0.50% target, buffalo_l_pair_mean_adapter: TAR 5.37% (62/1155), FMR 0.440% (22/5000), one-sided 95% upper FMR 0.755%, AUC 0.6578
- 0.50% target, buffalo_l_13d_no_blur_interactions: TAR 8.05% (93/1155), FMR 0.400% (20/5000), one-sided 95% upper FMR 0.703%, AUC 0.7236
- 0.50% target, buffalo_l_quality_gap_adapter: TAR 9.61% (111/1155), FMR 0.440% (22/5000), one-sided 95% upper FMR 0.746%, AUC 0.7243
- 0.50% target, magface50_cosine: TAR 3.20% (37/1155), FMR 0.560% (28/5000), one-sided 95% upper FMR 0.883%, AUC 0.6056
- 0.50% target, qmagface50: TAR 3.20% (37/1155), FMR 0.560% (28/5000), one-sided 95% upper FMR 0.883%, AUC 0.6036
- 0.50% target, buffalo_l_quality_gap_adapter minus buffalo_l_pair_mean_adapter: ΔTAR +4.24 pp (95% CI [+2.82, +5.67])
- 0.50% target, buffalo_l_quality_gap_adapter minus buffalo_l_13d_no_blur_interactions: ΔTAR +1.56 pp (95% CI [+0.70, +2.50])
- 0.50% target, buffalo_l_quality_gap_adapter minus buffalo_l_global_cosine: ΔTAR +5.37 pp (95% CI [+3.69, +7.14])
- 0.50% target, buffalo_l_quality_gap_adapter minus qmagface50: ΔTAR +6.41 pp (95% CI [+4.52, +8.40])
- 0.50% target, qmagface50 minus magface50_cosine: ΔTAR +0.00 pp (95% CI [+0.00, +0.00])

This cohort is drawn from the same QMUL-SurvFace source; it is not external-site validation.
