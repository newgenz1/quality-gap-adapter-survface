# Frozen QMagFace comparison on a new SurvFace cohort

This is a post-selection, identity-disjoint 1:1 validation within QMUL-SurvFace. Earlier exploratory results informed the quality-gap candidate, so this is not a study-wide preregistered confirmation. The original study title, primary method, and prior results remain unchanged.

The primary contrast is the frozen buffalo_l quality-gap adapter minus QMagFace-iResNet50 at the 1.00% development-FMR target. The 0.50% operating point and other contrasts are secondary. Every scalar threshold was selected on the existing identity-held-out SurvFace calibration partition and frozen before any score from these 600 new identities was generated.

QMagFace and buffalo_l use different recognition backbones and training data; their comparison is system-level. MagFace cosine versus QMagFace isolates the published QMagFace score transform on the MagFace encoder. Pair-mean versus quality-gap adapter isolates the added gap features while keeping buffalo_l fixed.

See `head_to_head_metrics.csv` for TAR/FMR/AUC and cluster-bootstrap intervals, `paired_comparisons.csv` for paired TAR differences, `pair_predictions.csv` for per-pair scores and decisions, and `protocol_lock.json` / `threshold_lock.json` for frozen inputs and thresholds.

A point FMR below the target does not by itself establish that the population FMR is below target; the one-sided 95% identity-cluster bootstrap upper bound is reported separately.
