# Conservative-threshold comparison on a new SurvFace cohort

This additive study evaluates the existing 1:1 face-verification method and title. It does not replace prior results or change the project scope. The v2 identities were excluded from every prior identity, image, and pair manifest; this is an identity-disjoint internal validation from the same QMUL-SurvFace source. Because the candidate method was informed by earlier analyses, it is post-selection validation rather than a study-wide preregistered confirmation.

The primary contrast is the buffalo_l quality-gap adapter minus the buffalo_l pair-mean adapter at the 1.00% target. This keeps the backbone fixed and isolates the quality-gap feature extension. The QMagFace comparison is secondary and system-level because it uses a different encoder and training data.

Each system-specific threshold was chosen using only the original 600-identity calibration partition. Selection maximized calibration TAR while requiring both empirical FMR and the one-sided 95% identity-cluster bootstrap upper bound to be at or below the target. Thresholds were frozen before v2 holdout scoring.

See `head_to_head_metrics.csv` for TAR, FMR, AUC, and uncertainty intervals; `paired_comparisons.csv` for paired TAR differences; `frozen_thresholds.csv` and `threshold_robustness_lock.json` for calibration operating points; and `protocol_lock.json` for the locked cohort and analysis plan.

The validation remains limited to the SurvFace source and does not establish transfer to a new camera, site, or dataset.
