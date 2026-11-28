# Score-blind QMagFace comparison on a new SurvFace cohort

The protocol lock and pair list were created before generating any QMagFace or proposed-method scores on this cohort. The cohort is selected from identities absent from the existing identity, image, and pair manifests. The adapter family was selected after earlier exploratory results, so this remains a post-selection validation.

Primary comparison: frozen 15-feature buffalo_l quality-gap adapter versus QMagFace-iResNet50 at the 1.00% development-FMR target. The 0.50% operating point is secondary. Every system gets its own threshold from the same existing identity-disjoint calibration set.

QMagFace and the buffalo_l adapter use different recognition checkpoints; that contrast is system-level. MagFace-cosine versus QMagFace isolates the QMagFace score transform within MagFace. No old model, result table, or paper draft is overwritten.
