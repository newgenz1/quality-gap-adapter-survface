# Second identity-disjoint SurvFace replication

The quality-gap model, pair-mean comparator, and all thresholds are frozen in `protocol_lock.json`. Do not fit a model, change thresholds, or alter the success rule using this cohort. Identity selection used only the existing SurvFace training archive's IDs and image counts. The cohort is disjoint from fitting, threshold calibration, the official test, and all earlier internal cohorts. This is a post-selection replication, not a study-wide preregistered test.

Run image features with `python -m research.features features --split test --out-dir research/outputs/survface_symmetric_quality_gap_replication_v1 --clean-only --no-detect`, then generate scores with `python -m research.features scores --split test --out-dir research/outputs/survface_symmetric_quality_gap_replication_v1 --no-detect`. Evaluate only with the locked model files, thresholds, and rule.
