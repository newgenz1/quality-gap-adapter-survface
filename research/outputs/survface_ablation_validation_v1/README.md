# SurvFace internal replication cohort for adapter ablation

This folder locks a new identity-disjoint cohort from the existing SurvFace training set. It adds no benchmark and keeps the study within 1:1 face verification.

The selected identities are disjoint from model fitting, threshold calibration, the official SurvFace test set, and the earlier internal validation cohort. Selection used identity IDs and image counts only. No new cohort scores were read when this protocol was created.

Primary analysis: compare full_12 with cosine_plus_pair_statistics at the frozen 1.0% source-calibration operating point. The 0.5% candidate and the other variants/operating points are reported as secondary or sensitivity analyses. The contrast was chosen after earlier exploratory results; that selection history is disclosed in the lock.

Thresholds come from the existing disjoint SurvFace calibration identities and are frozen here before feature extraction. Do not refit a model or threshold on this cohort.

Next execution steps: run `research.features features --split test --out-dir research/outputs/survface_ablation_validation_v1 --clean-only --no-detect`, then run the same command with stage `scores`, then evaluate using the frozen analysis plan in `protocol_lock.json`.
