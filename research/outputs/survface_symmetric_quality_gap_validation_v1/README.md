# Fresh SurvFace validation for the symmetric quality-gap adapter

This cohort is disjoint from adapter fitting, threshold calibration, the official verification test, and both previously analyzed internal cohorts. The frozen feature-gap model and thresholds were recorded before image feature extraction and score generation. This is a post-selection validation because the feature family was chosen after earlier exploratory results.

Do not refit the model or adjust the thresholds using this cohort. The primary decision rule is in `protocol_lock.json`.

Run image features and scores with `python -m research.features features --split test --out-dir research/outputs/survface_symmetric_quality_gap_validation_v1 --clean-only --no-detect`, then repeat with stage `scores`; evaluate only with the frozen models and thresholds in the lock.
