# Frozen original-adapter confirmation

This new cohort was selected by identity IDs and source-image counts only. The original 12-feature adapter, global cosine comparator, development-derived thresholds, pair protocol, and pass criteria are locked in `protocol_lock.json`. Do not refit or change thresholds using this cohort. This is an internal SurvFace-source, post-selection confirmation; it does not establish performance on a new camera/site.

Run `python -m research.features features --split test --out-dir research/outputs/survface_original_adapter_confirmation_v1 --clean-only --no-detect`, then `python -m research.features scores --split test --out-dir research/outputs/survface_original_adapter_confirmation_v1 --clean-only --no-detect`. The `--clean-only` setting must match both stages. Evaluate with `python -m research.evaluate_survface_identity_validation --out-dir research/outputs/survface_original_adapter_confirmation_v1`.
