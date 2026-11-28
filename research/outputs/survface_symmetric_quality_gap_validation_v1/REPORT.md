# Fresh validation of the symmetric quality-gap adapter

The model and threshold were frozen before this cohort was scored. This cohort is identity-disjoint from fitting, threshold calibration, the official test, and both earlier internal cohorts. The method was selected after earlier exploratory analyses, so this is a post-selection validation rather than a study-wide preregistered test.

- Cohort size: 600 identities, 6500 pairs; all pairs processed.
- Quality-gap adapter FMR: 0.48%; one-sided 95% upper bound: 0.80%.
- Primary TAR contrast versus symmetric pair-mean adapter: +5.13 pp (95% CI [+3.82, +6.49] pp).
- Combined FMR-and-incremental-benefit rule passed: yes.

See `validation_metrics.csv`, `paired_contrasts.csv`, and `validation_evaluation_manifest.json` for full results and hashes.
