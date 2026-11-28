# Frozen Original-Adapter Consistency Audit

This audit compares the original 12-feature adapter with global cosine at the same frozen development-derived thresholds across five previously generated SurvFace identity-disjoint cohorts. It does not refit the adapter or retune thresholds.

The adapter has a positive TAR difference in **5 of 5 cohorts**. Its paired 95% TAR-difference CI excludes zero in **4 of 5 cohorts**. The one-sided 95% FMR upper bound is at most 1% in **5 of 5 cohorts**.

The secondary original-adapter versus global contrast in the quality-gap replication cohort has a positive point difference, but its retrospectively calculated paired interval crosses zero. The cohort's predeclared primary comparison was for a different adapter variant.

These results are consistent internal evidence from disjoint identities within the same SurvFace source. They are not external camera/site validation, and the five-cohort tally is descriptive rather than a pooled or study-wide confirmatory test. See `cohort_comparison.csv` for cohort-level values and `manifest.json` for input hashes.
