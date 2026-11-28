# Symmetric-quality adapter exploratory comparison

The new adapter replaces probe-only quality measurements with the mean quality of both images and uses pair-mean blur in the interaction terms. It was fitted on the existing fitting identities and calibrated on the separate development identities. The two validation cohorts were previously inspected, so this is a sensitivity analysis, not confirmation.

The report compares the original adapter, the symmetric variant, and global cosine at the frozen 0.50% development-FMR operating point. See `validation_metrics.csv` for point estimates and identity-cluster bootstrap intervals, `adapter_pairwise_contrasts.csv` for the direct paired comparison, and `pair_order_sensitivity.csv` for the order-swap diagnostic.
