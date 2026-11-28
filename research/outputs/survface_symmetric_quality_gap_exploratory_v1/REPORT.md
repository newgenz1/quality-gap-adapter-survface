# Symmetric pair-mean-plus-gap adapter: exploratory results

This variant adds absolute blur, brightness, and contrast differences between the two images to the pair-mean quality features. It is order-invariant by construction. The model and threshold were fitted/calibrated on the existing identity-disjoint development partitions. The validation cohorts were previously inspected, so these results are exploratory and cannot serve as fresh confirmation.

See `validation_metrics.csv` for comparisons with the original adapter, pair-mean adapter, and global cosine; `paired_feature_contrasts.csv` for the direct paired comparison with pair-mean; and `order_invariance_check.csv` for the reversal check.
