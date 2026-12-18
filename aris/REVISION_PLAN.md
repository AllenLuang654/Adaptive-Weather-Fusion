# Expanded study after the original report

The original October–December results are known. All extensions are retrospective. Keep the main target and the original holdout and add the following tests without tuning on the additional windows.

1. Repeat D and DH5, the five-day delayed-history gate, at five leads and both variables with three seeds. Evaluate disjoint blocks [304,426), [426,548) and [548,702). For each start b, train on [68,b−162) and validate on [b−122,b−40). Retain two 40-start embargoes. Reuse the original final fits. Fit a placebo that rotates each history by 180 degrees of longitude during fit and inference. Include fixed weights, equal weights and rolling inverse errors. Add two validation-fitted alternatives. Interpolate the global Simplex toward local rolling weights or subtract a fraction of its rolling signed error. Quantify paired differences by resampling 7-day blocks within each fold. Check 3- and 14-day alternatives.
2. Refit a matched factorial comparison for windows of 3, 7, 14 and 28 days and simulated delays of 0, 1, 5 and 10 days. Reserve 96 starts for warm-up for every cell including D. Refit on [96,386), validate and test on the original final splits. This separate sensitivity experiment does not replace the primary scores. No winner is chosen for subsequent testing.
3. For the original test, stratify by current model disagreement using training-derived thresholds. Compute fine-grid location-specific changes averaged over all fitted seeds. Show local patterns, temporal consistency and threshold-event performance alongside the global comparisons.
4. Verify the historical cutoff, period boundaries, every stored aggregate and table, and the source of each new bibliographic item. Include results that conflict with the initial interpretation.

## Post hoc common correction

Initial forward results at days 1, 3 and 5 showed a strong bias baseline for temperature. Apply exactly its fitted correction field to D and DH5 without additional tuning. Compare DH5 plus correction to both D plus correction and corrected Simplex. Recompute the forward experiment, check the original per-issue losses for equality and count repeated runs only once.
