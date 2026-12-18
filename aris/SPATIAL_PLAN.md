# Response experiment design

These are retrospective analyses after reading the review and the original results. Use day five for both temperature and geopotential in all three folds. Keep normalization, data splits, step count, validation selection and training budget fixed. Use seeds 11, 29, 47, 71 and 97. Repeat D and DH5 and compute their post hoc corrections. Match the new variants by zero masking features and switching off the residual where appropriate.

1. Does signed local history and a jointly fitted correction improve on the separately corrected gate and corrected Simplex? Compare a signed convex gate, its joint version, and the original baselines.
2. Do neighboring errors help? Add two scales of directional differences and local contrasts of disagreement, relative reliability and signed error, with longitude wrapping and pole crossing. Compare against the matched pointwise joint network. Then add the latest day-one signed errors under idealized immediate verification to test an alternative information set. Include unfavorable results. No inference about physical advection.
3. Use paired resampling over the five seeds and within-period seven-day blocks. Report conditional and crossed intervals. These new contrasts are exploratory.
4. Complete transfer and threshold controls using the original three fits. Measure adjacent-cell differences and gradient error to separate smoothing from accuracy.

## Follow-up controls

After seeing initial fold scores, add a masked unsigned gate to isolate signed input at equal width, a joint network with spatial channels for current disagreements alone, and a day-one channel delayed five days to separate cross-lead availability from freshness. Report these without selecting a winning configuration.

## Calibration diagnostic

To test the overcorrection conjecture, keep the signed Simplex error field, freeze each trained DH5 and refit only its scalar on the existing validation set. Record the shift in coefficient and the paired difference on the test periods. Refit the same checkpoints to compute validation outputs and verify the original losses. This is a post hoc check with validation reuse.
