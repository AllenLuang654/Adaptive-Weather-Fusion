# Controls after the second review

Keep the same 398 held-out starts and five paired seeds for both coarse fields. These retrospective comparisons cannot establish causal effects of record length or guarantee operational performance.

* Compare Joint and Space at days 1, 3 and 5. For day five include a paired AdamW (0.01 decay) and active-dimension scaling treatment. Record initial and selected preactivation variance, saturation fraction and training performance. Keep separate single-factor controls.
* Refit the intercept of the correction logit on validation, with both fixed and gate-weighted signed error directions. Retain BC and all uncalibrated scores.
* Hold the local gate fixed in design, adding one day-one error triplet with zero or five days of release lag. Compare with a no-feedback control.
* Compare one-step upwind and reversed samples of historical errors using current forecast geopotential gradients. This is a directional proxy only.
* Extend day-five fine temperature coverage for direct training on matched dates. Evaluate on all test cells. Preserve the earlier transfer experiment.

## Follow-up on sample size

After running the first period, add a same-period thinning test. Use 37 evenly spaced whole days from each of the two longer training periods, retaining the first and last day. Recompute normalization, fixed combination and both networks. Preserve the full history available at every issue, validation dates and test cases. This manipulates labeled training density while keeping the span and test weather fixed. Report the difference of spatial penalties as a paired contrast.
