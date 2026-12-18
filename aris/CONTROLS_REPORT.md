# Fourth iteration and response to the spatial modeling review

[Paper](../paper/Adaptive-Weather-Fusion.pdf) · [Control design](CONTROLS_PLAN.md) · [Scores](../results/control-scores.csv) · [Paired contrasts](../results/control-deltas.csv) · [Training diagnostics](../results/control-diagnostics.csv)

## Spatial capacity, activation scale and sample size

The paper now limits conclusions to the tested estimators, leads and grids. Figure 2 compares two spatial scales with the local network. Section 5.4 and Supplements I–K distinguish four factors.

- **Optimization.** JointReg and SpaceReg use AdamW with weight decay 0.01 and an input multiplier of sqrt(12 / active channels). The multiplier equals one for JointReg. Separate SpaceScale and SpaceDecay runs let us assess each change. Scaling accounts for most of the observed improvement to the day-five geopotential spatial model. The regularized spatial versus local difference of +0.120 m² s⁻² has an interval from −0.078 to +0.321.
- **Activation statistics.** Initial variance ratios are about 2.3 for temperature and 1.8 for geopotential. A 5.5-fold increase in active inputs does not imply an equal increase in variance. Table 20 reports the proportion with absolute preactivation above two. This is a diagnostic threshold. The scaling control can also reduce the variance below that of the local model.
- **Fitting versus generalization.** Unregularized Space lowers training-probe RMSE and increases test RMSE in all six day-five field/period comparisons. This is consistent with overfitting. Reducing training density within a fixed date span does not consistently increase the spatial penalty. Table 21 reports a follow-up using 74 retained labeled starts and full eligible history.
- **Lead and resolution.** Both coarse variables use day-one and day-three retraining. For day-five temperature, training on the 1.5° grid yields Space minus Joint of +1.145 mK. With input scaling and AdamW the gap becomes +0.632 mK. The last period alone favors SpaceReg over JointReg by 0.518 mK, with a difference interval spanning zero. No individual period is used to select the model.

## Calibration, residual direction and short-range signals

BC uses validation data. We therefore fitted a scalar logit offset for the joint networks on the same validation dates. Member computes a weighted average of the signed member histories with the current gate. This differs from applying historical gates to their corresponding past forecasts. The day-five temperature interval for MemberCal minus JointCal includes zero. Neither calibrated model beats BC in pooled temperature RMSE.

LocalFast and LocalSlow activate the same 15 channels without spatial filters. For temperature their difference is −0.731 mK with a paired 95% interval of −1.598 to −0.075. LocalFast minus Joint is −0.061 mK with an interval of −0.787 to +0.599. The no-feedback comparator changes the interpretation. Immediate feedback represents a timing scenario using the same retrospective reference.

## Directional test

Up and Down select opposite adjacent cells from a forecast-derived geostrophic direction. Both use 15 active channels. Up has lower geopotential RMSE than Space by 0.264 m² s⁻², but the Up minus Down interval spans zero. The direction is a one-step proxy. It cannot establish the benefit of trajectory integration. No future analysis determines the selected neighbor.

## Scope and verification

The extension uses 510 standard fits and 40 thinned fits. The 60 coarse day-five Joint and Space fits repeat the previous comparison. This adds 490 distinct fits to the earlier 1,164. All new intervals are exploratory, paired over the same weather blocks and five seeds. The common archive covers 2020 only. All three providers supply learned forecasts. A physical forecast model and new years remain outside this study.

The ARIS experiment plan and literal evidence records accompany the results. The deterministic audit in src/check_controls.py recomputes scores from issue-level arrays and uses direct bootstrap indexing to verify the reported pooled crossed intervals independently of the aggregation code. These checks are internal. No new external peer review or conference submission is claimed.
