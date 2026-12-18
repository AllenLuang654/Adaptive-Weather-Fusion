# Review response and evidence

[Revised paper](../paper/Adaptive-Weather-Fusion.pdf) · [Experiment plan](SPATIAL_PLAN.md) · [Scores](../results/spatial-scores.csv) · [Intervals](../results/spatial-ci.csv)

## What changed

| Question raised by the review | Experiment and evidence | Finding |
|---|---|---|
| Does the pointwise gate miss useful spatial information? | Section 3 and Figure 1 define two scales of directional and neighborhood filters. Section 5 and Tables 14–15 compare Joint, Current and Space. | At day five, adding spatial history to the current-field filters increases RMSE by 0.574 mK for temperature and 0.228 m² s⁻² for geopotential. Fixed filters do not track air parcels. |
| Does error sign matter? | Signed and Unsigned share input layout and a convex head. Joint activates the conditional residual. | The temperature interval for sign alone spans zero. Enabling the residual saves 6.178 mK relative to Signed. Joint trails the original corrected gate by 2.040 mK. |
| Is Simplex correction too strong for DH5? | [Calibration](../results/calibration.csv) refits only the amplitude on validation errors of the frozen network. | All three mean temperature fractions decrease. Pooled temperature error increases by 0.268 mK. Test evidence does not establish that overcorrection caused the original rankings. |
| Would a newly verified one-day forecast help? | Fast and Slow use the same spatial model with a single short-range error triplet verified at the issue time or five days earlier. | The temperature advantage of Fast over Slow has a crossed 95% interval of −0.962 to 0.140 mK. Both scenarios use retrospective ERA5 values. |
| Is improvement caused by loss of spatial detail? | Table 16 compares adjacent-cell contrast and error. Tables 3 and 10 include BC and DH5+BC. | At day five on the 1.5° grid, BC retains 94.72% of reference contrast versus 94.61% for Simplex. The corrected model also has smaller edge error. These are grid increments, without spectral decomposition. |
| How robust are small gains to training randomness? | Figure 3 and Table 15 show 5,000 paired weather-only and weather/seed draws for the day-five study. | The DH5+BC advantage over corrected Simplex is uncertain across five seeds. The original three-seed comparisons are preserved separately. |

## Boundaries

The study uses the same three AI systems and 2020 common archive. Multiple years, retraining at 1.5°, a physical forecast member, other variables, wind-driven warping and operational analysis streams remain outside this revision. The two-scale filters have a fixed grid geometry. Activating features changes the effective capacity. All extensions are retrospective. The signed and anonymized renderings use the same scientific content. The public repository and its revision history identify the author.

## Verification record

The ARIS Codex workflow used the project experiment plan, a fresh same-family paper claim audit and deterministic evidence checks. The reviewer checked the 270 training records, aggregates, event rows, edge scores and calibration. The audit flagged double rounding in two places, ambiguity about the crossed intervals and scope in the conclusion. The manuscript uses the underlying unrounded estimates and states which comparisons involve five seeds. The review is provisional and has no external endorsement.

The 930 earlier fits include three seeds for D and DH5 in each of three periods and both variables at day five. Repeating those 36 fits in the new 270 leaves 234 additional configurations and 1,164 distinct fits. The separate validation calibration replays identical networks. These replays and smoke tests are excluded from the count.
