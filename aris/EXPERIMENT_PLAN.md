# Frozen main comparison

Use all 702 FuXi starts from 2020, at 00 and 12 UTC. Match GraphCast and Pangu at the same times and ERA5 at the valid time. Focus on days 1, 3, 5, 7 and 10. Use the official 64 by 32 grid for T2m and Z500. Check transfer of T2m at days 1, 5 and 10 to the 240 by 121 grid without retraining.

Use half-open ranges with two starts per day. Use 68:386 for fitting, 426:508 for validation and 548:702 for testing. Reserve enough history for a 28-start window and the maximum 20-day combined forecast and verification delay. Restrict every feature to information available under the simulated lag. Apply a 40-start gap between each pair of splits.

Primary comparison is the difference in test RMSE between a gate with disagreement and local history (five-day lag) and the identical gate without history. Compare against the single forecasts, equal mean, training inverse RMSE, lead-specific simplex least squares and rolling inverse RMSE. Remove features and vary lag to one and ten days. Compare same-seed fits over three seeds. Report paired circular seven-day block intervals by issue time. Also check hot and cold temperature thresholds by month, UTC slot and grid cell using 1991 through 2019. Results are exploratory with one short holdout.

## Secondary checks added during the run

After inspecting early short-lead logs, add two benchmarks (a sum-to-one affine stack allowing negative coefficients and a spatial gate with a 3 by 3 disagreement patch) and a frozen-parameter latency check. The latter feeds one- and ten-day history into the same five-day gate. This distinguishes input staleness from retraining. Keep these analyses secondary. Do not change the primary models, temporal splits or tuning. Use 3- and 14-day blocks to check the interval sensitivity.
