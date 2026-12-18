# Revision record

The [revision plan](REVISION_PLAN.md) extends the original October–December comparison after its results were known. The earlier plans, claims, evidence and review files describe the first version. The revision adds 23 references, two earlier periods, rotation and bias controls, window and delay refits and local diagnostics. The PDF has 32 cited entries, nine figures and thirteen tables including the supplement.

## Interpretation

The comparison of DH5 and D holds architecture and training cases fixed within a fold. It measures the effect of making a delayed error history available during fitting and inference. The 180° rotation retains time and latitude but changes the local setting. Bias correction is stronger than changing the weights for day-five temperature. The common-correction analysis was added after observing that result. Its comparisons are exploratory. Adding the correction left the pre-existing per-issue loss series unchanged.

## Review and verification

The ARIS workflow used Codex as executor. A same-family review of the temporal protocol and implementation found no future-outcome leakage and gave a provisional assessment. The subsequent claims review checked key numbers and flagged documentation of replication. It reached its usage limit before a final verdict. The revised README and report command cover both the forward and sensitivity experiments. No independent review or acceptance is claimed.

Eight unit tests cover time boundaries, features, weights, rotation, validation and lag interventions. The diagnostic run checked the original per-issue scores for the two gates at all thirteen variable, grid and lead combinations. The [report audit](../src/check_report.py) checks distinct fit identifiers, 400 forward score entries, paired differences, the ten simultaneous interval centers, 160 matched window comparisons and 199 daily outcomes. The [ARIS evidence file](revision-evidence.json) records twelve literal table checks. Presence checks alone cannot establish the interpretation of a claim.

The released records contain forecast errors and derived summaries. Rebuilding figures from them does not retrain a network. The full-data command in the README performs training. See [the state file](revision-state.json) for the distinction between finished work and provisional review.
