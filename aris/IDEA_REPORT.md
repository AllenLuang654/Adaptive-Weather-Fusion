# Can recent errors improve a forecast blend?

The starting survey by Guoli Wang reported that GraphCast and FuXi switch rank between days 5 and 10 in aggregate 2020 scores. Ranking changes motivate a lead-specific baseline. They supply no evidence of incremental value for a contextual gate.

## Candidate selection and novelty check

1. Test the value of recent local errors under controlled delays. Selected because each feature can be held out on the same weather cases.
2. Fit an unconstrained spatial residual network. Deferred because TaiJi (arXiv 2609.31972) already studies state-conditioned weights and additive corrections and the two operations obscure attribution.
3. Compare station-level corrections. Deferred because station matching and representativeness would change the verification target.

Prior art includes Raftery et al. (2005) on ensemble calibration, Flaspohler et al. (2021) on delayed feedback and TaiJi on neural combination. No priority claim is made for learned weights or delayed feedback. The contribution sought is a matched comparison of disagreement and delayed local verification in a three-model medium-range archive.

A fresh same-family Codex reviewer recommended proceeding as an empirical study, with identical dates, a warm-up period, lagged split boundaries, and paired blocks. This review is provisional. It is not external peer review.
