# Adaptive Weather Fusion

**When Do Recent Errors Help Blend Global Weather Forecasts? A Controlled Study of Delayed Verification**

Guoli Wang · English course research report · Revised December 2026

[Read the paper](paper/Adaptive-Weather-Fusion.pdf) · [Forward scores](results/forward-scores.csv) · [Paired intervals](results/forward-ci.csv) · [Window study](results/factorial-scores.csv) · [Revision record](aris/REVISION_REPORT.md)

When verification arrives five days late, how much can recent local errors help combine GraphCast, FuXi and Pangu-Weather? The study separates two uses of past errors. A neural gate changes the weights of the three forecasts according to their relative reliability. A bias correction subtracts a fraction of the recent signed error and can move the blend outside the range of its inputs.

## Main result

| Five-day 2 m temperature forecast | Pooled RMSE (K) |
|---|---:|
| Equal mean | 0.94219 |
| Simplex, fixed weights per lead and period | 0.93640 |
| D, neural weights from location and disagreement | 0.93549 |
| DH5, D with 14 days of delayed local errors | 0.93357 |
| BC, Simplex with signed bias correction | 0.92635 |
| D with the same correction | 0.92613 |
| DH5 with the same correction | 0.92527 |

Across 398 initializations, DH5 improves on D by 1.92 mK with a simultaneous 95% interval of 1.31–2.54 mK. It wins on 160 of 199 dates. Correcting Simplex reduces its error by 10.05 mK. When both neural predictions receive the same correction, the additional gain from local error history is 0.86 mK. This last comparison is exploratory. For 500 hPa geopotential, the pooled DH5 improvement over D survives simultaneous adjustment only at day one.

## Reproduce the analysis offline

The original run used Python 3.12, macOS arm64 and one PyTorch CPU thread. Install the pinned Python dependencies once. From the repository root run

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/test_study.py
python src/test_revision.py
bash reproduce.sh report
~~~

The report command uses the archived per-issue losses and diagnostic records. It recalculates the scores and 5,000 paired circular-block replicates, generates all nine figures and table rows, then checks the new summaries against the losses. This path needs no weather download, GPU or provider model weights. For a quick numerical audit alone run `python src/check_report.py`.

The LaTeX source uses the [CVPR 2026 author kit](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1%28latex%29). A Tectonic installation may need network access on its first compile.

~~~bash
mkdir -p build
tectonic -X compile paper/main.tex --outdir build
~~~

The compiled document is `build/main.pdf`. The text describes the archived run. Narrative numbers and the hardware timing are fixed text. Generated tables and figures use the results in this checkout.

## Refit all models from the public data

~~~bash
bash reproduce.sh all
~~~

This command downloads the [WeatherBench 2 archives](https://weatherbench2.readthedocs.io/en/latest/data-guide.html), aligns initialization and valid times with ERA5, checks fields against their source coordinates, runs eight protocol tests and a smoke fit, then trains the gates and rebuilds the analysis. The 930 distinct fits include 210 original fits, 120 earlier D and DH5 fits, 90 rotated-history controls, and 510 matched window and delay fits. Repeated runs and reused checkpoints are counted once.

Use a fresh checkout for comparisons. The full command overwrites evaluation records and machine-specific timing. The original data cache occupied about 4.2 GiB. Set WB_CACHE to change its location and WORKERS to change download concurrency. Restarting the command reuses cached chunks. Raw forecast fields and reanalysis fields remain with the providers.

## Evaluation design

- All 702 starts are indexed from January 1, 2020 at 00 UTC every 12 hours. The last usable history index is t − 2(h + delay) for lead h and delay in days. The delays simulate data availability.
- On the 64 × 32 grid at 5.625°, the forward tests cover June–July, August–September and October 1–December 16. They contain 122, 122 and 154 starts respectively. For a test beginning at index b we train on [68, b−162) and validate on [b−122, b−40). Both gaps are 40 starts. Earlier outcomes can enter later training after verification.
- Leads are 1, 3, 5, 7 and 10 days. Area-weighted squared errors are pooled across issues before taking the root for each seed. Neural scores average seeds 11, 29 and 47. Simultaneous intervals cover the ten pooled DH5 versus D differences, conditional on fitted models. Secondary intervals are pointwise.
- The original 154-start test includes additional ablations, threshold events and a 240 × 121 temperature transfer at 1.5° on days 1, 5 and 10. The 4 × 4 sensitivity study uses matched training indices [96, 386) for every configuration and control.
- The two earlier periods were added after the original test. These retrospective checks all use 2020. The finer grid covers the same weather. Generalization to other years and station observations remains open.

## Files and conventions

| Files | Contents |
|---|---|
| [fetch.py](src/fetch.py), [prepare.py](src/prepare.py), [check_data.py](src/check_data.py) | Data locations, decoding, pressure selection, time matching and verification |
| [study.py](src/study.py), [expand.py](src/expand.py) | Gate architecture, baselines, training and delayed feedback |
| [diagnostics.py](src/diagnostics.py), [revision_stats.py](src/revision_stats.py), [revision_figures.py](src/revision_figures.py) | Spatial diagnostics, resampling and extended paper assets |
| [forward.npz](results/forward.npz), [factorial.npz](results/factorial.npz) | Per-issue area-weighted MSE, rows by seed and columns by start. Deterministic methods have one row |
| [coefficients.csv](results/coefficients.csv), results/*-training.csv | Validation-fitted coefficients, checkpoint step and validation errors |
| [daily.csv](results/daily.csv), [quintiles.csv](results/quintiles.csv), [area.csv](results/area.csv), [local.npz](results/local.npz) | Daily differences, forecast-range groups, area fractions and map inputs |
| [scores.csv](results/scores.csv), [contrasts.csv](results/contrasts.csv), [tails.csv](results/tails.csv) | Original late-period metrics, intervals and event outcomes |

Use `numpy.load("results/forward.npz")["T_5_DH5"]` for the three day-five temperature loss series. T is temperature in K and Z is geopotential in m² s⁻². Fold indices 0, 1 and 2 follow time order. Fold 3 denotes the pooled score. Block lengths count 12-hour starts. In the files, Debias, DBC and DH5BC correspond to BC, D+BC and DH5+BC in the paper.

## Provenance

The project used the [ARIS Codex skills](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/cc50a8d9471dc39dbda1c6487ffcb65deeda3e96) for research planning, implementation, review, analysis and writing. See the [original review](aris/REVIEW.md), [expanded plan](aris/REVISION_PLAN.md) and [revision state](aris/revision-state.json). ARIS is optional for replication. This course report has no conference acceptance or publication status.
