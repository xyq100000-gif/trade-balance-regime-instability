# Forecasting the next US trade release

A team preparing a briefing has two decisions. It can forecast when the previous monthly report appears, then decide whether a later goods estimate is worth waiting for. Each forecast targets the first reported, seasonally adjusted US balance on goods and services, in current USD billions. A negative balance is a deficit. The analysis does not identify the causes of changes in trade.

## Reproduce or audit

Run these commands from the repository root in a Python environment. The tested version is CPython 3.14.3. The replay uses the compact [public data extract](sources.md) without network access.

```sh
python -m pip install -r requirements.txt
python -m trade_lab --output replay
python scripts/verify.py --results replay --refit
python -m unittest discover -s tests
```

The single replay command refits the models and writes the tables. Omitting `--output replay` writes to `results/`. To recreate just the forecast available on 5 February 2025, run `python -m trade_lab --as-of 2024-12 --output snapshot`. The argument identifies the FT900 reference month. The date in the output identifies when the report appeared. The last snapshot uses the October 2026 issue published on 8 December 2026. Its future outcomes are unscored.

The standalone verifier imports no forecasting code. It uses source dates, numbers and exported predictions to rebuild the simple benchmarks, interval bounds, key score tables and deadline decisions. The optional `--refit` flag reconstructs two histories in keyed maps and refits all 524 models through the lower-level SARIMAX interface. Both implementations use the statsmodels state-space engine. The unit tests change inaccessible data, simulate delayed releases and repeat model selection on an earlier prefix.

## The clock and the archive

Each monthly FT900 issue contains a rolling Exhibit 1 table. The first issue here, January 2002, supplies the series from January 2000. Each new publication overwrites the months it prints. Older values remain at their last observed monthly-table vintage. Separate annual files can revise even earlier history. The ledger therefore represents the information from these monthly issues only.

At origin t, estimate one path immediately after its published release. Horizon h is the distance from reference month t to target month t+h. Calendar notice to the next release and time to the start of the target month are separate quantities. All lead times subtract calendar dates in US Eastern time. A day-end decision followed by a release the next morning counts as one calendar day, even though less than 24 hours have passed.

| Horizon | Before target month | During month | After month ended | Median days to publication |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 94 | 29 |
| 3 | 89 | 5 | 0 | 91 |
| 6 | 94 | 0 | 0 | 182 |
| 12 | 94 | 0 | 0 | 365 |

All one-step predictions are nowcasts of an unpublished statistic. A 12-step forecast has a median 300 days before the target month starts. The release lags come from [the actual calendar](../results/timing.csv).

## Model selection and scoring

The [initial design](design.md) preceded the new score tables. Earlier work had already examined 2025. The exercise is retrospective, and the [follow-up checks](extension_plan.md) were prompted by results.

- Refit every monthly origin from January 2005 to October 2026. The early forecasts supply dated errors.
- Compare seven rules on the 72 target months in 2012–2017 at horizons 1, 3, 6 and 12. Minimise the mean absolute error (MAE) across all 288 forecasts. The earliest evaluation forecast uses the January 2018 issue. It follows the final development outcome.
- Hold the selected rule fixed and update its inputs. Use 94 common target months from January 2019 to October 2026 for every horizon. The 376 forecasts share 94 outcomes. Count a target once per horizon in pooled scores.
- Define error as forecast minus observed balance. Positive bias means the forecast is too high, which understates a deficit. Root mean squared error (RMSE) gives greater weight to large misses.

The rules use the latest balance, the same month a year earlier, trailing means of three or twelve months, the six-month median, an equal blend of the last level and twelve-month mean, or an expanding SARIMA(0,1,2) × (0,0,1) at period 12. SARIMA uses no drift and Gaussian maximum likelihood. All 262 primary fits converged with L-BFGS. Its native uncertainty conditions on fitted parameters.

The six-month median won development with MAE 3.51. In evaluation its MAE was 14.18, above SARIMA at 13.07. The blend scored 13.06. The paired 12-month-block range for blend minus SARIMA MAE spans −1.12 to 0.93. The tiny observed advantage is an unreliable basis for switching models. See [point scores](../results/point_scores.csv) and [paired differences](../results/paired_ranges.csv).

## Does recalibration buy useful coverage?

For a forecast issued at t, the latest eligible error has target t and origin t−h. Its first-reported outcome is already public. Calculate residuals from each earlier forecast as originally produced, always within a model and horizon. Later revisions cannot update this error pool.

For n historical absolute errors, take ordered value number ceil(0.95 × (n+1)) as a symmetric radius. Compare n = 36 and 60. The scaled rule divides each past error by the RMS of the 12 monthly changes available at its own origin, then multiplies the selected radius by the current scale. Select by the development interval score around the chosen median. This selected the 36-error rule. Also apply it to the fixed SARIMA reference to isolate the change in interval construction.

The [95% interval score](https://search.r-project.org/CRAN/refmans/scoringutils/html/interval_score.html) is width plus 40 times the distance outside the interval. Inside it, only width counts. Lower scores are preferable. Each interval concerns one month, with no claim of simultaneous coverage for a full path.

| Same SARIMA points | Hits out of 376 | Mean width | Mean interval score |
| --- | ---: | ---: | ---: |
| Native Gaussian | 258 | 27.34 | 206.05 |
| Last 60 errors | 305 | 43.76 | 140.28 |
| Last 36 errors | 334 | 63.62 | 113.01 |
| Scaled 60 errors | 336 | 102.42 | 142.98 |

The 36-error rule uses the sample maximum. At horizon 1 it covered 89 of 94 outcomes. At horizon 12 it covered 75 of 94. Across all horizons it still missed 36 balances below its lower bound and six above. A 39-error signed range balanced the two tails but missed 73 outcomes overall. Changing the window also changes the discrete rank. [Rank checks](../results/rank_sensitivity.csv) compare two rules at the same sample size. Serial dependence and changing variance make [exchangeability](https://arxiv.org/abs/2202.13415) doubtful, so these rolling ranks carry no distribution-free coverage guarantee here.

## Waiting for the advance report

A second, later decision becomes possible when the Census Bureau reports a preliminary goods balance. It has a different basis and excludes services. For each published pair, calculate the first FT900 total minus the corresponding advance goods balance. Add the median of the latest six available gaps to the new goods figure. This adjusts for services, basis differences and revisions together.

Only accept a signal strictly after the previous FT900 and before the target release. Seven evaluation months had no advance report. December 2025 had both releases at the same time. All eight keep the earlier forecast. A simultaneous pair becomes available for later training. There is no synthetic replacement value.

On the 86 timely updates, MAE went from 10.89 to 1.36 while median notice fell from 30 to 7.5 days. Across all 94 months, MAE went from 10.70 to 1.98. The three-gap sensitivity scored 1.92. It did not replace the specified six-gap rule. The [update ledger](../results/updates.csv) records dates and the six pair months used.

In a follow-up, use the maximum absolute error of the latest 19 completed timely six-gap forecasts for the new radius. The eight fallbacks retain the original interval. Across 94 targets, hits rose from 89 to 91 and mean width fell from 55.20 to 14.09. This [later interval](../results/update_interval_scores.csv) uses more recent information.

## A fair comparison at a common deadline

At the end of day 25, 28 or 30 after the target month ends, use only reports already public in US Eastern time. Compare a history-only forecast and its update on the same date. When available, the six-gap estimate replaces the original forecast. Both updated policies therefore give identical predictions on signal days. They differ in their fallback when no advance estimate is available. All target releases in this sample occurred after day 30.

| Day | Available signals | Median days left | SARIMA MAE | Updated SARIMA MAE | Selected median MAE | Updated median MAE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 9 | 11 | 8.37 | 7.95 | 10.85 | 10.39 |
| 28 | 60 | 8 | 8.34 | 5.07 | 10.85 | 5.35 |
| 30 | 85 | 6 | 8.10 | 2.32 | 10.86 | 2.17 |

On day 28 the update improved 51 SARIMA errors, worsened nine and left 34 unchanged. Five decisions used a two-step forecast because the preceding month's issue had yet to arrive. On 28 February 2019, for instance, November 2018 was the last available FT900. [Decision rows](../results/deadlines.csv) expose these exceptions. The preferred cutoff depends on the value of earlier notice.

## Can the same update go out earlier?

This is an exploratory comparison added after inspecting the deadline results. If the signal arrives by the cutoff, dispatch the six-gap estimate on its publication date. Otherwise wait until the cutoff and use the most recent history available then. The paired gaps were frozen when the signal arrived, so dispatch changes no point prediction. This assumes same-day processing, including weekends at the cutoff. Notice counts calendar days until the target publication, measured retrospectively. The policy does not need its future date.

| Cutoff | Earlier briefs | Total calendar days gained | Median notice, fixed → prompt | With at least a week, fixed → prompt |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 3 | 3 | 11 → 11 | 94 → 94 |
| 28 | 38 | 74 | 8 → 8 | 73 → 88 |
| 30 | 77 | 211 | 6 → 8 | 34 → 78 |

Prompt dispatch changes the trade-off. The day-30 policy with SARIMA fallback gives 78 briefs at least a week before the first figure, ten fewer than day 28. Its MAE is 2.32 versus 5.07. No cost was assigned to a shorter lead.

For a sensitivity check, omit one calendar year of **target scores** at a time, leaving all historical inputs and forecasts intact. The day-28 SARIMA reduction in MAE ranges from 32.31% to 49.07% across eight omissions, versus 39.17% overall. Excluding 2025 gives the high end of the range. The 34 fallback months account for 83.4% of total updated absolute error. April 2025 alone missed by 74.15 on day 28. The advance estimate arrived on day 30. A poor result in an unavailable-signal month cannot be corrected by improving a bridge that never ran.

The [dispatch and year summaries](../results/notice.csv) include the ten observed months of 2026. The omitted-year checks measure concentration of errors within this archive. They give no independent out-of-sample confidence interval. The standard-library verifier reconstructs all 102 summaries from publication dates and paired outcomes.

## Separating revisions from forecast skill

**Change the scored outcome.** Hold forecasts fixed for the 82 target months with a 12-issue follow-up. Compare the original figure with the balance printed 12 monthly reports later. The elapsed time ranges from 321 to 407 days. The mean absolute revision is 2.15. Across 328 identical forecasts, SARIMA MAE changes from 11.62 to 10.94. Neither figure represents a permanent final value.

**Change the historical inputs.** Retain January 2002's initial history, then append first reports without updating older months. Refit and score against the same initial outcomes. [Using monthly revisions](../results/training_vintages.csv) changes the average SARIMA prediction by 2.00 in absolute terms. Its pooled MAE falls from 13.32 to 13.07, while the median rule's rises from 14.02 to 14.18.

**Hold the origin fixed.** The [2025 path](../results/case_2025.csv) uses December 2024 information released on 5 February 2025. January was over. The 12 predictions have different horizons and a single fit. SARIMA's MAE was 33.22 against first reports, 33.41 against the February 2026 issue and 30.18 against the June 2026 issue. The Gaussian interval covered two, one and two months respectively. The forecast never changed.

For the paired sensitivity ranges, average each contrast within target month before resampling circular blocks of 12 or 24 months. Use 5,000 draws per block length and seed 7021. The ranges describe variation over this archive. A few abrupt changes, overlapping horizons and few long blocks limit generalisation.
