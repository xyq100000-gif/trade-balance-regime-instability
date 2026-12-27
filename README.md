# US trade forecasts | What could the team know by day 28?

A monthly briefing is due four weeks after the month ends. The first official US balance on goods and services is still unpublished. If a preliminary goods report is available, how much can it improve the estimate?

Across **94 months**, using the preliminary report when available cut mean absolute error from **$8.34bn to $5.07bn** against the same-day SARIMA benchmark. This **39.2% reduction** concerns a completed month. The first total arrived a median of eight days after the deadline.

[Four-page study](reports/Case_Study.pdf) · [Download the bilingual explorer](https://github.com/xyq100000-gif/trade-balance-regime-instability/raw/refs/heads/main/index.html) · [Methods](docs/methods.md) · [Source archive](docs/sources.md)

Open the downloaded **index.html** in a browser. Inspect any of 94 calendar entries, switch the deadline or the fallback, and export the evidence. Try April 2025 on days 28 and 30. Switch to **中文** for Chinese. All calculations in the viewer run offline.

![Day-28 US trade briefing with the January 2025 publication sequence and the three historical deadlines](reports/dashboard.png)

## When is a correction worth sending?

[Revision budget study](studies/revision-budget/) — A policy allowing one correction per calendar quarter reduced mean absolute error by 24.0% in a 46-month replay. Grouping by the month being estimated instead changed five decisions.

## What changed at the deadline?

Take the preliminary goods balance and add the median gap between the first total and the advance balance over six previously published pairs. The gap absorbs services, basis differences and revisions. With no timely signal, keep the estimate from the latest available monthly report. The deadline is measured in calendar days after month end.

| Deadline | Signals available | Median notice | History-only MAE | Updated MAE | At least a week of notice if sent promptly |
| --- | ---: | ---: | ---: | ---: | ---: |
| Day 25 | 9 | 11 days | 8.37 | 7.95 | 94 / 94 |
| **Day 28** | **60** | **8 days** | **8.34** | **5.07** | **88 / 94** |
| Day 30 | 85 | 6 days | 8.10 | 2.32 | 78 / 94 |

Errors are in current USD billions. Median notice uses the fixed deadline. Prompt delivery sends the estimate as soon as the signal arrives, or on the deadline if it never comes. This assumes same-day processing. [Deadline comparison](results/deadline_scores.csv) · [Dispatch and year checks](results/notice.csv)

- **51 smaller errors, nine larger, 34 unchanged** on day 28. Five decisions required a two-step forecast because the usual preceding issue had yet to appear. The 34 fallbacks account for 83.4% of the remaining absolute error. [Full decision ledger](results/deadlines.csv)
- **April 2025** had the largest day-28 miss. The advance figure arrived on 30 May, cutting absolute error from 74.15 to 1.84 at the later deadline. Across the archive, omitting one target year at a time from scoring leaves a day-28 MAE reduction of 32.3% to 49.1%. These are retrospective checks. [Publication dates](results/updates.csv)

## What did the earlier forecasts get wrong?

The [monthly archive](docs/sources.md) contains numbers from 298 FT900 issues and 117 advance reports from the US Census Bureau and the Bureau of Economic Analysis. Each forecast uses information in the monthly tables available when it was issued. The target is the initial seasonally adjusted balance, from January 2019 through October 2026. The archive ends with the publication on 8 December 2026.

1. **Model choice changed with time.** The six-month median led seven rules in 2012–17. Its later pooled MAE was 14.18 versus 13.07 for SARIMA. Steps 1, 3, 6 and 12 share 94 targets. All 94 one-step predictions came after the target month had ended. These forecasts precede the advance-update experiment. [Model scores](results/point_scores.csv) · [Timing](results/timing_summary.csv)
2. **Wider intervals still missed.** Keeping SARIMA points fixed, using the maximum of the last 36 eligible absolute errors raised coverage from 68.6% to 88.8%. Mean width increased from 27.34 to 63.62. The nominal level was 95%. [Interval evaluation](results/interval_scores.csv)
3. **Revisions moved the score.** For 82 months with follow-up, the same SARIMA forecasts scored 11.62 against first totals and 10.94 against balances printed 12 issues later. Either figure can change again. [2025 example](results/case_2025.csv) · [Effect of training revisions](results/training_vintages.csv)

The [initial design](docs/design.md) and [follow-up questions](docs/extension_plan.md) separate the original comparisons from later investigations. See the [latest unscored snapshot](results/snapshot.csv) for an example of the output available at one release date.

## Reproduce the evidence

Use Python 3.14 in a fresh environment. The checked Windows run used CPython 3.14.3. After installation, the commands below work offline.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m trade_lab --output replay
.\.venv\Scripts\python.exe scripts/verify.py --results replay --refit
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe presentation/build.py
```

On macOS or Linux use `python3.14` and `.venv/bin/python`. The verifier reconstructs the dates, eligibility, 564 decisions and 102 dispatch summaries independently of the forecasting package. The optional `--refit` step runs a second implementation of 524 fits through the same statsmodels state-space engine. To see the forecast available on 5 February 2025, run `python -m trade_lab --as-of 2024-12 --output snapshot` in the environment.

The final command rebuilds the bilingual viewer in memory and compares it to the published HTML. Add `--out preview.html` to write a new file. For optional interface tests, make Playwright 1.62.1 available to Node.js and run `node presentation/check.cjs runs/browser` with Edge or set `BROWSER_PATH` to a Chromium executable. The [print source](presentation/brief.html) is a fixed narrative snapshot. Use A4, no margins and background graphics.

## Project history

The earlier project examined SARIMA instability and the 2025 path. The new study reconstructs the monthly information set from official publications. It uses a different data extract and scoring protocol. The 2025 outcomes were already known when this follow-up began.

[Original study](https://github.com/xyq100000-gif/trade-balance-regime-instability/tree/archive-v1-trade-study) · [Original commit](https://github.com/xyq100000-gif/trade-balance-regime-instability/commit/09060086447d98b0d13c86c935eb6a05bc25b0e1)

