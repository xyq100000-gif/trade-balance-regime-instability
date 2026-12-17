# Replay plan

The archive, publication delays and earlier work on 2025 were known when this exercise was designed. This record describes a retrospective study conducted without external preregistration. The initial choices below precede computing the new score tables.

## Information boundary

Use the US Census Bureau and Bureau of Economic Analysis monthly FT900 archive for reference months from January 2002 to October 2026. Each run starts just after the issue's actual release, with only the Exhibit 1 observations printed by that date. Retain older observations at their most recent value in the monthly archive. Keep the initial January 2000 to December 2001 history from the first issue. This is a specific reproducible information set, which may omit revisions available elsewhere.

Forecast the signed seasonally adjusted balance on goods and services in current USD billions. Score the initial archived figure at horizons 1, 3, 6 and 12 reference months. Measure actual days to publication and to the start of the economic month separately. Re-score identical forecast rows on a common sample using the figure printed 12 monthly releases after the first one. Report any discrepancies with subsequent issues' descriptions of the value originally published.

## Model comparison

Start generating monthly forecasts in January 2005. On the 72 target months in 2012–2017, choose one point rule across all four horizons by mean absolute error, weighting horizons equally. Use the order below to break ties. Compare the same rules on January 2019 to October 2026. The earliest 12-month forecast in this comparison uses the January 2018 issue. No 2018 targets enter the choice of rule. Later releases can update parameters and error histories, while the chosen rule stays fixed.

1. Last available monthly level.
2. The value from twelve months before the target.
3. Three-month mean.
4. Twelve-month mean.
5. Six-month median.
6. An equal blend of the last level and twelve-month mean.
7. The original seasonal ARIMA specification with orders (0,1,2) and (0,0,1) at period 12, fitted on the expanding archive.

Use the original ARIMA specification as a fixed reference, even if the development criterion selects it. Report RMSE and signed bias alongside MAE.

## Prediction intervals

Keep the centre fixed within each comparison. Compare the reference Gaussian 95% interval with the following alternatives for the reference and the chosen centre.

- Absolute errors from the last 60 matured forecasts.
- Absolute errors from the last 36 matured forecasts.
- Errors standardised by the trailing 12-month RMS change in the balance, using the last 60 matured forecasts and each forecast's own scale at issue.

Use the order statistic at rank ceil(0.95 × (n + 1)). A residual matures when the initial estimate for its target becomes available. Use only the same model and horizon. Select one empirical rule on development by mean 95% interval score for the chosen centre. Compare width, coverage and interval score on the same target months. Do not interpret the rank rule as a distribution-free coverage guarantee under serial dependence.

## A separate update closer to release

Where an official Advance Economic Indicators goods balance appears strictly between the previous and current FT900 releases, add the median gap between initial total balances and advance goods balances in the six most recent available pairs. The gap includes services, basis differences and goods revisions. Check 3- and 12-pair alternatives. Without a timely signal, keep the original one-step forecast from the chosen rule. Compare with the unchanged forecast on all months and on timely updates alone. Report the days sacrificed to get the extra information. An update after the close of the economic month is a nowcast of a statistic still to be published.

## Reporting commitments

Keep the difficult periods, unsuccessful alternatives and individual months. Give a separate 2025 path at the December 2024 origin. Subsequent analyses prompted by observed results must be labelled exploratory. Do not attribute forecast errors to a particular policy or event.
