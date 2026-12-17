# Exploratory checks

These checks were specified after viewing the first set of point, interval and update scores. They do not change the development choices.

## What can I use by a fixed deadline?

The advance comparison gives the later method more information and fewer days of notice. Score both rules at a common cutoff, using calendar days 25, 28 and 30 after the end of each target month. Define the cutoff at the end of the US Eastern day. The official first publication had not occurred by day 30 anywhere in this evaluation period. Count signals available by each cutoff. If the usual previous monthly issue has not appeared, use the latest one then available. Never carry an older advance estimate forward as if it covered the target. Use the six-pair median for updates. The extra sensitivity checks keep the same inputs and substitute SARIMA for the selected fallback.

## Is the side of a miss predictable?

The principal symmetric intervals had more misses on the negative side. For a diagnostic comparison, use the smallest and largest signed actual-minus-forecast error in the last 39 mature forecast errors, allowing each bound to extend at least to the centre. Under exchangeability with no ties the central range of 39 past values covers 38 of 40 possible ranks. Serial dependence and changing variance can break that argument. Inspect both sides, width and interval score before deciding whether the method helped.

## Which data revisions matter?

Keep the score-vintage comparison in the initial design. Separately fit models with the initial January 2002 history followed by first reports only. Contrast those forecasts with the main monthly revision ledger against identical first-release outcomes. This isolates a change to the inputs. It does not require an analyst to know future revisions.

## How fragile are the contrasts?

Compare a small number of paired score differences with circular moving blocks of 12 and 24 target months. For comparisons involving all horizons, resample the mean per target so that the four horizons for each outcome stay together. Use 5,000 draws at each block length, with a fixed seed. Report ranges descriptively given the limited number of long blocks, abrupt changes and overlap.

## Follow-up on uncertainty

The first round showed large width changes and a directional imbalance in misses. Compare a 39-error absolute rule with the 39-error signed range to hold sample size fixed. The 36-error absolute rule uses a sample maximum, while the 39-error absolute rule uses the second largest value. This check was added after the signed comparison.

For the event-driven six-pair update, collect the latest 19 earlier timely update errors whose FT900 targets have arrived. Use their largest absolute error as a symmetric half-width. This is the smallest sample permitting the chosen 95% rank convention without an infinite bound. If the signal is absent or simultaneous, keep the original point and its 36-error interval. Keep the timing caveat in this comparison.

## Dispatch and calendar sensitivity

This diagnostic was added after viewing the deadline results, including the large errors in 2025. Reuse the six-gap forecast as soon as its inputs are known. If no advance is available, wait until the chosen cutoff to use the latest available monthly history. Measure both the median notice and the count of briefs available a week before publication. Remove each target year in turn from scoring to show how it affects apparent improvement. Retain published inputs from that year when they were known at the time of later decisions.
