"""Dispatch a completed signal promptly and stress-test the reporting calendar."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean, median


def saved_days(row):
    """Use only the signal date if observed by the cutoff. No signal means wait."""
    if row["days_remaining"] < 1:
        raise ValueError("The first publication must be after the deadline")
    if row["signal_date"] is None:
        if row["history"] != row["updated"]:
            raise ValueError("A missing signal must retain the historical forecast")
        return 0
    days = (row["cutoff"] - row["signal_date"]).days
    if days < 0:
        raise ValueError("Signal is not available by the reporting deadline")
    return days


def score(rows, sample, year):
    days = [saved_days(r) for r in rows]
    lead = [r["days_remaining"] for r in rows]
    prompt = [a + b for a, b in zip(days, lead)]
    hist = [abs(r["history"] - r["first"]) for r in rows]
    err = [abs(r["updated"] - r["first"]) for r in rows]
    baseline, updated = fmean(hist), fmean(err)
    return dict(day=rows[0]["day"], model=rows[0]["model"], sample=sample, year=year,
                n=len(rows), signals=sum(r["signal_date"] is not None for r in rows),
                early=sum(x > 0 for x in days), calendar_days_saved=sum(days),
                deadline_median=median(lead), prompt_median=median(prompt),
                deadline_week=sum(x >= 7 for x in lead), prompt_week=sum(x >= 7 for x in prompt),
                history_mae=baseline, updated_mae=updated,
                reduction_pct=100 * (1 - updated / baseline) if baseline else None,
                fallback_abs_error_sum=sum(e for r, e in zip(rows, err) if r["signal_date"] is None))


def stress_test(rows):
    """Drop years only from the score. Keep the forecasts and available history."""
    groups = defaultdict(dict)
    for r in rows:
        group = groups[r["day"], r["model"]]
        if r["target"] in group:
            raise ValueError("Duplicate target, model and deadline")
        group[r["target"]] = r
    for _, group in sorted(groups.items()):
        yield score(list(group.values()), "all", None)
        years = sorted({int(t[:4]) for t in group})
        for year in years:
            keep, drop = [], []
            for t, r in group.items():
                (keep if int(t[:4]) == year else drop).append(r)
            yield score(keep, "year", year)
            if drop:
                yield score(drop, "omit", year)
