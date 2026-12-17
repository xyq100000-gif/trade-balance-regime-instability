"""Target-aligned score tables. Future outcomes enter here, after fitting."""

from __future__ import annotations

from collections import Counter
from statistics import fmean, median

from .calibration import (DEVELOPMENT, EVALUATION, RULES, Z95, Choice,
                          band, interval_metrics, point_metrics)
from .models import HORIZONS, MODELS, Path
from .panel import Panel, label, month, start

ALL = ("all", *HORIZONS)
EMPIRICAL = (*RULES, "signed39")


def path_rows(paths):
    for t, path in paths.items():
        for h in HORIZONS:
            yield dict(origin=label(t), issued=path.issued, target=label(t + h),
                       horizon=h, observations=path.observations, rms12=path.scale,
                       **{m: path.point(m, h) for m in MODELS},
                       sarima_se=path.sigma[h - 1], optimizer=path.optimizer,
                       warnings="|".join(path.warnings))


def outcome_rows(panel):
    for t, issue in panel.issues.items():
        older = panel.issues.get(t + 12)
        after12 = older.reported(t) if older else None
        yield dict(target=label(t), released=issue.released, first=issue.first,
                   released_plus12=older.released if older else None,
                   plus12=after12, revision=after12 - issue.first if older else None)


def actual(panel, t, age=0):
    return panel.issues[t + age].reported(t)


def lead_rows(panel, paths):
    for h in HORIZONS:
        for t in EVALUATION:
            issued = paths[t - h].issued
            released = panel.issues[t].released
            if released <= issued:
                raise ValueError("An evaluation target was already public")
            status = ("before_start" if issued < start(t)
                      else "within_month" if issued < start(t + 1) else "after_close")
            yield dict(target=label(t), horizon=h, origin=label(t - h), issued=issued,
                       released=released, days_to_start=(start(t) - issued).days,
                       days_to_release=(released - issued).days, stage=status)


def lead_summary(leads):
    for h in HORIZONS:
        rows = [r for r in leads if r["horizon"] == h]
        counts = Counter(r["stage"] for r in rows)
        days = [r["days_to_release"] for r in rows]
        yield dict(horizon=h, n=len(rows), before_start=counts["before_start"],
                   within_month=counts["within_month"], after_close=counts["after_close"],
                   median_days_to_start=median(r["days_to_start"] for r in rows),
                   min_days_to_release=min(days), median_days_to_release=median(days),
                   max_days_to_release=max(days))


def samples(panel):
    common = [t for t in EVALUATION if t + 12 in panel.issues]
    return (("development", DEVELOPMENT, 0), ("evaluation", EVALUATION, 0),
            ("matched_first", common, 0), ("matched_plus12", common, 12))


def cases(targets, h):
    return [(t, k) for t in targets for k in (HORIZONS if h == "all" else (h,))]


def point_scores(panel, paths):
    for sample, targets, age in samples(panel):
        for h in ALL:
            rows = cases(targets, h)
            for m in MODELS:
                errors = [paths[t - k].point(m, k) - actual(panel, t, age) for t, k in rows]
                yield dict(sample=sample, horizon=h, model=m, **point_metrics(errors))


def make_bands(panel: Panel, paths: dict[int, Path], choice: Choice):
    """Compute each band once, independent of which outcome vintage will score it."""
    models = tuple(dict.fromkeys(("sarima", choice.point)))
    return {
        (t, h, m, rule): band(panel, paths, t - h, h, m, rule)
        for targets in (DEVELOPMENT, EVALUATION)
        for t, h in cases(targets, "all")
        for m in models
        for rule in (("gaussian", *EMPIRICAL) if m == "sarima" else EMPIRICAL)
    }


def band_rows(paths, bands):
    for t, h, m, rule in bands:
        if rule != "errors60":
            continue
        row = dict(target=label(t), horizon=h, origin=label(t - h), model=m,
                   point=paths[t - h].point(m, h), latest_error_target=label(t - h))
        for method in ("gaussian", *EMPIRICAL):
            obj = bands.get((t, h, m, method))
            row[f"{method}_lo"] = obj.lower if obj else None
            row[f"{method}_hi"] = obj.upper if obj else None
        yield row


def interval_scores(panel, bands):
    rules = list(dict.fromkeys((m, rule) for _, _, m, rule in bands))
    for sample, targets, age in samples(panel):
        for h in ALL:
            rows = cases(targets, h)
            for m, rule in rules:
                pairs = [(bands[t, k, m, rule], actual(panel, t, age)) for t, k in rows]
                yield dict(sample=sample, horizon=h, model=m, rule=rule, **interval_metrics(pairs))


def year_scores(panel, paths, bands, choice):
    for year in sorted({t // 12 for t in EVALUATION}):
        targets = [t for t in EVALUATION if t // 12 == year]
        for h in ALL:
            rows = cases(targets, h)
            raw = [(bands[t, k, "sarima", "gaussian"], actual(panel, t)) for t, k in rows]
            cal = [(bands[t, k, "sarima", choice.interval], actual(panel, t)) for t, k in rows]
            a, b = interval_metrics(raw), interval_metrics(cal)
            yield dict(year=year, horizon=h, n=len(rows),
                       sarima_mae=fmean(abs(paths[t - k].point("sarima", k) - actual(panel, t))
                                        for t, k in rows),
                       gaussian_coverage=a["coverage"], calibrated_coverage=b["coverage"],
                       gaussian_width=a["mean_width"], calibrated_width=b["mean_width"],
                       gaussian_score=a["interval_score"], calibrated_score=b["interval_score"])


def case_2025(panel, paths):
    """One fixed forecast path. Horizons vary within this table."""
    origin = month("2024-12")
    path = paths[origin]
    for h in range(1, 13):
        t = origin + h
        center = path.point("sarima", h)
        half = Z95 * path.sigma[h - 1]
        yield dict(target=label(t), horizon=h, origin=label(origin), issued=path.issued,
                   released=panel.issues[t].released, first=actual(panel, t),
                   ft900_2602=panel.issues[month("2026-02")].reported(t),
                   ft900_2606=panel.issues[month("2026-06")].reported(t),
                   ft900_2610=panel.issues[month("2026-10")].reported(t),
                   seasonal=path.point("seasonal", h), sarima=center,
                   gaussian_lo=center - half, gaussian_hi=center + half)


def case_scores(rows):
    for v in ("first", "ft900_2602", "ft900_2606", "ft900_2610"):
        for m in ("seasonal", "sarima"):
            errors = [r[m] - r[v] for r in rows]
            hits = sum(r["gaussian_lo"] <= r[v] <= r["gaussian_hi"] for r in rows)
            yield dict(outcome=v, model=m, **point_metrics(errors),
                       gaussian_hits=hits if m == "sarima" else None)


def snapshot(panel, paths, choice):
    origin = max(panel.issues)
    for h in HORIZONS:
        for m in dict.fromkeys((choice.point, "sarima")):
            estimate = band(panel, paths, origin, h, m, choice.interval)
            yield dict(origin=label(origin), issued=paths[origin].issued,
                       target=label(origin + h), horizon=h, model=m,
                       point=paths[origin].point(m, h), rule=choice.interval,
                       lower=estimate.lower, upper=estimate.upper,
                       earliest_error_target=label(estimate.first_target),
                       latest_error_target=label(estimate.last_target))
