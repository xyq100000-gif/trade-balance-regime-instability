"""Separate timing effects from vintage effects and paired error contrasts."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean, median

import numpy as np

from .calibration import EVALUATION, point_metrics
from .models import HORIZONS
from .panel import label
from .tables import ALL, actual, cases
from .updates import WINDOWS, at_deadline, replay_update

DAYS = (25, 28, 30)
SEED = 7021
DRAWS = 5000


def updates(panel, paths, model):
    for t in EVALUATION:
        initial = paths[t - 1].point(model, 1)
        updated = replay_update(panel, t, initial)
        signal = panel.advances.get(t)
        first = panel.issues[t].released
        pairs = updated.pair_months
        yield dict(target=label(t), initial_date=paths[t - 1].issued,
                   advance_date=signal.released if signal else None, status=updated.reason,
                   decision_date=updated.issued, released=first,
                   initial_days=(first - paths[t - 1].issued).days,
                   updated_days=(first - updated.issued).days,
                   pair_months_6="|".join(map(label, pairs[-6:])),
                   observed_goods=signal.goods if pairs else None,
                   initial=initial, **{f"bridge{n}": updated.values[n] for n in WINDOWS},
                   first=actual(panel, t))


def update_scores(rows):
    for status in ("all", "timely", "fallback"):
        subset = [r for r in rows if status == "all" or (r["status"] == "timely") == (status == "timely")]
        for m in ("initial", *[f"bridge{n}" for n in WINDOWS]):
            e = [r[m] - r["first"] for r in subset]
            better = sum(abs(r[m] - r["first"]) < abs(r["initial"] - r["first"]) for r in subset)
            same = sum(abs(r[m] - r["first"]) == abs(r["initial"] - r["first"]) for r in subset)
            days = "initial_days" if m == "initial" else "updated_days"
            yield dict(sample=status, rule=m, **point_metrics(e), better=better, same=same,
                       worse=len(e) - better - same, median_days=median(r[days] for r in subset),
                       mean_days=fmean(r[days] for r in subset))


def deadlines(panel, paths, model):
    for t in EVALUATION:
        for day in DAYS:
            for m in dict.fromkeys((model, "sarima")):
                decision = at_deadline(panel, paths, t, day, m)
                published = panel.issues[t].released
                yield dict(target=label(t), day=day, cutoff=decision.cutoff, model=m,
                           latest_issue=label(decision.origin), horizon=t - decision.origin,
                           latest_issue_date=panel.issues[decision.origin].released,
                           signal_date=decision.signal_date,
                           days_remaining=(published - decision.cutoff).days,
                           history=decision.history, updated=decision.updated,
                           first=actual(panel, t))


def deadline_scores(rows):
    for day, model in dict.fromkeys((r["day"], r["model"]) for r in rows):
        group = [r for r in rows if r["day"] == day and r["model"] == model]
        a = [r["history"] - r["first"] for r in group]
        b = [r["updated"] - r["first"] for r in group]
        ma, mb = point_metrics(a), point_metrics(b)
        yield dict(day=day, model=model, n=len(group),
                   timely=sum(bool(r["signal_date"]) for r in group),
                   fallback=sum(not r["signal_date"] for r in group),
                   stale_origin=sum(r["horizon"] > 1 for r in group),
                   median_days_remaining=median(r["days_remaining"] for r in group),
                   history_mae=ma["mae"], updated_mae=mb["mae"],
                   history_rmse=ma["rmse"], updated_rmse=mb["rmse"],
                   lower_abs_error=sum(abs(x) > abs(y) for x, y in zip(a, b)),
                   higher_abs_error=sum(abs(x) < abs(y) for x, y in zip(a, b)))


def training_scores(panel, paths, first_only, choice):
    for h in ALL:
        rows = cases(EVALUATION, h)
        for m in dict.fromkeys((choice.point, "sarima")):
            a = [paths[t - k].point(m, k) for t, k in rows]
            b = [first_only[t - k].point(m, k) for t, k in rows]
            y = [actual(panel, t) for t, k in rows]
            ma = point_metrics([f - z for f, z in zip(a, y)])
            mb = point_metrics([f - z for f, z in zip(b, y)])
            yield dict(horizon=h, model=m, n=len(rows),
                       mean_abs_forecast_change=fmean(abs(x - z) for x, z in zip(a, b)),
                       first_only_mae=mb["mae"], ledger_mae=ma["mae"],
                       first_only_rmse=mb["rmse"], ledger_rmse=ma["rmse"])


def revision_summary(panel):
    targets = [t for t in EVALUATION if t + 12 in panel.issues]
    differences = {t: actual(panel, t, 12) - actual(panel, t) for t in targets}
    largest = max(differences, key=lambda t: abs(differences[t]))
    days = [(panel.issues[t + 12].released - panel.issues[t].released).days for t in targets]
    return dict(first_month=label(min(targets)), last_month=label(max(targets)),
                **point_metrics(list(differences.values())), largest_month=label(largest),
                largest_change=round(differences[largest], 3), min_elapsed_days=min(days),
                max_elapsed_days=max(days))


def target_deltas(panel, paths, bands, choice, updates_, deadlines_):
    """One value per distinct target month in every comparison."""
    series = defaultdict(list)
    for t in EVALUATION:
        y = actual(panel, t)
        def loss(m):
            return fmean(abs(paths[t - h].point(m, h) - y) for h in HORIZONS)
        def score(rule):
            return fmean(bands[t, h, "sarima", rule].score(y) for h in HORIZONS)
        series["selected_minus_sarima_mae"].append(loss(choice.point) - loss("sarima"))
        series["blend_minus_sarima_mae"].append(loss("blend") - loss("sarima"))
        series["calibrated_minus_gaussian_score"].append(score(choice.interval) - score("gaussian"))
    for r in updates_:
        y = r["first"]
        series["bridge6_minus_initial_mae"].append(abs(r["bridge6"] - y) - abs(r["initial"] - y))
    for r in deadlines_:
        if r["day"] == 28 and r["model"] == choice.point:
            y = r["first"]
            series["day28_update_minus_history_mae"].append(abs(r["updated"] - y) - abs(r["history"] - y))
    return series


def paired_ranges(deltas):
    """Circular block resampling. These ranges are descriptive."""
    rng = np.random.default_rng(SEED)
    n = len(EVALUATION)
    for size in (12, 24):
        starts = rng.integers(0, n, size=(DRAWS, (n + size - 1) // size))
        idx = ((starts[:, :, None] + np.arange(size)) % n).reshape(DRAWS, -1)[:, :n]
        for name, values in deltas.items():
            if len(values) != n:
                raise ValueError("Incomplete paired comparison")
            draws = np.asarray(values)[idx].mean(axis=1)
            low, high = np.quantile(draws, [0.025, 0.975])
            yield dict(contrast=name, n_months=n, block=size, draws=DRAWS,
                       difference=fmean(values), p025=float(low), p975=float(high))
