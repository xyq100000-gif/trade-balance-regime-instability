"""Secondary interval diagnostics specified after the initial score tables."""

from __future__ import annotations

from .calibration import EVALUATION, Band, band, interval_metrics, rank95
from .panel import label
from .tables import ALL, cases
from .updates import bridge


def rank_sensitivity(panel, paths, bands):
    specs = (("errors36", 36, 36), ("errors39", 39, 38),
             ("signed39", 39, 38), ("errors60", 60, 58))
    for h in ALL:
        for rule, n, ranks in specs:
            pairs = []
            for t, k in cases(EVALUATION, h):
                b = (band(panel, paths, t - k, k, "sarima", rule)
                     if rule == "errors39" else bands[t, k, "sarima", rule])
                pairs.append((b, panel.issues[t].first))
            yield dict(horizon=h, model="sarima", rule=rule, window=n,
                       reference_rank_fraction=ranks / (n + 1), **interval_metrics(pairs))


def update_intervals(panel, paths, choice):
    """A prior interval is replaced only when there is a timely new point."""
    history = []
    for t in sorted(panel.issues):
        previous = panel.issues.get(t - 1)
        official = panel.issues[t]
        signal = panel.advances.get(t)
        update = None
        if signal and previous and previous.released < signal.released < official.released:
            known = panel.as_of(t - 1)
            if len(known.advances) >= 6:
                update = bridge(known, signal, (6,)).values[6]
        if t in EVALUATION:
            initial = band(panel, paths, t - 1, 1, choice.point, choice.interval)
            result = initial
            if update is not None:
                completed = [(k, e) for k, release, e in history if release < signal.released][-19:]
                if len(completed) != 19:
                    raise ValueError("Too few completed timely updates")
                radius = rank95([e for _, e in completed])
                result = Band(update - radius, update + radius, 19, completed[0][0], completed[-1][0])
            yield dict(target=label(t), timely=int(update is not None),
                       latest_issue=signal.released if update is not None else previous.released,
                       original_lo=initial.lower, original_hi=initial.upper,
                       updated_lo=result.lower, updated_hi=result.upper,
                       errors=result.n, first_error_target=label(result.first_target),
                       last_error_target=label(result.last_target), first=official.first)
        if update is not None:
            history.append((t, official.released, abs(update - official.first)))


def update_interval_scores(rows):
    for group in ("all", "timely", "fallback"):
        sample = [r for r in rows if group == "all" or bool(r["timely"]) == (group == "timely")]
        for policy in ("original", "updated"):
            pairs = [(Band(r[f"{policy}_lo"], r[f"{policy}_hi"], 0, None, None), r["first"])
                     for r in sample]
            yield dict(sample=group, policy=policy, **interval_metrics(pairs))
