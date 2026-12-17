"""A later forecast update using the advance Census-basis goods balance."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from statistics import median

from .models import Path
from .panel import Advance, Panel, start

WINDOWS = (3, 6, 12)


@dataclass(frozen=True)
class Update:
    target: int
    issued: date
    reason: str
    pair_months: tuple[int, ...]
    values: dict[int, float]


def bridge(prior: Panel, signal: Advance, windows=WINDOWS) -> Update:
    """The target FT900 value is absent from prior by construction."""
    t = signal.month
    if max(prior.issues) >= t or prior.issues[max(prior.issues)].released >= signal.released:
        raise ValueError("History must predate the advance signal")
    pairs = sorted(k for k, obs in prior.advances.items()
                   if k in prior.issues and k < t and
                   max(obs.released, prior.issues[k].released) < signal.released)
    if len(pairs) < max(windows):
        raise ValueError("Insufficient paired releases")
    gaps = [prior.issues[k].first - prior.advances[k].goods for k in pairs]
    updates = {n: signal.goods + median(gaps[-n:]) for n in windows}
    return Update(t, signal.released, "timely", tuple(pairs[-max(windows):]), updates)


def replay_update(panel: Panel, t: int, previous: float) -> Update:
    """Replay the event ordering. A simultaneous announcement gives no head start."""
    origin = panel.issues[t - 1].released
    published = panel.issues[t].released
    signal = panel.advances.get(t)
    if signal is not None and origin < signal.released < published:
        return bridge(panel.as_of(t - 1), signal)
    if signal is None:
        reason = "omitted"
    elif signal.released == published:
        reason = "simultaneous"
    else:
        reason = "outside_window"
    return Update(t, origin, reason, (), {n: previous for n in WINDOWS})


@dataclass(frozen=True)
class Deadline:
    cutoff: date
    origin: int
    signal_date: date | None
    history: float
    updated: float


def at_deadline(panel: Panel, paths: dict[int, Path], t: int, day: int, model: str) -> Deadline:
    """Apply one common business deadline to the history and update policies."""
    cutoff = start(t + 1) + timedelta(days=day - 1)
    if day < 1:
        raise ValueError("Use a positive day after month end")
    origin = max(k for k, issue in panel.issues.items() if issue.released <= cutoff)
    if origin >= t:
        raise ValueError("The target is already published at this deadline")
    previous = paths[origin].point(model, t - origin)
    signal = panel.advances.get(t)
    if signal is None or signal.released > cutoff:
        return Deadline(cutoff, origin, None, previous, previous)
    available = Panel(
        {m: v for m, v in panel.issues.items() if v.released < signal.released},
        {m: v for m, v in panel.advances.items() if v.released < signal.released}
    )
    result = bridge(available, signal)
    return Deadline(cutoff, origin, signal.released, previous, result.values[6])
