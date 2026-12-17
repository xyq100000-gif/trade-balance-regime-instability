"""Point selection and interval calibration with dated, matured forecast errors."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, sqrt
from statistics import NormalDist, fmean

from .models import HORIZONS, MODELS, Path
from .panel import Panel, month

DEVELOPMENT = range(month("2012-01"), month("2017-12") + 1)
EVALUATION = range(month("2019-01"), month("2026-10") + 1)
RULES = ("errors60", "errors36", "scaled60")
Z95 = NormalDist().inv_cdf(0.975)


@dataclass(frozen=True)
class Band:
    lower: float
    upper: float
    n: int
    first_target: int | None
    last_target: int | None

    def score(self, actual: float) -> float:
        miss = max(0.0, self.lower - actual, actual - self.upper)
        return self.upper - self.lower + 40 * miss


@dataclass(frozen=True)
class Choice:
    point: str
    interval: str
    development_mae: dict[str, float]
    development_scores: dict[str, float]


def rank95(errors: list[float]) -> float:
    """Finite-sample rank heuristic. No independence assumption or guarantee."""
    k = ceil(19 * (len(errors) + 1) / 20)
    if k > len(errors):
        raise ValueError("Too few completed forecasts for this rank")
    return sorted(errors)[k - 1]


def band(panel: Panel, paths: dict[int, Path], origin: int, h: int,
         model: str, rule: str) -> Band:
    now = paths[origin]
    center = now.point(model, h)
    if rule == "gaussian":
        if model != "sarima":
            raise ValueError("Only the ARIMA model produces a Gaussian interval")
        half = Z95 * now.sigma[h - 1]
        return Band(center - half, center + half, 0, None, None)
    if rule not in (*RULES, "signed39", "errors39"):
        raise ValueError("Unknown error window")
    n = {"errors36": 36, "signed39": 39, "errors39": 39}.get(rule, 60)
    first = origin - n + 1
    errors = []
    # At issue t the outcome for t is available. At horizon h the last
    # eligible prediction comes from t-h. All forecasts after that are pending.
    for target in range(first, origin + 1):
        past = paths[target - h]
        actual = panel.issues[target]
        if not past.issued < actual.released <= now.issued:
            raise ValueError("Calibration must use only matured forecasts")
        signed = actual.first - past.point(model, h)
        if rule == "signed39":
            errors.append(signed)
        else:
            errors.append(abs(signed) / past.scale if rule == "scaled60" else abs(signed))
    if rule == "signed39":
        return Band(center + min(0.0, min(errors)), center + max(0.0, max(errors)),
                    n, first, origin)
    half = rank95(errors) * (now.scale if rule == "scaled60" else 1.0)
    return Band(center - half, center + half, n, first, origin)


def select(panel: Panel, paths: dict[int, Path]) -> Choice:
    """Use the development prefix only, with equal weights across horizons."""
    end = DEVELOPMENT[-1]
    prefix = panel.as_of(end)
    available = {t: p for t, p in paths.items() if p.issued <= prefix.issues[end].released}
    pairs = [(t, h) for t in DEVELOPMENT for h in HORIZONS]
    maes = {
        m: fmean(abs(available[t - h].point(m, h) - prefix.issues[t].first) for t, h in pairs)
        for m in MODELS
    }
    chosen = min(MODELS, key=maes.get)
    scores = {
        r: fmean(band(prefix, available, t - h, h, chosen, r).score(prefix.issues[t].first)
                 for t, h in pairs)
        for r in RULES
    }
    return Choice(chosen, min(RULES, key=scores.get), maes, scores)


def point_metrics(errors):
    """Errors have the sign forecast minus actual."""
    return dict(n=len(errors), mae=fmean(map(abs, errors)),
                rmse=sqrt(fmean(e * e for e in errors)), bias=fmean(errors))


def interval_metrics(pairs):
    """Pairs of (prediction interval, signed balance)."""
    below = sum(y < b.lower for b, y in pairs)
    above = sum(y > b.upper for b, y in pairs)
    n = len(pairs)
    return dict(n=n, hits=n - below - above, below=below, above=above,
                coverage=(n - below - above) / n,
                mean_width=fmean(b.upper - b.lower for b, _ in pairs),
                interval_score=fmean(b.score(y) for b, y in pairs))
