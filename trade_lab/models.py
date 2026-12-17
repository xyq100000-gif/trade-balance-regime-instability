"""Forecasts at a single information set. No outcome table enters fitting."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from datetime import date
from statistics import fmean, median

import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from threadpoolctl import threadpool_limits

from .panel import Panel, month

HORIZONS = (1, 3, 6, 12)
MODELS = ("last", "seasonal", "mean3", "mean12", "median6", "blend", "sarima")
START = month("2005-01")


@dataclass(frozen=True)
class Path:
    origin: int
    issued: date
    observations: int
    scale: float
    forecasts: dict[str, tuple[float, ...]]
    sigma: tuple[float, ...]
    optimizer: str
    warnings: tuple[str, ...]

    def point(self, model: str, h: int) -> float:
        if not 1 <= h <= 12:
            raise ValueError("Only horizons 1 to 12 are supported")
        return self.forecasts[model][h - 1]


def simple(values: tuple[float, ...]) -> dict[str, tuple[float, ...]]:
    if len(values) < 12:
        raise ValueError("Require at least one year of monthly data")
    last = values[-1]
    level = fmean(values[-12:])
    return {
        "last": (last,) * 12,
        "seasonal": values[-12:],
        "mean3": (fmean(values[-3:]),) * 12,
        "mean12": (level,) * 12,
        "median6": (median(values[-6:]),) * 12,
        "blend": ((last + level) / 2,) * 12,
    }


def rms_change(values: tuple[float, ...]) -> float:
    if len(values) < 13:
        raise ValueError("A year of changes needs thirteen levels")
    return math.sqrt(fmean((a - b) ** 2 for a, b in zip(values[-12:], values[-13:-1])))


def fit_path(origin: int, issued: date, values: tuple[float, ...]) -> Path:
    candidates = simple(values)
    scale = rms_change(values)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive trailing volatility estimate")
    model = ARIMA(np.asarray(values), order=(0, 1, 2),
                  seasonal_order=(0, 0, 1, 12), trend="n")
    # Keep non-convergence visible. Never silently drop a difficult origin.
    notices = []
    for method in ("lbfgs", "powell"):
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            fit = model.fit(cov_type="none",
                            method_kwargs={"method": method, "maxiter": 200})
        notices.extend(w.category.__name__ for w in recorded)
        if fit.mle_retvals["converged"]:
            break
    else:
        raise RuntimeError(f"ARIMA did not converge at month index {origin}")
    fc = fit.get_forecast(steps=12)
    candidates["sarima"] = tuple(map(float, fc.predicted_mean))
    sigma = tuple(map(float, fc.se_mean))
    if not all(math.isfinite(s) and s > 0 for s in sigma):
        raise ValueError("Invalid forecast standard error")
    if not all(math.isfinite(y) for y in candidates["sarima"]):
        raise ValueError("Invalid forecast mean")
    return Path(origin, issued, len(values), scale, candidates, sigma, method, tuple(notices))


def forecast(panel: Panel, *, refresh: bool = True) -> dict[int, Path]:
    with threadpool_limits(limits=1):
        return {issue.month: fit_path(issue.month, issue.released, values)
                for issue, values in panel.histories(refresh=refresh) if issue.month >= START}
