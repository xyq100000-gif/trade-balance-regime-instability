"""Validated public inputs and a forward-only monthly revision ledger."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def month(ym: str) -> int:
    """Integer month, for example January 2000 is 24000."""
    d = date.fromisoformat(ym + "-01")
    return d.year * 12 + d.month - 1


def label(index: int) -> str:
    y, m = divmod(index, 12)
    return f"{y:04d}-{m+1:02d}"


def start(index: int) -> date:
    return date.fromisoformat(label(index) + "-01")


@dataclass(frozen=True)
class Issue:
    month: int
    released: date
    # Consecutive January of year t-2 to month t, in billions of dollars.
    values: tuple[float, ...]

    @property
    def first(self) -> float:
        return self.values[-1]

    @property
    def first_month(self) -> int:
        return self.month - len(self.values) + 1

    def reported(self, target: int) -> float:
        if not self.first_month <= target <= self.month:
            raise ValueError("Month unavailable in this issue")
        return self.values[target - self.first_month]


@dataclass(frozen=True)
class Advance:
    month: int
    released: date
    goods: float


@dataclass(frozen=True)
class Panel:
    issues: dict[int, Issue]
    advances: dict[int, Advance]

    def as_of(self, ref: int) -> Panel:
        """Clip both feeds at the publication date of a particular FT900 issue."""
        cutoff = self.issues[ref].released
        return Panel({t: v for t, v in self.issues.items() if v.released <= cutoff},
                     {t: v for t, v in self.advances.items() if v.released <= cutoff})

    def histories(self, *, refresh: bool = True):
        """Yield immutable snapshots without revising earlier snapshots in place."""
        values = []
        first = self.issues[min(self.issues)].first_month
        for t in sorted(self.issues):
            issue = self.issues[t]
            if t != first + len(values) and values:
                raise ValueError("FT900 issues must be contiguous")
            i = issue.first_month - first
            if not 0 <= i <= len(values):
                raise ValueError("Unexpected vintage range")
            if refresh or not values:
                values[i:] = issue.values
            else:
                values.append(issue.first)
            yield issue, tuple(values)


def _rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load() -> Panel:
    checks = (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    if sorted(row.split()[1] for row in checks) != ["advance.csv", "releases.csv", "vintages.csv"]:
        raise ValueError("Incomplete data manifest")
    for line in checks:
        expected, name = line.split()
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Digest mismatch for {name}")

    tables = {}
    for row in _rows("vintages.csv"):
        tables.setdefault(month(row["vintage"]), []).append(
            (month(row["month"]), int(row["balance_mn"])))
    issues = {}
    prior = None
    for r in _rows("releases.csv"):
        t = month(r["month"])
        window = tables[t]
        expected = list(range(t - t % 12 - 24, t + 1))
        if [k for k, _ in window] != expected:
            raise ValueError(f"Incomplete Exhibit 1 for {label(t)}")
        if prior is not None and prior != int(r["prior_as_published_mn"]):
            raise ValueError("Last month's published balance does not match")
        prior = window[-1][1]
        issues[t] = Issue(t, date.fromisoformat(r["release_date"]),
                          tuple(x / 1000 for _, x in window))

    advances = {}
    for r in _rows("advance.csv"):
        t = month(r["month"])
        advances[t] = Advance(t, date.fromisoformat(r["release_date"]), int(r["goods_mn"]) / 1000)
    if list(issues) != list(range(month("2002-01"), month("2026-10") + 1)):
        raise ValueError("Unexpected FT900 coverage")
    if len(advances) != 117 or set(tables) != set(issues):
        raise ValueError("Unexpected source coverage")
    for stream in issues, advances:
        dates = [v.released for v in stream.values()]
        if dates != sorted(set(dates)):
            raise ValueError("Publication days must be increasing")
    return Panel(issues, advances)
