"""Independent arithmetic audit using only Python's standard library.

This script imports no project package. Pass --refit to add a separate
state-space reconstruction using statsmodels and all archived input histories.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import date, timedelta
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
H = (1, 3, 6, 12)
POINTS = ("last", "seasonal", "mean3", "mean12", "median6", "blend", "sarima")
RULES = ("errors60", "errors36", "scaled60", "signed39")
Z = 1.959963984540054


def require(test, context):
    if not test:
        raise ValueError(context)


def close(observed, expected, context, tolerance=2e-6):
    require(isclose(float(observed), float(expected), abs_tol=tolerance, rel_tol=1e-9),
            f"{context} has {observed}, expected {expected}")


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def parse(s):
    year, mo = map(int, s.split("-"))
    return 12 * year + mo - 1


def month_start(t):
    return date(t // 12, t % 12 + 1, 1)


def point_audit(row, errors):
    close(row["n"], len(errors), "point count")
    close(row["mae"], mean(map(abs, errors)), "MAE")
    close(row["rmse"], sqrt(mean(x*x for x in errors)), "RMSE")
    close(row["bias"], mean(errors), "bias")


def band_audit(row, triples):
    n = len(triples)
    lo = sum(y < a - 1e-8 for a, b, y in triples)
    hi = sum(y > b + 1e-8 for a, b, y in triples)
    widths = [b-a for a, b, y in triples]
    scores = [b-a + 40*(max(a-y, 0) + max(y-b, 0)) for a, b, y in triples]
    for k, value in dict(n=n, below=lo, above=hi, hits=n-lo-hi, coverage=(n-lo-hi)/n,
                         mean_width=mean(widths), interval_score=mean(scores)).items():
        close(row[k], value, f"interval {k}")


class Audit:
    def __init__(self, dest):
        self.dest = dest
        self.meta = json.loads((dest / "run.json").read_text(encoding="utf-8"))
        for line in (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines():
            digest, name = line.split()
            require(hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name)
        self.tables = {}
        for r in rows(DATA / "vintages.csv"):
            self.tables.setdefault(parse(r["vintage"]), {})[parse(r["month"])] = int(r["balance_mn"])
        self.dates = {parse(r["month"]): date.fromisoformat(r["release_date"])
                      for r in rows(DATA / "releases.csv")}
        self.advance = {parse(r["month"]): (date.fromisoformat(r["release_date"]), int(r["goods_mn"]) / 1000)
                        for r in rows(DATA / "advance.csv")}
        self.start = parse("2002-01")
        self.end = parse("2026-10")
        self.y = {t: w[t] / 1000 for t, w in self.tables.items()}
        self.eval = list(range(parse("2019-01"), self.end + 1))
        self.dev = list(range(parse("2012-01"), parse("2017-12") + 1))
        self.matched = self.eval[:-12]
        self.paths = {(parse(r["origin"]), int(r["horizon"])): r for r in self.read("paths")}
        self.intervals = {(parse(r["target"]), int(r["horizon"]), r["model"]): r
                          for r in self.read("intervals")}

    def read(self, name):
        return rows(self.dest / (name + ".csv"))

    def data(self):
        require(len(self.dates) == 298 and len(self.advance) == 117, "Archive count")
        require(sum(map(len, self.tables.values())) == 9079, "Vintage count")
        require(len(self.paths) == 262 * 4, "Forecast grid")
        for t in range(self.start, self.end + 1):
            require(list(self.tables[t]) == list(range(t-t % 12-24, t+1)), "Exhibit coverage")
        for row in rows(DATA / "releases.csv")[1:]:
            t = parse(row["month"])
            require(self.dates[t-1] < self.dates[t], "Release order")
            close(row["prior_as_published_mn"], self.y[t-1] * 1000, "Prior value")
        for row in self.read("outcomes"):
            t = parse(row["target"])
            close(row["first"], self.y[t], "First release")
            require(row["released"] == str(self.dates[t]), "Initial date")
            if t + 12 <= self.end:
                later = self.tables[t+12][t] / 1000
                close(row["plus12"], later, "Later observation")
                close(row["revision"], later - self.y[t], "Revision")
                require(row["released_plus12"] == str(self.dates[t+12]), "Revision date")
            else:
                require(not row["plus12"], "Unknown revision reported")
        revisions = [self.tables[t+12][t] / 1000 - self.y[t] for t in self.matched]
        summary = self.meta["paired_revisions"]
        point_audit(summary, revisions)
        close(summary["largest_change"], max(revisions, key=abs), "Largest revision")
        require(parse(summary["largest_month"]) == self.matched[revisions.index(max(revisions, key=abs))],
                "Largest revision date")
        for (t, h), row in self.paths.items():
            require(parse(row["target"]) == t+h and row["issued"] == str(self.dates[t]), "Path key")
            x = [self.tables[t][k] / 1000 for k in range(t-12, t+1)]
            amounts = [x[-1], x[h], mean(x[-3:]), mean(x[-12:]), median(x[-6:]),
                       (x[-1] + mean(x[-12:])) / 2]
            for m, value in zip(POINTS[:-1], amounts, strict=True):
                close(row[m], value, m)
            close(row["rms12"], sqrt(mean((b-a)**2 for a, b in zip(x, x[1:]))), "Change scale")
            close(row["observations"], t - parse("2000-01") + 1, "Training size")

    def band(self, t, h, m, rule):
        o = t - h
        point = float(self.paths[o, h][m])
        if rule == "gaussian":
            width = Z * float(self.paths[o, h]["sarima_se"])
            return point - width, point + width
        size = int(rule[-2:])
        # Sort earlier records by their actual publication date, then take the tail.
        completed = sorted((d, u) for u, d in self.dates.items()
                           if d <= self.dates[o] and (u-h, h) in self.paths)[-size:]
        require(len(completed) == size and completed[-1][1] == o, "Missing mature errors")
        errors = []
        for _, u in completed:
            prior = self.paths[u-h, h]
            error = self.y[u] - float(prior[m])
            if rule == "scaled60":
                error *= float(self.paths[o, h]["rms12"]) / float(prior["rms12"])
            errors.append(error)
        if rule == "signed39":
            return point + min(0, min(errors)), point + max(0, max(errors))
        # 36, 39 and 60 samples put the empirical rank at 36, 38 and 58 respectively.
        radius = sorted(map(abs, errors))[{36: 35, 39: 37, 60: 57}[size]]
        return point - radius, point + radius

    def scores(self):
        require(len(self.intervals) == (72 + 94) * 4 * 2, "Interval grid")
        for (t, h, m), r in self.intervals.items():
            require(parse(r["latest_error_target"]) == t-h, "Unmatured residual used")
            close(r["point"], self.paths[t-h, h][m], "Interval centre")
            for rule in RULES + (("gaussian",) if m == "sarima" else ()):
                low, high = self.band(t, h, m, rule)
                close(r[rule + "_lo"], low, "Lower bound")
                close(r[rule + "_hi"], high, "Upper bound")
        samples = dict(development=self.dev, evaluation=self.eval,
                       matched_first=self.matched, matched_plus12=self.matched)
        by_model, by_rule = {}, {}
        for table in ("point_scores", "interval_scores"):
            groups = self.read(table)
            require(len(groups) == (140 if table == "point_scores" else 180), table)
            for row in groups:
                tset = samples[row["sample"]]
                age = 12 if row["sample"] == "matched_plus12" else 0
                hs = H if row["horizon"] == "all" else (int(row["horizon"]),)
                pairs = [(t, h, self.tables[t+age][t] / 1000) for h in hs for t in tset]
                m = row["model"]
                if table == "point_scores":
                    point_audit(row, [float(self.paths[t-h, h][m])-y for t, h, y in pairs])
                    if tset == self.dev and hs == H:
                        by_model[m] = float(row["mae"])
                else:
                    method = row["rule"]
                    band_audit(row, [(float(self.intervals[t, h, m][method+"_lo"]),
                                      float(self.intervals[t, h, m][method+"_hi"]), y)
                                     for t, h, y in pairs])
                    if tset == self.dev and hs == H and m == "median6" and method != "signed39":
                        by_rule[method] = float(row["interval_score"])
        choice = self.meta["development_choice"]
        require(min(by_model, key=by_model.get) == choice["point"] == "median6", "Model selection")
        require(min(by_rule, key=by_rule.get) == choice["interval"] == "errors36", "Band selection")
        for row in self.read("rank_sensitivity"):
            hs = H if row["horizon"] == "all" else (int(row["horizon"]),)
            band_audit(row, [(*self.band(t, h, "sarima", row["rule"]), self.y[t])
                             for h in hs for t in self.eval])

    def timing(self):
        rows_ = self.read("timing")
        require(len(rows_) == 376, "Timing grid")
        for r in rows_:
            t, h = parse(r["target"]), int(r["horizon"])
            issue = self.dates[t-h]
            status = ("after_close" if issue >= month_start(t+1) else
                      "within_month" if issue >= month_start(t) else "before_start")
            require(status == r["stage"] and issue < self.dates[t], "Timing category")
            close(r["days_to_release"], (self.dates[t] - issue).days, "Publication lead")
            close(r["days_to_start"], (month_start(t) - issue).days, "Economic lead")
        for r in self.read("timing_summary"):
            group = [x for x in rows_ if x["horizon"] == r["horizon"]]
            for key in ("before_start", "within_month", "after_close"):
                close(r[key], sum(x["stage"] == key for x in group), key)
            close(r["median_days_to_release"], median(int(x["days_to_release"]) for x in group),
                  "Publication timing")
            close(r["median_days_to_start"], median(int(x["days_to_start"]) for x in group),
                  "Start timing")

    def bridge(self, t, n):
        known = [k for k in sorted(self.advance) if k < t and
                 max(self.advance[k][0], self.dates[k]) < self.advance[t][0]]
        require(len(known) >= n, "Insufficient pairs")
        return self.advance[t][1] + median(self.y[k] - self.advance[k][1] for k in known[-n:])

    def timely(self, t):
        return t in self.advance and self.dates[t-1] < self.advance[t][0] < self.dates[t]

    def event_update(self):
        replays = self.read("updates")
        require(len(replays) == 94, "Update count")
        for r in replays:
            t = parse(r["target"])
            ok = self.timely(t)
            expected_day = self.advance[t][0] if ok else self.dates[t-1]
            require(r["decision_date"] == str(expected_day), "Decision date")
            require((r["status"] == "timely") == ok, "Signal date")
            base = float(self.paths[t-1, 1]["median6"])
            close(r["initial"], base, "Fallback point")
            close(r["first"], self.y[t], "Update outcome")
            for n in (3, 6, 12):
                close(r[f"bridge{n}"], self.bridge(t, n) if ok else base, "Advance bridge")
        for r in self.read("update_scores"):
            group = [x for x in replays if r["sample"] == "all" or
                     (x["status"] == "timely") == (r["sample"] == "timely")]
            point_audit(r, [float(x[r["rule"]]) - float(x["first"]) for x in group])
            key = "initial_days" if r["rule"] == "initial" else "updated_days"
            close(r["median_days"], median(int(x[key]) for x in group), "Median lead")
        later = self.read("update_intervals")
        for r in later:
            t = parse(r["target"])
            a, b = self.band(t, 1, "median6", "errors36")
            close(r["original_lo"], a, "Initial lower")
            close(r["original_hi"], b, "Initial upper")
            if self.timely(t):
                past = [k for k in sorted(self.advance) if self.timely(k)
                        and self.dates[k] < self.advance[t][0]][-19:]
                require(len(past) == 19 and parse(r["last_error_target"]) == past[-1], "Bridge window")
                radius = max(abs(self.y[k] - self.bridge(k, 6)) for k in past)
                a, b = self.bridge(t, 6) - radius, self.bridge(t, 6) + radius
            close(r["updated_lo"], a, "Updated lower")
            close(r["updated_hi"], b, "Updated upper")
        for r in self.read("update_interval_scores"):
            group = [x for x in later if r["sample"] == "all" or
                     (x["timely"] == "1") == (r["sample"] == "timely")]
            m = r["policy"]
            band_audit(r, [(float(x[m + "_lo"]), float(x[m + "_hi"]), self.y[parse(x["target"])])
                           for x in group])

    def deadlines(self):
        deadlines = self.read("deadlines")
        require(len(deadlines) == 94 * 6, "Deadlines grid")
        for r in deadlines:
            t = parse(r["target"])
            day = month_start(t+1) - timedelta(days=1) + timedelta(days=int(r["day"]))
            origin = max(k for k in self.dates if self.dates[k] <= day)
            require(r["cutoff"] == str(day) and parse(r["latest_issue"]) == origin, "Deadline")
            require(origin < t and day < self.dates[t], "Already released")
            use = t in self.advance and self.advance[t][0] <= day
            require(bool(r["signal_date"]) == use, "Signal available by deadline")
            if use:
                require(r["signal_date"] == str(self.advance[t][0]), "Advance report date")
            if r["model"] == "median6" or t - origin == 1:
                close(r["history"], self.paths[origin, 1][r["model"]], "History by deadline")
            else:
                require(t - origin == 2, "Unexpected lag")
            close(r["updated"], self.bridge(t, 6) if use else r["history"], "Deadline update")
            close(r["first"], self.y[t], "Deadline outcome")
            close(r["days_remaining"], (self.dates[t] - day).days, "Deadline lead")
        for r in self.read("deadline_scores"):
            group = [x for x in deadlines if (x["day"], x["model"]) == (r["day"], r["model"])]
            close(r["timely"], sum(bool(x["signal_date"]) for x in group), "Timely count")
            close(r["fallback"], sum(not x["signal_date"] for x in group), "Fallback count")
            changes = [abs(float(x["updated"]) - float(x["first"])) -
                       abs(float(x["history"]) - float(x["first"])) for x in group]
            close(r["lower_abs_error"], sum(d < 0 for d in changes), "Better forecasts")
            close(r["higher_abs_error"], sum(d > 0 for d in changes), "Worse forecasts")
            close(r["median_days_remaining"], median(int(x["days_remaining"]) for x in group), "Lead")
            close(r["stale_origin"], sum(x["horizon"] != "1" for x in group), "Stale count")
            for m in ("history", "updated"):
                e = [float(x[m]) - float(x["first"]) for x in group]
                close(r[m+"_mae"], mean(map(abs, e)), "Deadline MAE")
                close(r[m+"_rmse"], sqrt(mean(x*x for x in e)), "Deadline RMSE")


    def dispatch(self):
        # Recompute the dispatch schedule directly from the report calendars.
        rows = self.read("notice")
        ledger = self.read("deadlines")
        dates = {r["target"]: self.dates[parse(r["target"])] for r in ledger}
        grid = {("all", "")} | {(sample, t[:4]) for t in dates for sample in ("year", "omit")}
        expected = {(d, m, s, y) for d in ("25", "28", "30")
                    for m in ("median6", "sarima") for s, y in grid}
        require(len(rows) == len(expected), "Dispatch grid size")
        for r in rows:
            d, m, s, y = (r[k] for k in ("day", "model", "sample", "year"))
            expected.remove((d, m, s, y))
            subset = [z for z in ledger if z["day"] == d and z["model"] == m and
                      (s == "all" or (z["target"][:4] == y) == (s == "year"))]
            fixed, prompt, losses, ref, missed = [], [], [], [], []
            signals = 0
            for z in subset:
                t, cutoff = parse(z["target"]), date.fromisoformat(z["cutoff"])
                has_signal = t in self.advance and self.advance[t][0] <= cutoff
                sent = self.advance[t][0] if has_signal else cutoff
                fixed.append((self.dates[t] - cutoff).days)
                prompt.append((self.dates[t] - sent).days)
                baseline = float(z["history"])
                ref.append(abs(baseline - self.y[t]))
                if has_signal:
                    signals += 1
                    losses.append(abs(self.bridge(t, 6) - self.y[t]))
                else:
                    losses.append(ref[-1])
                    missed.append(ref[-1])
            metrics = dict(n=len(subset), signals=signals,
                           early=sum(a < b for a, b in zip(fixed, prompt)),
                           calendar_days_saved=sum(prompt)-sum(fixed),
                           deadline_median=median(fixed), prompt_median=median(prompt),
                           deadline_week=sum(x > 6 for x in fixed),
                           prompt_week=sum(x > 6 for x in prompt),
                           history_mae=mean(ref), updated_mae=mean(losses),
                           reduction_pct=100 * (sum(ref)-sum(losses))/sum(ref),
                           fallback_abs_error_sum=sum(missed))
            for key, value in metrics.items():
                close(r[key], value, f"Dispatch {d} {m} {s} {y} {key}")
        require(not expected, "Incomplete dispatch sample")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    audit = Audit(args.results)
    audit.data()
    audit.scores()
    audit.timing()
    audit.event_update()
    audit.deadlines()
    audit.dispatch()
    print("Verified source digests, scores, intervals, event updates and 564 decisions with 102 dispatch summaries.")
    if args.refit:
        from refit import check_models
        check_models(audit)


if __name__ == "__main__":
    main()
