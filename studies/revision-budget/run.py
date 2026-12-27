"""Offline point-in-time audit. Python 3.10+ standard library."""

from pathlib import Path
from datetime import date, timedelta
from statistics import mean, median
import csv, sqlite3, json

ROOT = Path(__file__).resolve().parent


def load(filename):
    with (ROOT / filename).open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def save(filename, rows):
    with (ROOT / filename).open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def make(raw):
    assert len(raw) == len({(r["target"], r["day"]) for r in raw}) == 188
    for r in raw:
        end = date.fromisoformat(r["cutoff"]) - timedelta(days=int(r["day"]))
        assert (end + timedelta(days=1)).day == 1 and end.isoformat()[:7] == r["target"]
        assert (
            r["latest_issue_date"] <= r["cutoff"]
            and r["signal_date"] <= r["cutoff"]
            and r["model"] == "sarima"
        )
        assert r["signal_date"] or r["history"] == r["updated"]
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    for name, source in [("issues", raw)]:
        cols = ",".join(
            '"'
            + k
            + '" '
            + (
                "TEXT"
                if k
                in [
                    "target",
                    "cutoff",
                    "model",
                    "latest_issue",
                    "latest_issue_date",
                    "signal_date",
                    "panel",
                    "rule",
                    "budget",
                    "method",
                ]
                else "NUMERIC"
            )
            for k in source[0]
        )
        con.execute("CREATE TABLE " + name + "(" + cols + ")")
        con.executemany(
            "INSERT INTO " + name + " VALUES(" + ",".join("?" for _ in source[0]) + ")",
            [tuple(r.values()) for r in source],
        )
    con.executescript(
        "CREATE TABLE rules(policy TEXT PRIMARY KEY, threshold REAL, capped INTEGER);"
    )
    con.executescript((ROOT / "audit.sql").read_text(encoding="utf-8-sig"))
    return con


def rows(c, q):
    return [dict(r) for r in c.execute(q)]


def score(s):
    a = [x["base_error"] - x["error"] for x in s]
    return dict(
        n=len(s),
        edits=sum(r["revise"] for r in s),
        better=sum(x > 1e-8 for x in a),
        worse=sum(x < -1e-8 for x in a),
        mae=round(mean(x["error"] for x in s), 6),
        median=round(median(x["error"] for x in s), 6),
        reduction_pct=round(100 * sum(a) / sum(x["base_error"] for x in s), 5),
    )


def solve(by="revision"):
    prefix = by + "_"
    raw = load("issues.csv")
    c = make(raw)
    if by == "target":
        # Separate alternative: quarter indexed by the original target.
        # Target-quarter limits are evaluated separately.
        c.execute("DROP VIEW available")
        original = (ROOT / "audit.sql").read_text(encoding="utf-8-sig").split(";")[0]
        c.execute(original.replace("substr(b.cutoff", "substr(a.target"))
    assert not rows(
        c,
        """SELECT a.* FROM issues a JOIN issues b USING(target)
        WHERE a.day=28 AND b.day=30 AND (a.first!=b.first OR a.days_remaining-b.days_remaining!=2
        OR (a.signal_date!='' AND a.signal_date!=b.signal_date) OR (a.signal_date='' AND b.signal_date!='' AND b.signal_date<=a.cutoff))""",
    )
    assert len(rows(c, "SELECT * FROM available")) == 94
    dates = rows(c, "SELECT * FROM available ORDER BY target")
    assert all(r["initial_day"] < r["request_day"] for r in dates)
    assert all(a["request_day"] < b["initial_day"] for a, b in zip(dates, dates[1:]))
    # Only use already released first totals to choose a threshold.
    cut = "2023-01"
    asof = c.execute("SELECT min(initial_day) FROM available WHERE target>=?", (cut,)).fetchone()[
        0
    ]
    train = {
        r["target"]
        for r in raw
        if r["target"] < cut
        and r["day"] == "28"
        and (
            date.fromisoformat(r["cutoff"]) + timedelta(days=int(r["days_remaining"]))
        ).isoformat()
        < asof
    }
    grid = [0, 2, 5, 10, 15, 20]
    c.executemany(
        "INSERT INTO rules VALUES(?,?,?)",
        [(f"gap{j}", j, 1) for j in grid] + [("original", 1e8, 1), ("all_fresh", 0, 0)],
    )

    def view():
        return rows(c, "SELECT * FROM scored ORDER BY target,policy")

    def sub(pool, p, dev=False):
        return [
            x
            for x in pool
            if x["policy"] == p and (x["target"] in train if dev else x["target"] >= cut)
        ]

    temp = view()
    choices = [dict(trigger=k, **score(sub(temp, "gap" + str(k), True))) for k in grid]
    chosen = min(choices, key=lambda t: (t["mae"], t["edits"], t["trigger"]))["trigger"]
    c.execute("INSERT INTO rules VALUES('chosen',?,1)", (chosen,))
    full = view()
    assert not rows(
        c,
        "SELECT quarter FROM picks WHERE policy!='all_fresh' GROUP BY policy,quarter HAVING sum(revise)>1",
    )
    assert all(x["error"] == x["base_error"] for x in full if not x["revise"])
    # Independent online simulation. Does not see future signals or first totals.
    ins = rows(c, "SELECT * FROM available ORDER BY target")
    for pol, k, cap in c.execute("SELECT * FROM rules"):
        used = set()
        ids = []
        for x in ins:
            if x["fresh"] and x["magnitude"] >= k and (not cap or x["quarter"] not in used):
                used.add(x["quarter"])
                ids.append(x["target"])
        assert ids == [x["target"] for x in full if x["policy"] == pol and x["revise"]]
    before = rows(c, "SELECT * FROM picks ORDER BY policy,target")
    c.execute("SAVEPOINT erase")
    c.execute("UPDATE issues SET first=99999-first")
    assert before == rows(c, "SELECT * FROM picks ORDER BY policy,target")
    c.execute("ROLLBACK TO erase")
    checks = [
        dict(policy=p, **score(sub(full, p)))
        for p in ["original", "all_fresh", "chosen"] + ["gap" + str(k) for k in grid]
    ]
    q = sub(full, "chosen")
    assert len(q) == 46
    miss = max(q, key=lambda v: v["base_error"])
    stress = []
    for omit in ["none", miss["target"], "2023", "2024", "2025", "2026"]:
        for p in ["original", "gap0", "chosen", "all_fresh"]:
            test = [z for z in sub(full, p) if not z["target"].startswith(omit)]
            stress.append(dict(omit=omit, policy=p, **score(test)))
    save(prefix + "corrections.csv", q)
    save(prefix + "stress.csv", stress)
    save(prefix + "validation.csv", checks)
    save(prefix + "development.csv", choices)
    result = {
        "training_months": len(train),
        "frozen_on": asof,
        "training_end": max(train),
        "chosen_gap_bn": chosen,
        "development": choices,
        "test": checks[:4],
        "omit_worst_base": [v for v in stress if v["omit"] == miss["target"]],
    }
    (ROOT / (prefix + "summary.json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(by, chosen, checks[2])
    return q


if __name__ == "__main__":
    revised = solve()
    target = solve("target")
    diffs = [
        dict(
            target=a["target"],
            date_quarter=a["quarter"],
            target_quarter=b["quarter"],
            date_rule=a["revise"],
            target_rule=b["revise"],
            error_if_kept=a["base_error"],
            error_if_edited=a["day30_error"],
        )
        for a, b in zip(revised, target)
        if a["revise"] != b["revise"]
    ]
    save("policy_changes.csv", diffs)
