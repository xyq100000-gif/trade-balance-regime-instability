"""Embed the public result tables in an offline, dependency-free reader."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "presentation"
RESULTS = ROOT / "results"


def read_csv(name):
    def number(x):
        if x is None or x == "":
            return None
        try:
            return int(x)
        except ValueError:
            try:
                return float(x)
            except ValueError:
                return x

    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return [{k: number(v) for k, v in r.items()} for r in csv.DictReader(f)]


def read_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def payload():
    names = ("deadline_scores", "deadlines", "updates", "notice", "timing_summary",
             "point_scores", "interval_scores", "case_2025", "case_2025_scores")
    data = {name: read_csv(name + ".csv") for name in names}
    data["interval_scores"] = [r for r in data["interval_scores"] if r["model"] == "sarima"]
    return data


def build():
    html = (HERE / "template.html").read_text(encoding="utf-8")
    for key, name in [("APP", "views.js"), ("BASE", "common.js"), ("STYLE", "views.css")]:
        html = html.replace("__" + key + "__", (HERE / name).read_text(encoding="utf-8"))
    raw = json.dumps(payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = html.replace("__PAYLOAD__", raw.replace("<", "\\u003c"))
    return html.encode("utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="Write to a new file. Default verifies index.html.")
    out = ap.parse_args().out
    result = build()
    if out is None:
        if result != (ROOT / "index.html").read_bytes().replace(b"\r\n", b"\n"):
            raise SystemExit("Viewer differs from index.html")
        print("Offline viewer matches.")
    else:
        with out.open("xb") as f:
            f.write(result)
        print(f"Wrote {len(result)} bytes.")
