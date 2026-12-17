"""Rebuild the numeric panel from archived Census releases and verify all digests.

The PDF cache stays outside the project. The checked-in CSV files are never
replaced. Use --output to keep a second, byte-verified copy of the tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FT = "https://www.census.gov/foreign-trade/Press-Release/ft900/"
AEI = "https://www.census.gov/econ/indicators/"
MONTHS = ("January February March April May June July August September "
          "October November December").split()
WEEKDAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTH = "(" + "|".join(MONTHS) + ")"
DATE = re.compile(
    r"8:30.{0,60}?(" + "|".join(WEEKDAYS) + r"),?\s+" + MONTH
    + r"\s+(\d{1,2}),\s*(\d{4})", re.I | re.S
)
ROW = re.compile(r"^" + MONTH + r"\s*(?:\(R\)\s*)?(-?[\d,]+(?:\s+.*)?)$")
PRIOR = re.compile(MONTH + r"\s+data as published last month:\s*(-?[\d,]+)", re.I)
OMITTED = {"1811", "1901", "1902", "2509", "2510", "2511", "2601", "2602"}


def issues():
    for year in range(2002, 2027):
        for month in range(1, 13):
            key = f"{year % 100:02d}{month:02d}"
            if key > "2610":
                return
            yield "ft900", key, f"{FT}ft900_{key}.pdf"
            if key < "1606" or key in OMITTED:
                continue
            name = (f"{month:02d}/advance_report.pdf" if year < 2020
                    else "advance_report_2102.pdf" if key == "2102"
                    else f"advance_report{key}.pdf")
            yield "advance", key, f"{AEI}{year}/{name}"


def reference(key):
    return f"20{key[:2]}-{key[2:]}"


def number(s):
    return int(s.replace(",", ""))


def release_day(cover, key):
    """Read the embargo line. Ignore the date of the next scheduled release."""
    match = DATE.search(cover)
    if not match:
        raise ValueError(f"Cannot identify release date for {key}")
    day, month, n, y = match.groups()
    published = date(int(y), MONTHS.index(month.title()) + 1, int(n))
    ref = date.fromisoformat(reference(key) + "-01")
    if not 38 <= (published - ref).days <= 125:
        raise ValueError(f"Implausible publication lag for {key}")
    if WEEKDAYS[published.weekday()] != day.title():
        raise ValueError(f"Inconsistent release weekday for {key}")
    return published.isoformat()


def total_table(text, key):
    """Read full month rows only. Annual and Jan-to-date summaries are excluded."""
    year = int("20" + key[:2])
    count = 24 + int(key[2:])
    expect = [f"{year - 2 + j // 12}-{1 + j % 12:02d}" for j in range(count)]
    rows = []
    current = None
    for line in text.splitlines():
        line = line.strip()
        if re.fullmatch(r"20\d{2}", line):
            current = line
            continue
        match = ROW.fullmatch(line)
        if not match:
            continue
        month, values = match.groups()
        fields = [number(v) for v in values.split()]
        if len(fields) != 9:
            raise ValueError(f"Unexpected number of columns in {key} {month}")
        total, goods, services, exports, _, _, imports, _, _ = fields
        if abs(total - goods - services) > 1 or abs(total - exports + imports) > 1:
            raise ValueError(f"Balance identities failed in {key} {month}")
        rows.append(dict(vintage=reference(key), month=f"{current}-{MONTHS.index(month)+1:02d}",
                         balance_mn=total))
    if [r["month"] for r in rows] != expect:
        raise ValueError(f"Incomplete or disordered monthly rows in {key}")
    match = PRIOR.search(text)
    if not match or MONTHS.index(match[1].title()) != (int(key[2:]) - 2) % 12:
        raise ValueError(f"Missing previous issue check in {key}")
    return rows, number(match[2])


def goods_table(text, key):
    """First column in the seasonally adjusted section of Table 1."""
    text = text.replace("\u2010", "-").replace("\u2212", "-")
    header, adjusted = re.split("Seasonally Adjusted", text, maxsplit=1, flags=re.I)
    month = MONTHS[int(key[2:]) - 1]
    first_month = re.search(MONTH, header)
    first_year = re.search(r"\b20\d{2}\b", header)
    if not (first_month and first_month[0] == month and first_year and
            first_year[0] == "20" + key[:2]):
        raise ValueError(f"Unexpected advance table header in {key}")
    def first(label):
        found = re.search(r"^\s*" + label + r"\s+(-?[\d,]+)", adjusted, re.M | re.I)
        if not found:
            raise ValueError(f"Missing advance {label} in {key}")
        return number(found[1])
    balance = first("Balance")
    if abs(balance - first("Exports") + first("Imports")) > 1:
        raise ValueError(f"Goods balance identity failed for {key}")
    return balance


def is_table(text, kind):
    if kind == "ft900":
        labels = ("Exhibit 1.", "International Trade in Goods and Services",
                  "Seasonally Adjusted", "millions of dollars", "January",
                  "December", "Balance")
    else:
        labels = ("Table 1.", "International Trade in Goods", "Seasonally Adjusted",
                  "millions of dollars", "Balance")
    return all(s.lower() in text.lower() for s in labels)


def read_pdf(filename, kind):
    import pypdfium2 as pdf
    with pdf.PdfDocument(filename) as doc:
        for i in range(min(36, len(doc))):
            page = doc[i]
            layer = page.get_textpage()
            try:
                text = layer.get_text_bounded().replace("\r", "").replace("\xa0", " ")
            finally:
                layer.close()
                page.close()
            if not i:
                cover = text
            if is_table(text, kind):
                return cover, i + 1, text
    raise ValueError(f"Table not located in {filename.name}")


def digest(filename):
    return hashlib.sha256(filename.read_bytes()).hexdigest()


def extract(cache):
    releases, vintages, advance = [], [], []
    previous = None
    for kind, key, url in issues():
        path = cache / f"{kind}_{key}.pdf"
        cover, page, text = read_pdf(path, kind)
        source = dict(month=reference(key), release_date=release_day(cover, key),
                      page=page, sha256=digest(path), url=url)
        if kind == "ft900":
            rows, prior = total_table(text, key)
            if previous is not None and previous != prior:
                raise ValueError(f"Previous published balance differs in {key}")
            previous = rows[-1]["balance_mn"]
            vintages.extend(rows)
            releases.append({**source, "prior_as_published_mn": prior})
        else:
            advance.append({**source, "goods_mn": goods_table(text, key)})
    for series in releases, advance:
        if any(a["release_date"] >= b["release_date"] for a, b in zip(series, series[1:])):
            raise ValueError("Release dates are out of sequence")
    return {"releases.csv": releases, "vintages.csv": vintages, "advance.csv": advance}


def encode(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def retrieve(cache):
    import requests
    manifest = {}
    for name in ("releases.csv", "advance.csv"):
        with (DATA / name).open(encoding="utf-8", newline="") as src:
            for row in csv.DictReader(src):
                manifest[row["url"]] = row["sha256"]
    with requests.Session() as session:
        for kind, key, url in issues():
            path = cache / f"{kind}_{key}.pdf"
            if not path.exists():
                for attempt in range(4):
                    time.sleep(0.5 * 2**attempt)
                    try:
                        response = session.get(url, timeout=60)
                        response.raise_for_status()
                        break
                    except requests.RequestException:
                        if attempt == 3:
                            raise
                if hashlib.sha256(response.content).hexdigest() != manifest[url]:
                    raise ValueError(f"Unexpected source bytes at {url}")
                path.write_bytes(response.content)
            if digest(path) != manifest[url]:
                raise ValueError(f"Unrecognised PDF in cache for {key} {kind}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cache.resolve().is_relative_to(ROOT):
        parser.error("Choose an external PDF cache to avoid committing reports")
    if args.output and args.output.exists():
        parser.error("Use a new directory for the verified copy")
    args.cache.mkdir(exist_ok=True, parents=True)
    retrieve(args.cache)
    tables = {name: encode(rows) for name, rows in extract(args.cache).items()}
    for name, blob in tables.items():
        if blob != (DATA / name).read_bytes():
            raise ValueError(f"Extraction differs from the frozen {name}")
    if args.output:
        args.output.mkdir(parents=True)
        for name, blob in tables.items():
            (args.output / name).write_bytes(blob)
    print("All archived source hashes and numeric tables verified.")


if __name__ == "__main__":
    main()
