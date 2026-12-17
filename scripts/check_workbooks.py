"""Verify the PDF-derived series against separate official spreadsheet releases."""

import argparse
import csv
import hashlib
import io
import re
import time
import zipfile
from pathlib import Path

import openpyxl
import requests
import xlrd

ROOT = Path(__file__).resolve().parents[1]
MONTHS = ("January February March April May June July August September October "
          "November December").split()


def spreadsheet(path):
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.lower() in {"exh1.xls", "exh1.xlsx"}]
        if len(names) != 1:
            raise ValueError(f"Unexpected workbook count in {path.name}")
        content = archive.read(names[0])
    if names[0].endswith("xlsx"):
        book = openpyxl.load_workbook(io.BytesIO(content), data_only=True, read_only=True)
        try:
            return list(book.active.values)
        finally:
            book.close()
    sheet = xlrd.open_workbook(file_contents=content).sheet_by_index(0)
    return [sheet.row_values(i) for i in range(sheet.nrows)]


def check(cache):
    reference = {}
    with (ROOT / "data/vintages.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            reference.setdefault(row["vintage"], []).append(
                (MONTHS[int(row["month"][-2:]) - 1], int(row["balance_mn"])))
    with (ROOT / "docs/workbooks.csv").open(encoding="utf-8", newline="") as f:
        files = list(csv.DictReader(f))
    total = 0
    for source in files:
        url = source["url"]
        if not re.fullmatch(r"https://www\.census\.gov/foreign-trade/Press-Release/"
                            r"ft900/ft900xlsx?_\d{4}\.zip", url):
            raise ValueError("Unexpected archive URL")
        path = cache / url.split("/")[-1]
        if not path.exists():
            time.sleep(0.5)
            response = requests.get(url, timeout=90)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != source["sha256"]:
                raise ValueError(f"Source has changed at {url}")
            path.write_bytes(response.content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Invalid local cache for {path.name}")
        observed = []
        for row in spreadsheet(path):
            label = re.sub(r"\s*\(R\)$", "", str(row[0]).strip())
            if label in MONTHS and isinstance(row[1], (int, float)):
                observed.append((label, row[1]))
        if observed != reference[source["month"]]:
            raise ValueError(f"Month labels or amounts differ for {path.name}")
        total += len(observed)
    print(f"Confirmed {total} balances across {len(files)} spreadsheet releases.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    folder = parser.parse_args().cache
    if folder.resolve().is_relative_to(ROOT):
        parser.error("Keep the archive cache outside this repository")
    folder.mkdir(exist_ok=True, parents=True)
    check(folder)
