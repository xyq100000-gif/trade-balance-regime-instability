"""Run the complete frozen replay, or issue a dated snapshot."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from . import comparisons as cmp
from . import notice, sensitivity
from . import tables
from .calibration import DEVELOPMENT, EVALUATION, select
from .models import HORIZONS, forecast
from .panel import DATA, label, load, month


def write_csv(directory, name, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No records for {name}")
    with (directory / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.9f}" if isinstance(v, float) else v)
                             for k, v in row.items()})
    return rows


def fit_log(paths):
    return dict(fits=len(paths), optimizers=dict(Counter(p.optimizer for p in paths.values())),
                warnings=dict(Counter(w for p in paths.values() for w in p.warnings)))


def run(output, as_of=None):
    panel = load()
    if as_of:
        ref = month(as_of)
        if ref <= DEVELOPMENT[-1] or ref not in panel.issues:
            raise ValueError("A snapshot requires an issue from 2018-01 through 2026-10")
        panel = panel.as_of(ref)
    paths = forecast(panel)
    choice = select(panel, paths)
    output.mkdir(exist_ok=True, parents=True)
    write_csv(output, "snapshot", tables.snapshot(panel, paths, choice))
    if as_of:
        print(f"Snapshot based on {as_of}, issued {panel.issues[ref].released}.")
        return

    bands = tables.make_bands(panel, paths, choice)
    frozen = forecast(panel, refresh=False)
    metadata = dict(
        unit="USD billions, signed balance",
        sources=dict(ft900_issues=len(panel.issues), advance_reports=len(panel.advances),
                     vintage_observations=sum(len(v.values) for v in panel.issues.values())),
        development=[label(DEVELOPMENT[0]), label(DEVELOPMENT[-1])],
        evaluation=[label(EVALUATION[0]), label(EVALUATION[-1])],
        target_months=len(EVALUATION), horizons=HORIZONS,
        development_choice=asdict(choice), primary_fits=fit_log(paths),
        first_only_fits=fit_log(frozen), paired_revisions=cmp.revision_summary(panel),
        cutoff=str(panel.issues[max(panel.issues)].released),
        block_resampling=dict(seed=cmp.SEED, draws=cmp.DRAWS),
    )
    write_csv(output, "paths", tables.path_rows(paths))
    write_csv(output, "outcomes", tables.outcome_rows(panel))
    leads = write_csv(output, "timing", tables.lead_rows(panel, paths))
    write_csv(output, "timing_summary", tables.lead_summary(leads))
    write_csv(output, "point_scores", tables.point_scores(panel, paths))
    write_csv(output, "intervals", tables.band_rows(paths, bands))
    write_csv(output, "interval_scores", tables.interval_scores(panel, bands))
    write_csv(output, "by_year", tables.year_scores(panel, paths, bands, choice))
    case = write_csv(output, "case_2025", tables.case_2025(panel, paths))
    write_csv(output, "case_2025_scores", tables.case_scores(case))
    updates = write_csv(output, "updates", cmp.updates(panel, paths, choice.point))
    write_csv(output, "update_scores", cmp.update_scores(updates))
    deadlines = write_csv(output, "deadlines", cmp.deadlines(panel, paths, choice.point))
    write_csv(output, "deadline_scores", cmp.deadline_scores(deadlines))
    write_csv(output, "notice", notice.stress_test(deadlines))
    write_csv(output, "training_vintages", cmp.training_scores(panel, paths, frozen, choice))
    deltas = cmp.target_deltas(panel, paths, bands, choice, updates, deadlines)
    write_csv(output, "paired_ranges", cmp.paired_ranges(deltas))
    write_csv(output, "rank_sensitivity", sensitivity.rank_sensitivity(panel, paths, bands))
    later = write_csv(output, "update_intervals", sensitivity.update_intervals(panel, paths, choice))
    write_csv(output, "update_interval_scores", sensitivity.update_interval_scores(later))
    (output / "run.json").write_bytes((json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode())
    print(f"Replayed {len(paths)} origins and scored {len(EVALUATION)} distinct target months.")
    print(f"Development choice was {choice.point} with {choice.interval}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--as-of", metavar="YYYY-MM",
                        help="issue a snapshot using this FT900 reference month")
    args = parser.parse_args()
    output = args.output or Path("snapshot" if args.as_of else "results")
    if output.resolve().is_relative_to(DATA):
        parser.error("Choose a destination outside the input data directory")
    run(output, args.as_of)


if __name__ == "__main__":
    main()
