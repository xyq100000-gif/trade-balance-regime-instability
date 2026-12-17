"""Boundary, perturbation and release-calendar tests."""

import unittest
from dataclasses import replace
from datetime import date, timedelta
from statistics import median

from trade_lab.calibration import Band, EVALUATION, band, rank95, select
from trade_lab.models import forecast, rms_change, simple
from trade_lab.panel import Panel, label, load, month, start
from trade_lab.tables import snapshot
from trade_lab.updates import at_deadline, bridge, replay_update


class Rules(unittest.TestCase):
    def test_calendar_round_trip(self):
        for t in range(month("2000-01"), month("2028-01")):
            self.assertEqual(month(label(t)), t)

    def test_seasonal_alignment(self):
        y = tuple(range(1, 16))
        fc = simple(y)
        self.assertEqual(fc["seasonal"][0], 4)
        self.assertEqual(fc["seasonal"][-1], 15)
        self.assertEqual(fc["median6"][8], 12.5)
        self.assertEqual(rms_change(y), 1)
        with self.assertRaises(ValueError):
            rms_change(y[:12])

    def test_rank_rounding(self):
        for n, rank in [(19, 19), (36, 36), (39, 38), (60, 58)]:
            self.assertEqual(rank95(list(range(n, 0, -1))), rank)
        with self.assertRaises(ValueError):
            rank95([0.0] * 18)

    def test_score_both_tails_and_endpoints(self):
        b = Band(-90, -70, 36, None, None)
        self.assertEqual(b.score(-90), 20)
        self.assertEqual(b.score(-70), 20)
        self.assertEqual(b.score(-91), 60)
        self.assertEqual(b.score(-69), 60)


class Boundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = load()
        cls.paths = forecast(cls.panel)
        cls.choice = select(cls.panel, cls.paths)

    def test_actual_release_dates(self):
        t = month("2024-12")
        announced = self.panel.issues[t].released
        self.assertEqual(announced, date(2025, 2, 5))
        self.assertGreater(announced, start(t + 2))
        self.assertEqual(sum(self.panel.issues[t-1].released >= start(t+1)
                             for t in EVALUATION), 94)

    def test_older_revisions_do_not_change_past_snapshots(self):
        origin = month("2024-12")
        target = origin + 1
        altered = dict(self.panel.issues)
        altered[target] = replace(altered[target], values=(1000000.0,) * len(altered[target].values))
        other = Panel(altered, self.panel.advances)
        base = dict((i.month, y) for i, y in self.panel.histories())
        trial = dict((i.month, y) for i, y in other.histories())
        self.assertEqual(base[origin], trial[origin])
        self.assertNotEqual(base[target], trial[target])
        self.assertEqual(other.as_of(origin), self.panel.as_of(origin))

    def test_issue_data_include_older_months_only_when_printed(self):
        histories = {i.month: y for i, y in self.panel.histories()}
        frame = self.panel.issues[month("2025-01")]
        # The new January table no longer contains December 2022.
        last_old = frame.first_month - 1
        self.assertEqual(histories[frame.month][last_old - month("2000-01")],
                         self.panel.issues[frame.month - 1].reported(last_old))
        self.assertEqual(histories[frame.month][-len(frame.values):], frame.values)
        with self.assertRaises(ValueError):
            frame.reported(last_old)

    def test_development_and_earliest_issue_survive_rebuilding_a_prefix(self):
        origin = month("2018-01")
        prefix = self.panel.as_of(origin)
        rebuilt = forecast(prefix)
        self.assertEqual(select(prefix, rebuilt), self.choice)
        self.assertEqual(rebuilt[origin], self.paths[origin])
        self.assertEqual(list(snapshot(prefix, rebuilt, self.choice)),
                         list(snapshot(prefix, self.paths, self.choice)))

    def test_pending_twelve_month_errors_cannot_enter(self):
        origin, h = month("2024-12"), 12
        altered = dict(self.paths)
        before = band(self.panel, self.paths, origin, h, "sarima", "errors36")

        def inflated(path):
            means = {**path.forecasts, "sarima": (1e6,) * 12}
            return replace(path, forecasts=means)
        altered[origin - h + 1] = inflated(self.paths[origin - h + 1])
        self.assertEqual(before, band(self.panel, altered, origin, h, "sarima", "errors36"))
        altered[origin - h] = inflated(self.paths[origin - h])
        self.assertGreater(band(self.panel, altered, origin, h, "sarima", "errors36").upper, 1e5)

    def test_backward_publication_cannot_calibrate(self):
        t = month("2024-12")
        bad = dict(self.paths)
        bad[t] = replace(bad[t], issued=bad[t].issued - timedelta(days=1))
        with self.assertRaises(ValueError):
            band(self.panel, bad, t, 1, "sarima", "errors60")

    def test_same_time_announcement_gives_no_advance_information(self):
        t = month("2025-12")
        self.assertEqual(self.panel.advances[t].released, self.panel.issues[t].released)
        original = replay_update(self.panel, t, -58)
        self.assertEqual(original.reason, "simultaneous")
        self.assertEqual(original.values[6], -58)
        signals = dict(self.panel.advances)
        signals[t] = replace(signals[t], goods=1e6)
        self.assertEqual(original, replay_update(Panel(self.panel.issues, signals), t, -58))

    def test_unavailable_advance_report_not_imputed(self):
        for t in map(month, ("2019-01", "2025-10", "2026-02")):
            result = replay_update(self.panel, t, -50)
            self.assertEqual(result.reason, "omitted")
            self.assertEqual(result.values[6], -50)

    def test_gaps_use_recent_pairs_across_missing_months(self):
        t = month("2026-03")
        signal = self.panel.advances[t]
        known = self.panel.as_of(t-1)
        result = bridge(known, signal)
        latest = [month("2025-" + m) for m in ("04", "05", "06", "07", "08", "12")]
        self.assertEqual(result.pair_months[-6:], tuple(latest))
        gaps = [known.issues[k].first - known.advances[k].goods for k in latest]
        self.assertAlmostEqual(result.values[6], signal.goods + median(gaps))
        with self.assertRaises(ValueError):
            bridge(self.panel, signal)

    def test_deadline_is_not_an_assumed_one_step_origin(self):
        t = month("2019-01")
        r = at_deadline(self.panel, self.paths, t, 28, "sarima")
        self.assertEqual(r.origin, month("2018-11"))
        self.assertEqual(r.cutoff, date(2019, 2, 28))
        self.assertEqual(r.updated, self.paths[r.origin].point("sarima", 2))
        self.assertIsNone(r.signal_date)
        with self.assertRaises(ValueError):
            at_deadline(self.panel, self.paths, t, 100, "sarima")

    def test_late_signal_perturbation_at_deadline(self):
        t = month("2026-03")
        self.assertEqual(self.panel.advances[t].released, date(2026, 4, 29))
        trial = dict(self.panel.advances)
        trial[t] = replace(trial[t], goods=1e6)
        alt = Panel(self.panel.issues, trial)
        for panel in (self.panel, alt):
            r = at_deadline(panel, self.paths, t, 28, "median6")
            self.assertEqual(r.history, r.updated)
        self.assertGreater(at_deadline(alt, self.paths, t, 29, "median6").updated, 1e5)


if __name__ == "__main__":
    unittest.main()
