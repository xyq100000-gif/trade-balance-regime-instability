"""Small auditable examples for the retrospective deadline analysis."""

import unittest
from datetime import date

from trade_lab.notice import saved_days, stress_test


def example(**values):
    base = dict(day=30, target="2024-02", model="sarima", history=-50., updated=-40., first=-38.,
                cutoff=date(2024, 3, 30), signal_date=date(2024, 3, 28), days_remaining=5)
    return {**base, **values}


class NoticeTest(unittest.TestCase):
    def test_week_is_inclusive(self):
        row, by_year = list(stress_test([example()]))
        self.assertEqual(row["early"], 1)
        self.assertEqual((row["deadline_week"], row["prompt_week"]), (0, 1))
        self.assertEqual(row["prompt_median"], 7)
        self.assertAlmostEqual(row["updated_mae"], 2)
        self.assertEqual(by_year["year"], 2024)

    def test_missing_uses_fallback_on_deadline(self):
        r = example(signal_date=None, updated=-50.)
        row = next(stress_test([r]))
        self.assertEqual((row["early"], row["signals"]), (0, 0))
        self.assertEqual(row["fallback_abs_error_sum"], 12)
        with self.assertRaises(ValueError):
            saved_days(example(signal_date=None))

    def test_cutoff_and_future_are_different(self):
        self.assertEqual(saved_days(example(signal_date=date(2024, 3, 30))), 0)
        with self.assertRaises(ValueError):
            saved_days(example(signal_date=date(2024, 3, 31)))
        with self.assertRaises(ValueError):
            saved_days(example(days_remaining=0))

    def test_omit_target_year_not_release_year(self):
        late = example(target="2023-12", signal_date=None, updated=-50., first=-50.,
                       cutoff=date(2024, 1, 30))
        rows = list(stress_test([example(), late]))
        omitted = {r["year"]: r for r in rows if r["sample"] == "omit"}
        self.assertEqual(omitted[2023]["updated_mae"], 2)
        self.assertIsNone(omitted[2024]["reduction_pct"])
        self.assertEqual(rows[0]["updated_mae"], 1)
        self.assertEqual(rows[0]["calendar_days_saved"], 2)

    def test_one_forecast_per_month_per_rule(self):
        with self.assertRaises(ValueError):
            list(stress_test([example(), example()]))
        rows = list(stress_test([example(), example(model="median6")]))
        self.assertEqual(sum(r["sample"] == "all" for r in rows), 2)


if __name__ == "__main__":
    unittest.main()
