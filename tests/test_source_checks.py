"""The parser rejects ambiguous records without needing PDF dependencies."""

from unittest import TestCase

from scripts.acquire import MONTHS, goods_table, release_day, total_table


class SourceChecks(TestCase):
    def test_embargo_line_beats_next_release_date(self):
        cover = ("Next release Thursday, March 6, 2025\n"
                 "FOR RELEASE AT 8:30 AM EST, WEDNESDAY, FEBRUARY 5, 2025")
        self.assertEqual(release_day(cover, "2412"), "2025-02-05")
        with self.assertRaises(ValueError):
            release_day(cover.replace("WEDNESDAY", "FRIDAY"), "2412")

    def test_goods_minus_sign_and_import_identity(self):
        table = ("May 2026\nSeasonally Adjusted\nBalance \u2010100\n"
                 "Exports 12,000\nImports 12,100\n")
        self.assertEqual(goods_table(table, "2605"), -100)
        with self.assertRaises(ValueError):
            goods_table(table.replace("12,100", "12,200"), "2605")
        with self.assertRaises(ValueError):
            goods_table(table.replace("May 2026", "June May 2026"), "2605")

    def test_month_rows_and_mechanical_checks(self):
        sample = []
        for y in range(2000, 2003):
            sample.extend([str(y), "Jan. - Dec. -999"])
            for m in (MONTHS if y < 2002 else MONTHS[:1]):
                sample.append(m + " (R) -2 -3 1 10 5 5 12 8 4")
        sample.append("December data as published last month:\n-1")
        text = "\n".join(sample)
        rows, prior = total_table(text, "0201")
        self.assertEqual(len(rows), 25)
        self.assertEqual(prior, -1)
        for invalid in (text.replace("July ", "June "), text.replace(" 12 ", " 99 "),
                        text.replace("December data", "April data")):
            with self.assertRaises(ValueError):
                total_table(invalid, "0201")
