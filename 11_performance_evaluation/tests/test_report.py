"""Synthetic Step 11 report checks, including sparse and zero-observation data."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate_report import write_report


def result(**changes):
    return {
        "year": 2031,
        "month": 3,
        "scale": "blocks",
        "distance_km": 10,
        "predicted": 2,
        "observed": 3,
        "matched": 1,
        **changes,
    }


class ReportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "report.html"

    def test_single_month_offline(self):
        write_report(self.path, [result()])
        page = self.path.read_text(encoding="utf-8")
        self.assertIn('href="results.csv"', page)
        self.assertNotIn("https://", page)
        self.assertNotIn("<script src=", page)
        self.assertIn("distances.includes(10)", page)
        with self.assertRaises(FileExistsError):
            write_report(self.path, [result()])

    def test_policy_window_and_october_adjustments_are_distinct(self):
        write_report(self.path, [result(year=2024, month=10)])
        page = self.path.read_text(encoding="utf-8")
        self.assertIn("same calendar month in the preceding five years", page)
        self.assertIn("fires observed in the forecast month", page)
        self.assertIn('id="october" hidden>The October 2021–2025 forecasts include', page)
        self.assertIn("V6 national adjustments", page)

    def test_sparse_records_keep_counts_only(self):
        rows = [
            result(year=2033, month=5, observed=0, matched=0, recall_pct=None),
            result(scale="cells", distance_km=0, matched=0),
            result(recall_pct=33.3, label="</script><script>unsafe()"),
        ]
        write_report(self.path, rows)
        page = self.path.read_text(encoding="utf-8")
        self.assertNotIn("unsafe()", page)
        embedded = page.split("const data = ", 1)[1].split(";", 1)[0]
        self.assertEqual(
            json.loads(embedded),
            [
                [2031, 3, 0, 10, 2, 3, 1],
                [2031, 3, 1, 0, 2, 3, 0],
                [2033, 5, 0, 10, 2, 0, 0],
            ],
        )

    def test_invalid_rows_are_not_published(self):
        for rows in (
            [],
            [result(), result()],
            [result(month=13)],
            [result(matched=4)],
            [result(scale="</script>")],
            [result(year="</script>")],
        ):
            with self.subTest(rows=rows), self.assertRaises((TypeError, ValueError)):
                write_report(self.path, rows)
            self.assertFalse(self.path.exists())
