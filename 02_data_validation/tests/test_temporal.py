"""Calendar tests use small in-memory NetCDF coordinates, never project data."""

from pathlib import Path
import sys
import unittest

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal_checks import format_month, parse_month, read_calendar, required_months


class CoverageTests(unittest.TestCase):
    def test_month_names_numbers_and_display(self):
        for value in ("Jan", " JANUARY ", "01", "1"):
            self.assertEqual(parse_month(value), 1)
        self.assertEqual(parse_month("sEp"), 9)
        self.assertEqual(parse_month("December"), 12)
        self.assertEqual(format_month(202701), "2027-01")
        for bad in ("", "0", "13", "Ja", "Janu", "001", "1.0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_month(bad)
        for bad in (0, 202600, 202613, 1000001):
            with self.assertRaises(ValueError):
                format_month(bad)

    def test_forecast_cutoff_for_every_month(self):
        for month in range(1, 13):
            actual = required_months(month, 2027, "forecast", "monthly")
            self.assertEqual(len(actual), 24)
            self.assertEqual(actual, sorted(set(actual)))
            ordinal = [(ym // 100) * 12 + ym % 100 for ym in actual]
            self.assertEqual(ordinal, list(range(2027 * 12 + month - 26, 2027 * 12 + month - 2)))
        january = required_months(1, 2027, "forecast", "monthly")
        self.assertEqual((january[0], january[-1]), (202411, 202610))
        self.assertEqual(required_months(12, 9999, "forecast", "monthly")[-1], 999909)

    def test_training_history_includes_support_months(self):
        predictors = required_months(1, 2027, "train", "monthly")
        self.assertEqual((predictors[0], predictors[-1]), (200111, 202510))
        targets = required_months(1, 2027, "train", "target")
        self.assertEqual((targets[0], targets[-1], len(targets)), (200401, 202601, 265))
        self.assertIn(202512, targets)
        self.assertEqual(required_months(12, 2021, "train", "monthly")[-1], 202009)

    def test_roles_are_separate(self):
        self.assertEqual(required_months(6, 2027, "evaluate", "target"), [202706])
        self.assertEqual(required_months(6, 2027, "evaluate", "monthly"), [])
        self.assertEqual(required_months(6, 2027, "forecast", "target"), [])
        for role in ("numeric_static", "categorical_static", "monthly", "target"):
            self.assertEqual(required_months(6, 2027, "template", role), [])
        for mode in ("forecast", "train", "evaluate"):
            for role in ("numeric_static", "categorical_static"):
                self.assertEqual(required_months(6, 2027, mode, role), [])

    def test_invalid_requests_fail(self):
        for month, year in [(0, 2027), (13, 2027), (1, 2020), (1, 10000), (True, 2021)]:
            with self.assertRaises(ValueError):
                required_months(month, year, "forecast", "monthly")
        with self.assertRaises(ValueError):
            required_months(2, 2027, "check", "monthly")
        with self.assertRaises(ValueError):
            required_months(2, 2027, "train", "unknown")


class CoordinateTests(unittest.TestCase):
    def setUp(self):
        self.ds = netCDF4.Dataset("calendar", "w", diskless=True, persist=False)
        self.addCleanup(self.ds.close)

    def strings(self, labels):
        self.ds.createDimension("band", len(labels))
        axis = self.ds.createVariable("band", str, ("band",))
        axis[:] = np.array(labels, dtype=object)
        return axis

    def numbers(self, values):
        self.ds.createDimension("time", len(values))
        axis = self.ds.createVariable("time", "f8", ("time",))
        axis.units = "days since 2024-01-01"
        axis[:] = values
        return axis

    def test_preserve_file_order_and_label_formats(self):
        self.strings(["2026_03", "2025-02", "2026_04_01", "2026-01-31T23:15:00Z",
                      "2024-02-29 09:00:00+10:00"])
        self.assertEqual(read_calendar(self.ds, "band"), [202603, 202502, 202604, 202601, 202402])

    def test_cf_calendar_and_year_rollover(self):
        axis = self.numbers([0, 30, 359, 360])
        axis.calendar = "360_day"
        self.assertEqual(read_calendar(self.ds, "time"), [202401, 202402, 202412, 202501])
        axis.calendar = "invalid"
        with self.assertRaises(ValueError):
            read_calendar(self.ds, "time")

    def test_fixed_width_characters_and_null_padding(self):
        self.ds.createDimension("band", 2)
        self.ds.createDimension("width", 10)
        axis = self.ds.createVariable("band", "S1", ("band", "width"))
        axis[:] = np.array([b"2004_01", b"2004-02-29"], dtype="S10").view("S1").reshape(2, 10)
        self.assertEqual(read_calendar(self.ds, "band"), [200401, 200402])
        axis[0, 2] = b"\x00"
        with self.assertRaises(ValueError):
            read_calendar(self.ds, "band")

    def test_detached_coordinate_rejected_even_when_length_matches(self):
        self.ds.createDimension("band", 2)
        self.ds.createDimension("unrelated", 2)
        axis = self.ds.createVariable("band", "f8", ("unrelated",))
        axis.units = "days since 2024-01-01"
        axis[:] = [0, 31]
        with self.assertRaisesRegex(ValueError, "detached"):
            read_calendar(self.ds, "band")

    def test_duplicate_month_rejected_even_for_different_days(self):
        self.strings(["2026-03-01", "2026_03"])
        with self.assertRaisesRegex(ValueError, "Duplicate month 2026-03"):
            read_calendar(self.ds, "band")
        self.numbers([0, 15])
        with self.assertRaisesRegex(ValueError, "Duplicate month 2024-01"):
            read_calendar(self.ds, "time")

    def test_reject_missing_masked_nonfinite_or_unitless_numeric_dates(self):
        with self.assertRaises(ValueError):
            read_calendar(self.ds, "time")
        axis = self.numbers([0, 31])
        axis[0] = np.ma.masked
        with self.assertRaises(ValueError):
            read_calendar(self.ds, "time")
        axis[0] = np.nan
        with self.assertRaises(ValueError):
            read_calendar(self.ds, "time")
        axis[0] = 0
        del axis.units
        with self.assertRaises(ValueError):
            read_calendar(self.ds, "time")

    def test_bad_labels_are_not_partially_parsed(self):
        axis = self.strings(["2000-01"])
        for label in ("", "2027-00", "2027_13", "0000-01", "2027-02-29", "2027-04-01T27:00",
                      "2027-10junk", "2027-1", "a2027-03", "2027_01-01"):
            axis[0] = label
            with self.subTest(label=label), self.assertRaises(ValueError):
                read_calendar(self.ds, "band")

    def test_empty_and_multidimensional_numeric_coordinates(self):
        self.ds.createDimension("time", None)
        self.ds.createVariable("time", "f8", ("time",))
        with self.assertRaises(ValueError):
            read_calendar(self.ds, "time")
        self.ds.createDimension("band", 2)
        self.ds.createDimension("n", 2)
        self.ds.createVariable("band", "i4", ("band", "n"))[:] = 1
        with self.assertRaises(ValueError):
            read_calendar(self.ds, "band")


if __name__ == "__main__":
    unittest.main()
