"""Exercise twelve-month runs, report files and the CLI on synthetic NetCDFs."""

import csv
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from netCDF4 import Dataset
import numpy as np

from test_integration import SHAPE, TARGET_DATES, VALIDATION, write_file
from generate_report import save_report
from validate_inputs import main, validate


def register():
    with (VALIDATION.parent / "input_data" / "variables.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dates(first, last):
    return [date(i // 12, i % 12 + 1, 1) for i in range(first, last + 1)]


class AllMonthsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.directory = Path(tmp.name)
        cls.data = cls.directory / "data"
        for row in register():
            if row["role"] == "target":
                timeline = dates(2004 * 12, 2027 * 12 + 11)
            else:
                timeline = dates(2001 * 12 + 10, 2027 * 12 + 8)
            write_file(cls.data, row, timeline)

    def run_year(self, mode, count):
        report = validate(self.data, mode, 2027, list(range(1, 13)), shape=SHAPE)
        self.assertNotEqual(report["status"], "FAIL", [r["errors"] for r in report["files"]])
        self.assertEqual(len(report["files"]), count)
        self.assertTrue(all(row["values_checked"] for row in report["files"]))
        return report

    def test_forecast_combines_overlapping_months_once_and_writes_reports(self):
        report = self.run_year("forecast", 34)
        self.assertEqual(report["windows"]["monthly"]["2027-01"], ["2024-11", "2026-10"])
        self.assertEqual(report["windows"]["monthly"]["2027-12"], ["2025-10", "2027-09"])
        for row in report["files"]:
            self.assertEqual(len(row["layers"]), 35 if row["role"] == "monthly" else 1)
        bundle = save_report(report, self.directory / "reports")
        self.assertEqual(json.loads((bundle / "report.json").read_text(encoding="utf-8")), report)
        for filename, expected in (("summary.csv", 34), ("layers.csv", 22 * 35 + 12)):
            with (bundle / filename).open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), expected)

    def test_training_checks_history_and_intervening_target_months(self):
        report = self.run_year("train", 35)
        layers = report["files"][0]["layers"]
        target = report["files"][-1]["layers"]
        self.assertEqual((len(layers), layers[0]["month"], layers[-1]["month"]),
                         (299, "2001-11", "2026-09"))
        self.assertEqual((len(target), target[0]["month"], target[-1]["month"]),
                         (276, "2004-01", "2026-12"))

    def test_evaluation_checks_only_the_twelve_observations(self):
        report = self.run_year("evaluate", 1)
        rows = report["files"][0]["layers"]
        self.assertEqual([row["month"] for row in rows], [f"2027-{m:02}" for m in range(1, 13)])
        self.assertEqual(rows[0]["counts"], {"0": 3, "1": 3})


class CommandTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.reports = self.directory / "reports"

    def command(self, *args):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            return main(["--report-dir", str(self.reports), *args])

    def test_template_passes_and_real_forecast_rejects_it(self):
        self.assertEqual(self.command("--mode", "template", "--strict"), 0)
        self.assertEqual(self.command("--month", "all", "--year", "2027"), 1)
        path = next(self.reports.glob("forecast_*/report.json"))
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(report["files"]), 34)
        self.assertTrue(all(row["placeholder"] and row["errors"] for row in report["files"]))

    def test_bad_arguments_leave_no_reports(self):
        for args in ([], ["--year", "2027", "--month", "13"],
                     ["--month", "all", "--year", "2020"],
                     ["--mode", "template", "--data-dir", str(self.directory)],
                     ["--month", "Jan", "--year", "2027", "--headers-only", "--max-missing-pct", "90"]):
            with self.subTest(args=args), self.assertRaises(SystemExit) as caught:
                self.command(*args)
            self.assertEqual(caught.exception.code, 2)
        self.assertFalse(self.reports.exists())

    def test_warning_exit_code_and_header_scope(self):
        root = self.directory / "data"
        path = root / register()[-1]["relative_path"]
        path.parent.mkdir(parents=True)
        # Production-sized coordinates and unallocated, chunked raster storage.
        with Dataset(path, "w") as ds:
            ds.createDimension("band", 1)
            axis = ds.createVariable("band", "i4", ("band",))
            axis.units = "days since 2027-01-01"
            axis[:] = [0]
            for name, length, start in (("lat", 6800, -44), ("lon", 9000, 110)):
                ds.createDimension(name, length)
                ds.createVariable(name, "f8", (name,))
                ds[name][:] = start + 0.005 * np.arange(length)
            ds.createVariable("burned_area", "i1", ("band", "lat", "lon"), chunksizes=(1, 256, 256))
        (path.parent / "unused.nc").touch()
        args = ["--data-dir", str(root), "--mode", "evaluate", "--month", "1", "--year", "2027",
                "--headers-only"]
        self.assertEqual(self.command(*args), 0)
        self.assertEqual(self.command(*args, "--strict"), 1)
        for report_path in self.reports.glob("*/report.json"):
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "WARNING")
            self.assertFalse(report["files"][0]["values_checked"])
            self.assertTrue(report["warnings"])

    def test_unknown_cells_are_never_no_fire(self):
        data = self.directory / "data"
        path = write_file(data, register()[-1], TARGET_DATES)
        with Dataset(path, "r+") as ds:
            ds["burned_area"][0, 0, :] = [-1, 0, -99]
        def check(limit):
            return validate(data, "evaluate", 2027, [1], shape=SHAPE, max_missing_pct=limit)
        layer = check(None)["files"][0]["layers"][0]
        self.assertEqual(layer["counts"], {"0": 2, "1": 2})
        self.assertAlmostEqual(layer["missing_pct"], 100 / 3)
        self.assertEqual(check(33)["status"], "FAIL")
        self.assertEqual(check(34)["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
