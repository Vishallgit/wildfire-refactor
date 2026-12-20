"""Validate complete, tiny January 2027 deliveries using the production register."""

import csv
import sys
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from netCDF4 import Dataset

VALIDATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VALIDATION))
from validate_inputs import validate


SHAPE = (2, 3)
EPOCH = date(2000, 1, 1)
PREDICTOR_DATES = [
    date(i // 12, i % 12 + 1, 1) for i in range(2024 * 12 + 10, 2026 * 12 + 10)
]
TARGET_DATES = [date(2027, 1, 1)]


def layer(name):
    x = np.arange(6).reshape(SHAPE)
    return {
        "burned_area": x % 2,
        "aspect_degrees": 30 * x,
        "aspect_sin": np.sin(np.deg2rad(30 * x)),
        "aspect_cos": np.cos(np.deg2rad(30 * x)),
        "kndvi": 0.1 + 0.05 * x,
        "pulse_magnitude": 0.1 + 0.02 * x,
        "era5_msl": 101000 + 10 * x,
        "tmin": 11 + 2 * x,
        "tmean": 12 + 2 * x,
        "tmax": 20 + 2 * x,
    }.get(name, x + 1)


def write_file(root, row, dates):
    path = root / row["relative_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    dims = tuple(row["dimensions"].split(","))
    with Dataset(path, "w") as ds:
        if len(dims) == 3:
            ds.createDimension(dims[0], len(dates))
            axis = ds.createVariable(dims[0], "f8", (dims[0],))
            axis.units = "days since 2000-01-01"
            axis[:] = [(d - EPOCH).days for d in dates]
        for name, n, start, units in (("lat", 2, -44, "degrees_north"),
                                      ("lon", 3, 110, "degrees_east")):
            ds.createDimension(name, n)
            axis = ds.createVariable(name, "f8", (name,))
            axis.units = units
            axis[:] = start + 0.005 * np.arange(n)
        options = {}
        if row["name"] in {"kndvi", "burned_area"} and len(dates) >= 2:
            options["chunksizes"] = (min(12, len(dates)), 1, 2)
        field = ds.createVariable(row["netcdf_variable"], row["dtype"], dims, fill_value=-99, **options)
        if row["name"] in {"tmin", "tmean", "tmax"}:
            field.units = "degC"
        field[:] = np.broadcast_to(layer(row["name"]), field.shape)
    return path


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register = VALIDATION.parent / "input_data" / "variables.csv"
        with register.open(encoding="utf-8-sig", newline="") as f:
            cls.fields = {row["name"]: row for row in csv.DictReader(f)}

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def predictors(self, omit=None):
        return {
            name: write_file(self.root, row, PREDICTOR_DATES)
            for name, row in self.fields.items()
            if row["role"] != "target" and name != omit
        }

    def check(self, mode="forecast", *, failure=None):
        report = validate(self.root, mode, 2027, [1], shape=SHAPE)
        errors = {r["name"]: r["errors"] for r in report["files"] if r["errors"]}
        if failure:
            self.assertEqual(report["status"], "FAIL", errors)
            self.assertIn(failure, errors)
        else:
            self.assertIn(report["status"], {"PASS", "WARNING"}, errors)
            self.assertFalse(errors)
            expected = set(self.fields) - {"burned_area"} if mode == "forecast" else {"burned_area"}
            self.assertEqual({r["name"] for r in report["files"]}, expected)

    def test_forecast_uses_all_34_predictors_and_no_target(self):
        self.assertEqual(len(self.predictors()), 34)
        self.check()

    def test_missing_predictor(self):
        self.predictors(omit="elevation")
        self.check(failure="elevation")

    def test_missing_month(self):
        self.predictors(omit="precipitation")
        write_file(self.root, self.fields["precipitation"], PREDICTOR_DATES[:-1])
        self.check(failure="precipitation")

    def test_duplicate_month_despite_complete_window(self):
        self.predictors(omit="kndvi")
        write_file(self.root, self.fields["kndvi"], PREDICTOR_DATES + PREDICTOR_DATES[-1:])
        self.check(failure="kndvi")

    def test_temperature_order_uses_geographic_cells(self):
        paths = self.predictors()
        with Dataset(paths["tmin"], "r+") as ds:
            # Array indices still pass. Aligning the axes exposes Tmin > Tmean.
            for axis in ("lat", "lon"):
                ds[axis][:] = ds[axis][:][::-1]
        report = validate(self.root, "forecast", 2027, [1], shape=SHAPE)
        self.assertEqual(report["status"], "FAIL")

    def test_all_missing_layer_in_otherwise_valid_file(self):
        paths = self.predictors()
        with Dataset(paths["awra_dd"], "r+") as ds:
            ds["DD"][5] = np.ma.masked_all(SHAPE)
        self.check(failure="awra_dd")

    def test_fractional_category(self):
        paths = self.predictors()
        with Dataset(paths["iwashashi"], "r+") as ds:
            ds["Landform"][0, 0] = 1.5
        self.check(failure="iwashashi")

    def test_evaluation_only_and_invalid_target_code(self):
        path = write_file(self.root, self.fields["burned_area"], TARGET_DATES)
        self.check("evaluate")
        with Dataset(path, "r+") as ds:
            ds["burned_area"][0, 0, 1] = 2
        self.check("evaluate", failure="burned_area")


if __name__ == "__main__":
    unittest.main()
