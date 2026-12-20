"""Small numerical examples and NetCDF metadata checks for the delivery validator."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from netCDF4 import Dataset

VALIDATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VALIDATION))
from data_checks import Layer, cell_areas
from file_checks import Field, check_quality_flags, check_target_metadata, check_units


def spec(name, role="monthly", dtype="float32"):
    dims = ("lat", "lon") if role.endswith("_static") else ("band", "lat", "lon")
    return Field(name, role, "sample/field.nc", name, dims, dtype)


def scan(field, values):
    layer = Layer(field)
    cells = np.ma.asarray(values).reshape(1, -1)
    layer.add(cells, np.ones(1))
    return layer.finish(None, cells.size, None)


class LayerTests(unittest.TestCase):
    def test_weighted_strips_keep_zero_and_exclude_masks_and_nan(self):
        layer = Layer(spec("tmean"))
        first = np.ma.array([[0.0, 2.0, -9999.0]], mask=[[False, False, True]])
        _, first_valid = layer.add(first, np.array([1.0]))
        _, second_valid = layer.add(np.array([[np.nan, 4.0, 4.0]]), np.array([3.0]))
        np.testing.assert_array_equal(first_valid, [[True, True, False]])
        np.testing.assert_array_equal(second_valid, [[False, True, True]])
        stats = layer.finish(202501, 12.0, None)
        self.assertFalse(stats["errors"])
        self.assertEqual(stats["valid"], 4)
        self.assertEqual(stats["cells"], 6)
        self.assertEqual(stats["unmasked_nonfinite"], 1)
        self.assertAlmostEqual(stats["missing_pct"], 100 / 3)
        self.assertAlmostEqual(stats["valid_area_km2"], 8.0)
        self.assertAlmostEqual(stats["valid_area_pct"], 200 / 3)
        # The two cells at 4 each represent three times the area of a first-row cell.
        self.assertAlmostEqual(stats["area_weighted_mean"], 3.25)
        self.assertAlmostEqual(stats["area_weighted_std"], np.sqrt(1.9375))
        self.assertEqual(stats["minimum"], 0.0)
        self.assertEqual(stats["maximum"], 4.0)

    def test_native_cell_area_increases_towards_equator(self):
        areas = cell_areas(6800)
        self.assertEqual(areas.shape, (6800,))
        self.assertTrue(np.all((areas > 0.20) & (areas < 0.32)))
        self.assertTrue(np.all(np.diff(areas) > 0))

    def test_unknown_target_is_neither_a_negative_nor_a_fire(self):
        target = spec("burned_area", "target", "int8")
        values = np.ma.array([0, -1, 1, 0, -128], mask=[0, 0, 0, 0, 1], dtype=np.int8)
        stats = scan(target, values)
        self.assertFalse(stats["errors"])
        self.assertEqual(stats["counts"], {"0": 2, "1": 1})
        self.assertEqual(stats["valid"], 3)
        self.assertAlmostEqual(stats["missing_pct"], 40.0)
        self.assertTrue(scan(target, [-1, -1])["errors"])
        self.assertTrue(scan(target, [0, 2])["errors"])

    def test_signed_weather_and_water_measurements_are_allowed(self):
        for name in ("tmin", "tmean", "era5_u10", "era5_v10", "awra_etot"):
            with self.subTest(name=name):
                self.assertFalse(scan(spec(name), [-2.0, 0.0, 1.0])["errors"])
        for name in ("precipitation", "vp3pm", "time_since_peak"):
            with self.subTest(name=name):
                self.assertTrue(scan(spec(name), [-2.0, 0.0, 1.0])["errors"])

    def test_distinguish_warning_from_loss_of_precision(self):
        self.assertFalse(scan(spec("kndvi"), [0.0, 1.0])["warnings"])
        review = scan(spec("kndvi"), [0.0, 1.25])
        self.assertTrue(review["warnings"])
        self.assertFalse(review["errors"])
        rounded = scan(spec("tmean"), np.array([0.0, 1.0 + 2.0**-40], dtype=np.float64))
        self.assertTrue(any("float32" in error for error in rounded["errors"]))
        counts = spec("ignitions", dtype="int32")
        self.assertFalse(scan(counts, np.array([0, 2**24], dtype=np.int32))["errors"])
        self.assertTrue(scan(counts, np.array([0, 2**24 + 1], dtype=np.int32))["errors"])

    def test_integral_categories_and_reserved_codes(self):
        vegetation = spec("vegetation", "categorical_static", "int32")
        stats = scan(vegetation, [0, 17, 99])
        self.assertFalse(stats["errors"])
        self.assertEqual(stats["counts"], {"0": 1, "17": 1, "99": 1})
        landform = spec("iwashashi", "categorical_static", "float32")
        self.assertTrue(scan(landform, [1.0, 1.5])["errors"])
        self.assertTrue(scan(landform, [1, -(2**63)])["errors"])


class MetadataTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ds = Dataset(str(Path(tmp.name) / "field.nc"), "w")
        self.addCleanup(self.ds.close)
        self.ds.createDimension("cell", 2)

    def target(self, fill=-128):
        return self.ds.createVariable("burned_area", "i1", ("cell",), fill_value=fill)

    def test_documented_units_and_undocumented_units(self):
        warnings = []
        for name, units in (("awra_etot", "mm"), ("tmean", "degC"), ("era5_msl", "Pa"),
                            ("vp9am", "hPa"), ("era5_u10", "m s-1"), ("cape_dmax", "J/kg"),
                            ("tsf", "months"), ("kndvi", "")):
            check_units(name, units, warnings)
        self.assertFalse(warnings)
        check_units("precipitation", "", warnings)
        self.assertTrue(warnings)
        for name, units in (("era5_msl", "hPa"), ("tmean", "K"), ("vp9am", "Pa")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                check_units(name, units, [])

    def test_spatial_reference_is_not_a_quality_mask(self):
        field = spec("kndvi")
        var = self.ds.createVariable(field.key, "f4", ("cell",))
        var.coordinates = "spatial_ref"
        self.ds.createVariable("spatial_ref", "i4")
        check_quality_flags(self.ds, var, field, [])
        var.ancillary_variables = "quality_index"
        with self.assertRaises(ValueError):
            check_quality_flags(self.ds, var, field, [])

    def test_unapproved_flags_on_primary_or_separate_variable(self):
        field = spec("tmean")
        var = self.ds.createVariable(field.key, "f4", ("cell",))
        var.flag_masks = np.array([1, 2], dtype=np.int16)
        with self.assertRaises(ValueError):
            check_quality_flags(self.ds, var, field, [])
        var.delncattr("flag_masks")
        flags = self.ds.createVariable("qc", "i1", ("cell",))
        flags.flag_meanings = "good suspect"
        with self.assertRaises(ValueError):
            check_quality_flags(self.ds, var, field, [])

    def test_category_legend_requests_review(self):
        field = spec("vegetation", "categorical_static", "int32")
        var = self.ds.createVariable(field.key, "i4", ("cell",))
        var.flag_values = np.array([0, 1], dtype=np.int32)
        var.flag_meanings = "woodland grassland"
        warnings = []
        check_quality_flags(self.ds, var, field, warnings)
        self.assertTrue(warnings)

    def test_target_bounds_must_retain_both_observed_codes(self):
        var = self.target()
        check_target_metadata(var)
        for attr, value in (("valid_min", 1), ("valid_max", 0), ("valid_range", [1, 1]),
                            ("valid_range", [-1, 0]), ("missing_value", [-1, 1])):
            with self.subTest(attr=attr, value=value):
                var.setncattr(attr, np.asarray(value, dtype=np.int8))
                with self.assertRaises(ValueError):
                    check_target_metadata(var)
                var.delncattr(attr)

    def test_target_fill_cannot_mask_zero(self):
        with self.assertRaises(ValueError):
            check_target_metadata(self.target(fill=0))

    def test_only_identity_target_packing_is_supported(self):
        var = self.target()
        var.scale_factor = 1.0
        var.add_offset = 0.0
        check_target_metadata(var)
        # A flipped mapping swaps the meaning of observed 0 and 1.
        for scale, offset in ((-1.0, 1.0), (0.5, 0.0), (1.0, 1.0)):
            with self.subTest(scale=scale, offset=offset):
                var.scale_factor = scale
                var.add_offset = offset
                with self.assertRaises(ValueError):
                    check_target_metadata(var)


if __name__ == "__main__":
    unittest.main()
