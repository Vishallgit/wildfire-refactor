"""Exercise real NetCDF coordinate handling with small in-memory files."""

import sys
import unittest
from pathlib import Path
from uuid import uuid4

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatial_checks import check_grid


class SpatialChecks(unittest.TestCase):
    shape = (3, 5)

    def grid(self, dtype="f8", dims=("band", "lat", "lon")):
        ds = Dataset(f"{uuid4().hex}.nc", "w", diskless=True, persist=False)
        self.addCleanup(ds.close)
        ds.createDimension("band", 1)
        for name, n, origin in (("lat", 3, -44), ("lon", 5, 110)):
            ds.createDimension(name, n)
            coord = ds.createVariable(name, dtype, (name,), fill_value=-999)
            coord[:] = origin + 0.005 * np.arange(n)
        return ds, ds.createVariable("value", "f4", dims)

    def test_optional_metadata_and_precision(self):
        for dtype in ("f4", "f8"):
            ds, var = self.grid(dtype, ("lat", "lon"))
            self.assertEqual(check_grid(ds, var, self.shape), (False, False, []))
            ds["lat"].units, ds["lon"].units = "degrees_N", "degree east"
            self.assertEqual(check_grid(ds, var, self.shape), (False, False, []))
            ds["lon"][0] = 110.000006
            if dtype == "f4":
                self.assertEqual(check_grid(ds, var, self.shape), (False, False, []))
            else:
                with self.assertRaisesRegex(ValueError, "lon"):
                    check_grid(ds, var, self.shape)

    def test_axis_flags_and_no_mutation(self):
        ds, var = self.grid()
        for name, flags in (("lat", (True, False)), ("lon", (True, True)), ("lat", (False, True))):
            before = ds[name][:][::-1]
            ds[name][:] = before
            lat, lon, messages = check_grid(ds, var, self.shape)
            self.assertEqual((lat, lon), flags)
            self.assertEqual(len(messages), sum(flags))
            self.assertIn("reversed", messages[0])
            np.testing.assert_array_equal(ds[name][:], before)

    def test_wrong_shape_or_dimensions(self):
        ds, var = self.grid()
        with self.assertRaisesRegex(ValueError, "shape"):
            check_grid(ds, var)
        ds, var = self.grid(dims=("lon", "lat"))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            check_grid(ds, var, self.shape)

    def test_bad_coordinates(self):
        ds, var = self.grid()
        for value in (-999, np.nan, np.inf, -43.99, -43.994):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "lat"):
                ds["lat"][1] = value
                check_grid(ds, var, self.shape)
        ds["lat"][:] = -44 + 0.005 * np.arange(3)
        ds["lon"][:] += 0.001
        with self.assertRaisesRegex(ValueError, "lon"):
            check_grid(ds, var, self.shape)

    def test_missing_coordinate_and_contradictory_units(self):
        ds, var = self.grid()
        ds["lon"].units = "degrees_north"
        with self.assertRaisesRegex(ValueError, "units"):
            check_grid(ds, var, self.shape)
        ds.renameVariable("lat", "old_lat")
        with self.assertRaisesRegex(ValueError, "lat"):
            check_grid(ds, var, self.shape)

    def test_cf_mapping_and_epsg(self):
        ds, var = self.grid()
        crs = ds.createVariable("reference", "i4")
        var.grid_mapping = "reference: lat lon"
        crs.grid_mapping_name = "latitude_longitude"
        crs.epsg_code = "EPSG:4326"
        crs.crs_wkt = 'GEOGCS["WGS 84",DATUM["WGS",AUTHORITY["EPSG","6326"]],AUTHORITY["EPSG","4326"]]'
        self.assertEqual(check_grid(ds, var, self.shape), (False, False, []))
        crs.grid_mapping_name = "transverse_mercator"
        with self.assertRaisesRegex(ValueError, "grid_mapping_name"):
            check_grid(ds, var, self.shape)
        crs.grid_mapping_name = "latitude_longitude"
        for code in (3857, "EPSG:28355", "urn:ogc:def:crs:EPSG::4283"):
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, "EPSG"):
                crs.epsg_code = code
                check_grid(ds, var, self.shape)

    def test_explicit_projected_and_non_wgs84_declarations(self):
        cases = (
            ("crs", "EPSG:28355 - GDA94 / MGA zone 55"),
            ("epsg_code", 3857.0),
            ("epsg", "3857.0"),
            ("spatial_ref", "+proj=utm +zone=55 +south +datum=WGS84 +units=m +no_defs"),
            ("proj4", "+proj=longlat +datum=NAD83 +no_defs"),
            ("crs", "urn:ogc:def:crs:EPSG::4283"),
        )
        for key, value in cases:
            with self.subTest(key=key, value=value):
                ds, var = self.grid()
                ds.crs = "EPSG:4326"
                var.grid_mapping = "ref: lat lon"
                ref = ds.createVariable("ref", "i4")
                ref.setncattr(key, value)
                with self.assertRaisesRegex(ValueError, "EPSG:4326"):
                    check_grid(ds, var, self.shape)

    def test_geographic_crs_variants_and_unknown_text(self):
        ds, var = self.grid()
        for value in (4326.0, "EPSG:4326 - WGS 84", "urn:ogc:def:crs:EPSG::4326",
                      "+proj=longlat +datum=WGS84 +no_defs", "OGC:CRS84"):
            with self.subTest(value=value):
                ds.setncattr("crs", value)
                self.assertEqual(check_grid(ds, var, self.shape), (False, False, []))
        ds.crs = "unverified local coordinate system"
        warnings = check_grid(ds, var, self.shape)[2]
        self.assertTrue(any("Cannot resolve crs" in msg for msg in warnings))

    def test_explicit_crs_without_mapping(self):
        ds, var = self.grid()
        ds.crs = "EPSG:3857"
        with self.assertRaisesRegex(ValueError, "EPSG"):
            check_grid(ds, var, self.shape)
        ds.crs = "EPSG:4326"
        var.spatial_ref = 'PROJCRS["Example",ID["EPSG",3857]]'
        with self.assertRaisesRegex(ValueError, "Projected"):
            check_grid(ds, var, self.shape)


if __name__ == "__main__":
    unittest.main()
