"""Small target-only deliveries with real NetCDF calendars and masked codes."""

from datetime import date
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from target_source import TargetSource


SHAPE = (2, 3)
JAN = np.array([[1, 0, -1], [0, -128, 1]], dtype=np.int8)
FEB = np.zeros(SHAPE, dtype=np.int8)
MAR = np.array([[0, 1, 1], [0, 0, 1]], dtype=np.int8)


class TargetSourceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "01_target" / "MODIS_VNP64A1_BA_005_Aus.nc"
        self.path.parent.mkdir()

    def write(self, months=(1, 2, 3), planes=(JAN, FEB, MAR), *, dy=1, dx=1, chunked=True):
        with netCDF4.Dataset(self.path, "w") as ds:
            ds.createDimension("band", len(months))
            band = ds.createVariable("band", "i4", ("band",))
            band.units = "days since 2027-01-01"
            band[:] = [(date(2027, m, 1) - date(2027, 1, 1)).days for m in months]
            for name, n, first, step in (("lat", 2, -44, dy), ("lon", 3, 110, dx)):
                ds.createDimension(name, n)
                ds.createVariable(name, "f8", (name,))[:] = (first + 0.005 * np.arange(n))[::step]
            chunks = (len(months), 1, 2) if chunked else None
            var = ds.createVariable("burned_area", "i1", ("band", "lat", "lon"),
                                    fill_value=-128, chunksizes=chunks)
            var[:] = np.stack(planes)[:, ::dy, ::dx]

    def test_orientation_calendar_mask_and_read_order(self):
        for dy, dx in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            with self.subTest(dy=dy, dx=dx):
                self.write((3, 1, 2), (MAR, JAN, FEB), dy=dy, dx=dx)
                with TargetSource(self.root, [202701, 202702, 202703], shape=SHAPE) as src:
                    self.assertEqual(src.path, self.path.resolve())
                    self.assertEqual(src.header["reverse_lat"], dy < 0)
                    self.assertEqual(src.header["reverse_lon"], dx < 0)
                    self.assertTrue(any("out of order" in w for w in src.warnings))
                    json.dumps(src.header, allow_nan=False)
                    np.testing.assert_array_equal(src.read(202703), MAR)
                    result = src.read(202701)
                    self.assertEqual(result.dtype, np.int8)
                    np.testing.assert_array_equal(result, np.where(JAN == -128, -1, JAN))
                    np.testing.assert_array_equal(src.read(202702), FEB)
                    result[:] = 0
                    self.assertEqual(src.read(202701)[0, 0], 1)
                with self.assertRaises(RuntimeError):
                    src.read(202701)

    def test_intervening_month_is_never_decoded(self):
        bad = np.full(SHAPE, 9, np.int8)
        self.write(planes=(JAN, bad, MAR))
        with TargetSource(self.root, [202701, 202703], shape=SHAPE) as src:
            np.testing.assert_array_equal(src.read(202703), MAR)
            with self.assertRaisesRegex(ValueError, "not requested"):
                src.read(202702)
            self.assertEqual(src.read(202701)[0, 0], 1)
        with TargetSource(self.root, [202701, 202702], shape=SHAPE) as src:
            self.assertEqual(src.read(202701)[0, 0], 1)
            with self.assertRaisesRegex(ValueError, "2027-02"):
                src.read(202702)

    def test_rejects_empty_observation_but_accepts_observed_zeros(self):
        unknown = np.array([[-128, -1, -1], [-1, -128, -128]], np.int8)
        self.write(planes=(unknown, FEB, MAR), chunked=False)
        with TargetSource(self.root, [202701, 202702], shape=SHAPE) as src:
            with self.assertRaisesRegex(ValueError, "unknown"):
                src.read(202701)
            np.testing.assert_array_equal(src.read(202702), FEB)

    def test_invalid_requests_and_calendar(self):
        for dates in ([], [202713], [202700], ["202701"], [202701, 202701]):
            with self.subTest(dates=dates), self.assertRaises(ValueError):
                TargetSource(self.root, dates)
        with self.assertRaisesRegex(ValueError, "Missing"):
            with TargetSource(self.root, [202701], shape=SHAPE):
                self.fail("Missing file accepted")
        self.write()
        with self.assertRaisesRegex(ValueError, "missing"):
            with TargetSource(self.root, [202704], shape=SHAPE):
                self.fail("Missing date accepted")
        self.write(months=(1, 1, 3))
        with self.assertRaisesRegex(ValueError, "Duplicate month"):
            with TargetSource(self.root, [202703], shape=SHAPE):
                self.fail("Duplicate calendar accepted")

    def test_grid_placeholder_and_metadata(self):
        self.write()
        with self.assertRaisesRegex(ValueError, "shape"):
            with TargetSource(self.root, [202701]):
                self.fail("Reduced grid accepted as a national grid")
        with netCDF4.Dataset(self.path, "r+") as ds:
            ds.placeholder = "true"
        with self.assertRaisesRegex(ValueError, "Dummy"):
            with TargetSource(self.root, [202701], shape=SHAPE):
                self.fail("Placeholder accepted")
        with netCDF4.Dataset(self.path, "r+") as ds:
            ds.delncattr("placeholder")
            ds["burned_area"].missing_value = np.int8(1)
        with self.assertRaisesRegex(ValueError, "hides"):
            with TargetSource(self.root, [202701], shape=SHAPE):
                self.fail("Burned cells masked by metadata")

    def test_changed_file_rejected_at_close(self):
        self.write()
        with patch("target_source.identity", return_value=(1, 1, 10, 20)) as stamp:
            with self.assertRaisesRegex(ValueError, "changed"):
                with TargetSource(self.root, [202701], shape=SHAPE) as src:
                    src.read(202701)
                    stamp.return_value = (1, 1, 10, 21)


if __name__ == "__main__":
    unittest.main()
