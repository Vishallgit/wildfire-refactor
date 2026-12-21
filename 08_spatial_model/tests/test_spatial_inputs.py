"""Spatial coverage, region identity and tile-level equivalence with Step 6."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

STEP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STEP), str(STEP / "tests")]
from spatial_fixture import make_runs, forecast_only
from preprocess_features import prepared_region
from spatial_inputs import Inputs, region_registry


class SpatialInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.targets, cls.features, cls.fitted = make_runs(cls.root)
        cls.forecast = forecast_only(cls.features, cls.root / "forecast")

    def training_region(self):
        data = Inputs(self.features, self.fitted, [12], "10.0", self.targets)
        region, = data.regions
        return data.region(region)

    def test_all_monthly_models_and_split_regions(self):
        registry = region_registry()
        self.assertEqual(len(registry), 383)
        self.assertEqual([sum(m == month for m, _ in registry) for month in range(1, 13)],
                         [39, 38, 35, 33, 29, 25, 26, 30, 28, 28, 32, 40])
        self.assertEqual(registry[12, "10.0"][0], 10)
        self.assertEqual(registry[12, "10.1"][0], 40)
        self.assertNotIn((12, "10"), registry)

    def test_spatial_labels_require_local_completeness_each_year(self):
        region = self.training_region()
        np.testing.assert_array_equal(region.blocks, [0, 1, 2])
        self.assertEqual(list(region.vocab_sizes), [6, 5, 4])
        years, y, mask = region.training()
        self.assertEqual(list(years), list(range(2004, 2021)))
        self.assertEqual(y.shape, (17, 3))
        self.assertEqual(mask.dtype, np.bool_)
        # The second block has a known burn but an unobserved cell in 2004.
        np.testing.assert_array_equal(y[0], [0, 1, -1])
        np.testing.assert_array_equal(mask[0], [True, False, False])
        # Spatial training uses both blocks again as soon as coverage recovers.
        self.assertTrue(mask[1:].all())
        self.assertEqual(mask.sum(), 49)
        np.testing.assert_array_equal(y[1], [0, 1, 0])

    def test_tile_gather_and_forecast_match_step_6(self):
        training = self.training_region()
        separate = Inputs(self.forecast, self.fitted, [12], "10.0")
        prediction = separate.region(separate.regions[0])
        self.assertEqual(training.binding, prediction.binding)
        indices = np.array([2, 0], dtype=np.int64)
        with self.assertRaises(ValueError):
            prediction.batch(2004, indices)
        with self.assertRaises(ValueError):
            prediction.training()
        for region, years in ((training, [2004, 2021]), (prediction, [2021])):
            with region.cache(self.root):
                for year in years:
                    with prepared_region(self.features, self.fitted, 12, "10.0", year) as reader:
                        expected = reader.spatial.batch(0, 3)
                    batch = region.batch(year, indices)
                    for name in ("absolute", "anomaly", "valid", "member", "positions",
                                 "numeric", "numeric_valid", "categories"):
                        np.testing.assert_array_equal(batch[name], expected[name][indices], err_msg=name)
                    np.testing.assert_array_equal(batch["calendar"], expected["calendar"])
                    self.assertEqual(batch["target"], 11)
                    if year == 2021:
                        self.assertFalse(batch["valid"][1, -1, 1, 12])
                        self.assertEqual(batch["anomaly"][1, -1, 1, 12], 0)

    def test_reject_same_size_edit_even_with_original_timestamp(self):
        path = self.features / "features/precipitation.nc"
        original = path.read_bytes()
        info = path.stat()
        times = (info.st_atime_ns, info.st_mtime_ns)
        self.addCleanup(os.utime, path, ns=times)
        self.addCleanup(path.write_bytes, original)
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        os.utime(path, ns=times)
        with self.assertRaisesRegex(ValueError, "Step 6.*precipitation.nc"):
            self.training_region()

    def test_reject_invalid_training_selection(self):
        with self.assertRaises(ValueError):
            Inputs(self.features, self.fitted, [12], "10", self.targets)
        with self.assertRaises(ValueError):
            Inputs(self.features, self.fitted, list(range(1, 13)), None, self.targets)
        with self.assertRaises(ValueError):
            Inputs(self.forecast, self.fitted, [12], "10.0", self.targets)

    def test_reject_inconsistent_target_observations(self):
        path = self.targets / "12_december/R10/HISTORICAL_TARGET_STORE/monthly/200412.npz"
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        with np.load(path, allow_pickle=False) as src:
            arrays = dict(src)
        arrays["complete_observation_loss_mask"][1] = True
        np.savez(path, **arrays)
        with self.assertRaises(ValueError):
            self.training_region().training()


if __name__ == "__main__":
    unittest.main()
