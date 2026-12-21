"""Numerical checks for the spatial fit, including gaps and fallback choices."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seasonal_normalisation import SeasonalFit


def dates(years):
    return [year * 100 + month for year in range(2001, 2001 + years) for month in range(1, 13)]


def fit_values(x):
    fit = SeasonalFit(len(x), dates(x.shape[1] // 12))
    fit.add(0, x, np.isfinite(x))
    return fit.finish()


class SeasonalTests(unittest.TestCase):
    def test_regional_years_have_equal_weight_and_global_values_do_not(self):
        x = np.full((1, 24, 16), np.nan)
        x[0, :12, :2] = [1, 3]
        x[0, 12:, 0] = 5
        out = fit_values(x)
        self.assertEqual(out["absolute_mean"], 3)
        self.assertAlmostEqual(out["absolute_scale"], np.sqrt(8 / 3))
        np.testing.assert_allclose(out["regional"][:, 0], 3.5)
        np.testing.assert_allclose(out["regional"][:, 1], np.sqrt(2.75))
        np.testing.assert_allclose(out["regional"][:, 2], 3e-6)
        np.testing.assert_allclose(out["seasonal_mean"], 3.5)
        np.testing.assert_allclose(out["seasonal_scale"], np.sqrt(2.75))
        np.testing.assert_array_equal(out["fallback_flags"], 3)
        np.testing.assert_array_equal(out["support_years"][0, 0, :3], [2, 1, 0])

    def test_six_year_threshold_sample_scale_and_zero_variance(self):
        x = np.full((1, 72, 16), np.nan)
        x[0, :, 0] = np.arange(72) // 12
        x[0, :60, 1] = 8.0
        x[0, :, 2] = 6.0
        out = fit_values(x)
        regional_mean, regional_sd, _ = out["regional"][0]
        self.assertNotEqual(regional_mean, 6.0)
        np.testing.assert_allclose(out["seasonal_mean"][0, 0, :3], [2.5, regional_mean, 6])
        np.testing.assert_allclose(out["seasonal_scale"][0, 0, :3],
                                   [np.std(np.arange(6), ddof=1), regional_sd, regional_sd])
        np.testing.assert_array_equal(out["fallback_flags"][0, 0, :4], [0, 3, 2, 3])
        np.testing.assert_array_equal(out["support_years"][0, 0, :4], [6, 5, 6, 0])

    def test_stable_local_scale_is_floored(self):
        x = np.full((1, 72, 16), np.nan)
        x[0, :, 0] = np.arange(72) // 12
        x[0, :, 1] = 1000
        out = fit_values(x)
        _, rs, eps = out["regional"][0]
        self.assertEqual(out["fallback_flags"][0, 0, 0], 4)
        np.testing.assert_allclose(out["seasonal_scale"][0, 0, 0], 0.1 * rs + eps)

    def test_constant_field_and_combined_flags(self):
        x = np.full((1, 84, 16), -100.0)
        x[:, :, 1] = np.nan
        out = fit_values(x)
        self.assertAlmostEqual(out["absolute_scale"], 1e-4)
        np.testing.assert_allclose(out["seasonal_scale"], 1.1e-4)
        np.testing.assert_array_equal(out["fallback_flags"][0, 0, :2], [6, 7])

    def test_month_alignment_and_split_batches_match_direct_statistics(self):
        calendar = dates(9)[10:-2]
        rng = np.random.default_rng(309)
        x = rng.integers(-40, 41, size=(4, len(calendar), 16)).astype(np.float32)
        x[0, :12] = np.inf
        x[2, :, 2] = np.nan
        valid = np.isfinite(x)
        fit = SeasonalFit(4, calendar)
        fit.add(2, x[2:], valid[2:])
        fit.add(0, x[:2], valid[:2])
        out = fit.finish()
        self.assertAlmostEqual(out["absolute_mean"], np.mean(x[valid], dtype=np.float64))
        self.assertAlmostEqual(out["absolute_scale"], np.std(x[valid], dtype=np.float64))
        for cm in range(12):
            month = np.asarray(calendar) % 100 == cm + 1
            observed = x[1, month, 4].astype(np.float64)
            self.assertEqual(out["support_years"][0, cm, 1], 7)
            self.assertEqual(out["support_years"][2, cm, 2], 0)
            np.testing.assert_allclose(out["seasonal_mean"][1, cm, 4], observed.mean())
            np.testing.assert_allclose(out["seasonal_scale"][1, cm, 4], observed.std(ddof=1))
        for key in ("seasonal_mean", "seasonal_scale", "support_years", "fallback_flags"):
            self.assertEqual(out[key].shape, (4, 12, 16))
            self.assertEqual(out[key].dtype, np.float32 if key.startswith("seasonal_") else np.uint8)
        self.assertEqual(out["regional"].shape, (12, 3))
        self.assertEqual(out["regional"].dtype, np.float64)

    def test_unsupported_and_nonfinite_values(self):
        x = np.full((1, 24, 16), np.nan)
        with self.assertRaisesRegex(ValueError, "No observed"):
            fit_values(x)
        x[:, 1::12] = 0
        with self.assertRaisesRegex(ValueError, "calendar month 1$"):
            fit_values(x)
        fit = SeasonalFit(1, dates(2))
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            fit.add(0, x, np.ones_like(x, dtype=bool))

    def test_dates_and_count_limits(self):
        for calendar in ([], [200100], [200113], [200101] * 2, [200102, 200101],
                         [200101.0], dates(256)):
            with self.assertRaises(ValueError):
                SeasonalFit(1, calendar)
        out = fit_values(np.ones((1, 12 * 255, 16)))
        np.testing.assert_array_equal(out["support_years"], 255)

    def test_reject_invalid_batches_incomplete_or_repeated_work(self):
        fit = SeasonalFit(2, dates(1))
        x = np.zeros((1, 12, 16))
        valid = np.ones_like(x, dtype=bool)
        for args in ((-1, x, valid), (2, x, valid), (0, x, valid.astype(int)),
                     (0, x, valid[:, :10]), (0, x[:, :, :8], valid[:, :, :8])):
            with self.assertRaises(ValueError):
                fit.add(*args)
        fit.add(0, x, valid)
        with self.assertRaisesRegex(ValueError, "twice"):
            fit.add(0, x, valid)
        with self.assertRaisesRegex(ValueError, "Missing regional blocks"):
            fit.finish()
        fit.add(1, x, valid)
        fit.finish()
        with self.assertRaisesRegex(ValueError, "finished"):
            fit.finish()
        with self.assertRaisesRegex(ValueError, "finished"):
            fit.add(0, x, valid)


if __name__ == "__main__":
    unittest.main()
