"""Synthetic examples for native-cell feature support, weighting and missingness."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from activity_features import summarize


class SummaryTests(unittest.TestCase):
    def test_area_weighting_includes_zero_and_excludes_missing(self):
        rows = summarize("tmin", np.int64(202501), np.array([0, 4, -9999, np.nan], np.float32),
                         np.array([True, True, False, False]), np.array([1., 3., 5., 1.]),
                         np.array([True, False, True, False]))
        full, initial = rows
        self.assertEqual([r["support"] for r in rows], ["full_region", "S_initial"])
        self.assertEqual(full["month"], 202501)
        self.assertEqual(full["valid_native_count"], 2)
        self.assertEqual(full["eligible_native_count"], 4)
        self.assertEqual(full["valid_area_km2"], 4.0)
        self.assertEqual(full["eligible_area_km2"], 10.0)
        self.assertAlmostEqual(full["valid_area_fraction"], 0.4)
        self.assertAlmostEqual(full["mean"], 3.0)
        self.assertAlmostEqual(full["std"], np.sqrt(3.0))
        self.assertEqual(initial["availability"], "OBSERVED")
        self.assertEqual(initial["eligible_native_count"], 2)
        self.assertEqual(initial["valid_native_count"], 1)
        self.assertAlmostEqual(initial["valid_area_fraction"], 1 / 6)
        self.assertEqual(initial["mean"], 0.0)
        self.assertEqual(initial["std"], 0.0)
        json.dumps(rows, allow_nan=False)

    def test_static_without_initial_support_uses_one_row_and_stable_variance(self):
        rows = summarize("elevation", None, np.array([1e12 - 1, 1e12 + 1]),
                         np.ones(2, bool), np.ones(2), None)
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]["month"])
        self.assertAlmostEqual(rows[0]["std"], 1.0)
        self.assertEqual(rows[0]["valid_area_fraction"], 1.0)

    def test_unobserved_and_empty_support_are_distinct(self):
        full, initial = summarize("awra_dd", 202311, np.array([np.nan, -9999.]),
                                  np.zeros(2, bool), np.ones(2), np.zeros(2, bool))
        for row in (full, initial):
            self.assertEqual(row["availability"], "UNAVAILABLE")
            self.assertIsNone(row["mean"])
            self.assertIsNone(row["std"])
            self.assertEqual(row["valid_area_km2"], 0.0)
        self.assertEqual(full["valid_area_fraction"], 0.0)
        self.assertIsNone(initial["valid_area_fraction"])
        self.assertEqual(initial["eligible_native_count"], 0)
        json.dumps([full, initial], allow_nan=False)

    def test_aspect_wraps_at_north_and_respects_area(self):
        full, initial = summarize("aspect_degrees", None, np.array([359., 1., 90.]),
                                  np.ones(3, bool), np.array([1., 1., 2.]),
                                  np.array([True, True, False]))
        self.assertAlmostEqual(initial["mean"], 180.0)
        self.assertTrue(initial["linear_angle_mean_not_recommended"])
        self.assertAlmostEqual(initial["circular_mean_degrees"], 0.0)
        self.assertAlmostEqual(initial["circular_resultant_length"], np.cos(np.deg2rad(1.0)))
        self.assertAlmostEqual(full["circular_mean_degrees"],
                               np.rad2deg(np.arctan2(1, np.cos(np.deg2rad(1.0)))))

    def test_opposing_bearings_and_missing_bearings(self):
        full, initial = summarize("aspect_degrees", None, np.array([0., 180., np.nan]),
                                  np.array([True, True, False]), np.ones(3),
                                  np.array([False, False, True]))
        self.assertIsNone(full["circular_mean_degrees"])
        self.assertEqual(full["circular_resultant_length"], 0.0)
        self.assertIsNone(initial["circular_mean_degrees"])
        self.assertIsNone(initial["circular_resultant_length"])
        self.assertEqual(initial["valid_area_fraction"], 0.0)

    def test_sorted_category_codes_counts_and_areas(self):
        rows = summarize("vegetation", None, np.array([99, 0, 99, 2, -9999], np.int32),
                         np.array([True, True, True, True, False]), np.array([1., 2., 3., 2., 2.]),
                         np.array([False, False, False, False, True]), categorical=True)
        full, initial = rows
        self.assertEqual(full["codes"], [0, 2, 99])
        self.assertEqual(full["counts"], [1, 1, 2])
        self.assertEqual(full["area_km2"], [2., 2., 4.])
        self.assertNotIn("mean", full)
        self.assertEqual(initial["availability"], "UNAVAILABLE")
        for key in ("codes", "counts", "area_km2"):
            self.assertEqual(initial[key], [])
        json.dumps(rows, allow_nan=False)

    def test_float_category_codes_must_be_integral_when_valid(self):
        values = np.array([4., 1.5], np.float32)
        rows = summarize("iwashashi", None, values, np.array([True, False]), np.ones(2),
                         None, categorical=True)
        self.assertEqual(rows[0]["codes"], [4])
        with self.assertRaises(ValueError):
            summarize("iwashashi", None, values, np.ones(2, bool), np.ones(2),
                      None, categorical=True)

    def test_reject_inconsistent_masks_values_and_areas(self):
        values = np.array([1., 2.])
        valid = np.ones(2, bool)
        for data, mask, area, initial in (
                (values, valid[:1], np.ones(2), None),
                (values, valid, np.ones(2), valid[:, None]),
                (values, valid.astype(np.uint8), np.ones(2), None),
                (values, valid, np.array([0., 1.]), None),
                (values, valid, np.array([1., np.inf]), None),
                (np.array([1., np.nan]), valid, np.ones(2), None)):
            with self.assertRaises(ValueError):
                summarize("tmean", 202406, data, mask, area, initial)


if __name__ == "__main__":
    unittest.main()
