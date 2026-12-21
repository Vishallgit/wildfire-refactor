"""Synthetic tests for initial support and the historical activity bounds."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from activity import InitialSupport, activity_counts


class InitialSupportTests(unittest.TestCase):
    def test_all_61_months_matter_and_freeze_is_immutable(self):
        support = InitialSupport(4)
        complete = np.ones(4, dtype=bool)
        for month in range(61):
            complete[:] = True
            if month in (0, 30, 60):
                complete[month // 30] = False
            if month == 60:
                with self.assertRaises(ValueError):
                    support.freeze()
            support.update(complete)
        result = support.freeze()
        self.assertEqual(result.dtype, np.bool_)
        np.testing.assert_array_equal(result, [False, False, False, True])
        with self.assertRaises(ValueError):
            result[0] = True
        with self.assertRaises(ValueError):
            result.setflags(write=True)
        with self.assertRaises(ValueError):
            support.update(complete)
        np.testing.assert_array_equal(result, support.freeze())

    def test_empty_support_is_preserved(self):
        for size in (0, 2):
            with self.subTest(size=size):
                support = InitialSupport(size)
                for _ in range(61):
                    support.update(np.zeros(size, dtype=bool))
                np.testing.assert_array_equal(support.freeze(), np.zeros(size, dtype=bool))

    def test_invalid_updates_do_not_consume_months(self):
        for size in (-1, True, 1.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                InitialSupport(size)
        support = InitialSupport(2)
        for bad in (np.ones(3, bool), np.ones((2, 1), bool), np.ones(2, np.uint8),
                    np.ma.array([True, False], mask=[True, False])):
            with self.assertRaises(ValueError):
                support.update(bad)
        for _ in range(61):
            support.update(np.ones(2, bool))
        np.testing.assert_array_equal(support.freeze(), [True, True])


def counts(eligible, observed, labels, support, month=202003):
    return activity_counts(month, np.array(eligible, np.uint8), np.array(observed, np.uint8),
                           np.array(labels, np.int8), np.array(support, bool))


class ActivityCountsTests(unittest.TestCase):
    def test_partial_burn_and_unresolved_neighbour(self):
        # The last positive is outside initial support and cannot affect any total.
        result = counts([4, 16, 3, 12], [1, 15, 3, 12], [1, -1, 0, 1],
                        [True, True, True, False], np.int64(202003))
        self.assertEqual(result, {
            "month": 202003, "purpose": "HISTORICAL_TARGET", "support": "S_initial",
            "support_blocks": 3, "positive_blocks": 1, "known_blocks": 2,
            "unknown_blocks": 1, "exact_count_available": False, "exact_count": None,
            "lower_count": 1, "upper_count": 2, "observed_members": 19,
            "eligible_members": 23, "complete_observation_blocks": 1,
        })
        self.assertFalse(any(isinstance(v, np.generic) for v in result.values()))

    def test_partial_positive_is_conclusive(self):
        result = counts([8, 3, 1], [1, 3, 0], [1, 0, -1], [True, True, False])
        self.assertIs(result["exact_count_available"], True)
        self.assertEqual(result["exact_count"], 1)
        self.assertEqual(result["complete_observation_blocks"], 1)
        self.assertEqual(result["lower_count"], result["upper_count"])

    def test_observed_zero_and_wide_totals(self):
        result = counts([16] * 100, [16] * 100, [0] * 100, [True] * 100)
        self.assertIs(result["exact_count_available"], True)
        self.assertEqual(result["exact_count"], 0)
        self.assertEqual(result["observed_members"], 1600)
        self.assertEqual(result["eligible_members"], 1600)

    def test_no_support_has_no_exact_count(self):
        for result in (counts([1], [1], [0], [False]), counts([], [], [], [])):
            self.assertIs(result["exact_count_available"], False)
            self.assertIsNone(result["exact_count"])
            for key in ("positive_blocks", "support_blocks", "lower_count", "upper_count",
                        "observed_members", "eligible_members", "complete_observation_blocks"):
                self.assertEqual(result[key], 0)

    def test_invalid_observations_or_strict_labels(self):
        for e, o, label in ((0, 0, -1), (17, 16, -1), (1, 2, 1), (4, 0, 1),
                            (4, 3, 0), (4, 4, -1), (1, 1, 2), (2, 1, -2)):
            with self.subTest(case=(e, o, label)), self.assertRaises(ValueError):
                counts([e], [o], [label], [True])

    def test_invalid_month_alignment_and_types(self):
        for month in (202000, 202013, "202001", 202001.5, True):
            with self.subTest(month=month), self.assertRaises(ValueError):
                counts([1], [1], [0], [True], month)
        with self.assertRaises(ValueError):
            counts([1, 2], [1], [0], [True])
        with self.assertRaises(ValueError):
            counts([1], [1], [[0]], [True])
        with self.assertRaises(ValueError):
            activity_counts(202001, np.array([1], np.uint8), np.array([1], np.uint8),
                            np.array([0], np.int8), np.array([1], np.uint8))


if __name__ == "__main__":
    unittest.main()
