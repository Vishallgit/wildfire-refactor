"""National, state and pyroregion comparisons on the fixed historical footprint."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from historical_comparison import History, totals
from prepare_map_data import membership


class ComparisonTests(unittest.TestCase):
    def test_totals_keep_unassigned_and_omit_incomparable(self):
        labels = np.array([0, 1, 1, 2, 2, 2], np.uint8)
        ids = np.array([0, 2, 3, 4])
        self.assertEqual(
            totals(labels, ids, np.array([True, True, True, False]), 3),
            ([1, 1, 2], [1, 1, 1]),
        )
        self.assertEqual(
            totals(labels, ids[:0], np.empty(0, bool), 3), ([0, 0, 0], [0, 0, 0])
        )

    def test_complete_reference_and_new_forecasts(self):
        history = History()
        for m in range(1, 13):
            data = history.months[str(m)]
            national = data["geographies"]["australia"][0]
            end = 2026 if m == 1 else 2025
            self.assertEqual(national["comparableYears"], list(range(2004, end + 1)))
            self.assertEqual(
                national["comparableBlockCount"], 1719350 if m == 12 else 1736982
            )
            self.assertNotIn("forecast", national)
            use = history.coverage[m]
            ids = np.sort(
                np.concatenate((np.flatnonzero(use)[:100], np.flatnonzero(~use)[:4]))
            )
            history.update(203000 + m, ids)
            self.assertEqual(national["forecast"], {"2030": 100})
            self.assertEqual(national["releasedForecast"], {"2030": 104})
            for axis, n in [("states", 9), ("pyroregions", 18)]:
                areas = history.areas(data, axis)
                self.assertEqual(len(areas), n + 1)
                self.assertEqual(sum(a["forecast"]["2030"] for a in areas), 100)
                self.assertEqual(sum(a["releasedForecast"]["2030"] for a in areas), 104)

    def test_mixed_land_membership(self):
        grid = np.zeros((4, 9000), bool)
        grid[0, 0] = grid[3, 3] = grid[1, 4] = True
        np.testing.assert_array_equal(membership(np.array([0, 1]), grid), [32769, 16])
        with self.assertRaisesRegex(ValueError, "without any eligible land"):
            membership(np.array([2]), grid)
