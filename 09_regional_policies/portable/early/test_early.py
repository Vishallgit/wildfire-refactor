"""Small portable policy checks using fabricated scores and no operational data."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import portable_early as early
from portable.early import january, march_one
from selection import digest, rank, registry


def forecast(month, label, year, mean=4.0, count=240):
    ids = np.arange(42000, 42000 + count, dtype=np.int64)
    return rank(
        month, label, year, mean, ids, np.linspace(1, -1, count, dtype=np.float32)
    )


class PolicyChecks(unittest.TestCase):
    def test_rules_and_all_historical_settings(self):
        for month, count in ((1, 39), (2, 38), (3, 35)):
            book = early._rules(month)
            self.assertEqual(len(book), count)
            self.assertEqual(set(book), set(registry()[str(month)]["entries"]))
            for label in book:
                for year in range(2021, 2026):
                    row = early.yearly(month, label, year)
                    self.assertEqual(row["rule_key"], label)
                    self.assertTrue(
                        (early.ROOT.parents[1] / row["rule_file"]).is_file()
                    )
        self.assertEqual(early.yearly(3, "4", 2023)["cap_percent"], 2)
        self.assertEqual(early.yearly(3, "4", 2026)["cap_percent"], 4)
        self.assertTrue(early.yearly(1, "10.1", 2023)["keep_all_candidates"])
        self.assertNotIn("keep_all_candidates", early.yearly(1, "10.1", 2024))

    def test_tree_files_and_numeric_inference(self):
        pairs = [p for p in early._rules(1).values() if "trees" in p]
        self.assertEqual(len(pairs), 29)
        for policy in pairs:
            self.assertEqual(
                digest(early.ROOT / policy["trees"]), policy["tree_sha256"]
            )
        policy = early._rules(1)["2"]
        ranking = forecast(1, "2", 2026)
        x = np.linspace(-1, 1, len(ranking.candidates))
        values = {name: x for name in policy["feature_names"]}
        with patch.object(january, "features", return_value=values):
            selected = january.apply("2", 2026, ranking, None, policy)
        self.assertEqual(len(selected), len(ranking.candidates) * 7 // 100)
        self.assertTrue(np.isin(selected, ranking.candidates).all())
        self.assertTrue(np.all(np.diff(selected) > 0))

    def test_fixed_counts_and_review_stops(self):
        for label in ("33", "37"):
            ranking = forecast(1, label, 2025)
            ids = early.select(1, label, 2025, ranking, None, None, {})
            self.assertEqual(len(ids), early.yearly(1, label, 2025)["annual_count"])
        ranking = forecast(2, "30", 2026)
        with self.assertRaisesRegex(ValueError, "50"):
            early.select(2, "30", 2026, ranking, None, None, {})
        with self.assertRaisesRegex(ValueError, "annual cap"):
            march_one.select_alerts(
                np.arange(100),
                {"x": np.ones(100)},
                [{"feature": "x", "side": "low", "percentile": 50}],
            )

    def test_march_small_pool(self):
        for label in early._rules(3):
            ranking = forecast(3, label, 2026, mean=0.75)
            np.testing.assert_array_equal(
                early.select(3, label, 2026, ranking, None, None, {}),
                ranking.candidates,
            )


if __name__ == "__main__":
    unittest.main()
