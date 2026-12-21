"""Standalone April and May checks using synthetic forecasts and fitted assets."""

import unittest

import numpy as np

import portable_spring as spring
from selection import rank


class SpringPolicies(unittest.TestCase):
    def test_all_budgets(self):
        ids = np.arange(250, dtype=np.int64)
        logits = np.linspace(-1, 1, len(ids), dtype=np.float32)
        for m, count in ((4, 33), (5, 29)):
            for r in range(1, count + 1):
                for year in range(2021, 2026):
                    annual = spring.yearly(m, str(r), year)
                    ranking = rank(m, str(r), year, 5.5, ids, logits)
                    self.assertEqual(annual["multiplier"], ranking.multiplier)
        self.assertEqual(spring.yearly(5, "11", 2024)["fraction"], [1, 20])
        self.assertEqual(spring.yearly(5, "11", 2025)["fraction"], [4, 25])
        self.assertEqual(spring.yearly(5, "11", 2027)["fraction"], [4, 25])

    def test_geography_and_candidate_limits(self):
        from .neighbours import graph

        ids = np.asarray([2250 * 400, 2250 * 400 + 1, 2250 * 400 + 40])
        g = graph(ids, 5)
        np.testing.assert_array_equal(g.toarray(), [[1, 1, 0], [1, 1, 0], [0, 0, 1]])
        self.assertEqual(graph(ids, 4)[0, 2], 0)

    def test_direct_branches_preserve_order(self):
        ids = np.arange(250, dtype=np.int64)[::-1]
        logits = np.ones(250, dtype=np.float32)
        for m, label, mean in (
            (4, "1", 4.9),
            (5, "5", 1.5),
            (5, "24", 5.5),
            (5, "16", 5.5),
            (5, "22", 5.5),
        ):
            ranking = rank(m, label, 2025, mean, ids, logits)
            chosen = spring.select(m, label, 2025, ranking, None, None, {})
            n = len(ranking.candidates)
            expected = n // 100 if m == 5 and label in ("16", "22") else n
            np.testing.assert_array_equal(chosen, np.arange(expected))

    def test_may_fitted_models(self):
        from .tree import probabilities

        for r in (2, 11, 14, 18, 19, 21, 23, 25, 26, 27):
            x = np.zeros((2, 20 if r == 2 else 32), np.float32)
            x[1] = np.nan
            for i in range(2 if r == 2 else 3):
                p = probabilities(r, i, x)
                self.assertTrue(np.all((p > 0) & (p < 1)))

    def test_wrong_pool_rejected(self):
        ranking = rank(4, "1", 2025, 2, np.arange(100), np.arange(100, dtype=float))
        ranking.candidates = ranking.candidates[::-1]
        with self.assertRaisesRegex(ValueError, "ranking"):
            spring.select(4, "1", 2025, ranking, None)
