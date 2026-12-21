"""Set cover, the HiGHS neighbourhood solver and historical settings."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_engine import check_assets, select_cells
from cell_geometry import GRID
from optimisation import improve, solve_patch


class OptimisationTests(unittest.TestCase):
    def test_release_settings_and_empty_selections(self):
        cfg, refs = check_assets()
        self.assertEqual(len(refs), 63)
        self.assertEqual(sum(v["selected"] for v in refs.values()), 447139)
        self.assertEqual(cfg["prune_months"], [11])
        grid = np.zeros(GRID, bool)
        for month in range(1, 13):
            cells, qa = select_cells(month, 2028, np.array([], dtype=np.int64), grid)
            self.assertEqual(len(cells), 0)
            self.assertIsNone(qa["exact_match"])
            self.assertEqual(qa["tolerance_m"], 0.0 if 9 <= month <= 11 else 1e-6)

    def test_local_solver_preserves_all_constraints(self):
        cfg, _ = check_assets()
        graph = csr_matrix([[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 1, 1, 1]])
        current = np.array([True, True, True, False])
        np.testing.assert_array_equal(solve_patch(graph, current, cfg), ~current)
        np.testing.assert_array_equal(solve_patch(graph, ~current, cfg), ~current)
        with self.assertRaises(ValueError):
            solve_patch(csr_matrix([[1, 0], [1, 0]]), np.array([True, False]), cfg)

    def test_historical_patch_limit_and_november_cleanup(self):
        cfg, _ = check_assets()
        # Four candidates within 6 km. Only the last covers all three targets.
        g = (
            np.array([0, 1, 2, 3, 6], np.int64),
            np.array([0, 1, 2, 0, 1, 2], np.int32),
            3,
        )
        ids = np.arange(4, dtype=np.int64)
        chosen = np.array([True, True, True, False])
        report = improve(ids, g, chosen, 2025, cfg, replay_patches=1)
        self.assertEqual(report["improvements"], 1)
        np.testing.assert_array_equal(chosen, [False, False, False, True])
        chosen[:] = True
        report = improve(ids, g, chosen, 2025, cfg, replay_patches=0, prune=True)
        self.assertEqual(report["patches"], 0)
        self.assertEqual(report["pruned"], 3)
        np.testing.assert_array_equal(chosen, [False, False, False, True])
