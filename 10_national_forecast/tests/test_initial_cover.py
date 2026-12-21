"""Regression cases for the deterministic Step 10D cover."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from initial_cover import initial_cover


def solve(rows, targets, seconds=None):
    ptr = np.cumsum([0] + list(map(len, rows)), dtype=np.int64)
    indices = np.array([t for row in rows for t in row], dtype=np.int32)
    chosen, stats = initial_cover(ptr, indices, targets, seconds)
    return np.flatnonzero(chosen).tolist(), stats


class InitialCoverTests(unittest.TestCase):
    def test_lazy_scores_and_stable_row_ties(self):
        rows, stats = solve([[0, 2], [0, 1], [1, 2], []], 3)
        self.assertEqual(rows, [0, 1])
        self.assertEqual(stats["heap_recalculations"], 4)
        self.assertEqual(stats["candidates_tested"], 1)

    def test_reverse_deletion(self):
        rows, stats = solve([[0, 1, 2, 3], [0, 1, 4], [2, 3, 5]], 6, 0)
        self.assertEqual(rows, [1, 2])
        self.assertEqual(stats["greedy"], 3)
        self.assertEqual(stats["redundant_deletions"], 1)

    def test_swap_and_second_pass(self):
        graph = [[2, 3, 4], [0, 3, 4], [1, 3], [1, 2]]
        self.assertEqual(solve(graph, 5, 0)[0], [0, 1, 2])
        rows, stats = solve(graph, 5)
        self.assertEqual(rows, [1, 3])
        self.assertEqual(stats["swaps"], 1)
        self.assertEqual(stats["selected"], 2)
        self.assertEqual(stats["candidates_tested"], 3)
        self.assertFalse(stats["timed_out"])

    def test_joint_target_blocks_an_otherwise_valid_swap(self):
        # Row 2 can replace either of rows 0 and 1 but loses target 3
        # if both are removed together.
        rows, stats = solve([[0, 1, 2, 3], [3, 4, 5, 6], [0, 4], [1, 2, 5, 6, 7]], 8)
        self.assertEqual(rows, [0, 1, 3])
        self.assertEqual(stats["swaps"], 0)

    def test_empty_invalid_and_infeasible_graphs(self):
        self.assertEqual(solve([], 0)[0], [])
        self.assertEqual(solve([[], [], []], 0)[0], [])
        for ptr, ix, targets in (
            ([0, 1, 0, 1], [0], 1),
            ([0, 1], [0, 1], 2),
            ([0, 2], [1, 0], 2),
            ([0, 2], [0, 0], 1),
            ([0, 1], [-1], 1),
            ([0, 1], [1], 1),
            ([0, 1], [0], 2),
            ([0], [], 1),
        ):
            with self.subTest(ptr=ptr, ix=ix), self.assertRaises(ValueError):
                initial_cover(ptr, np.array(ix, dtype=np.int32), targets)
        with self.assertRaises(ValueError):
            initial_cover([0], [], 0, seconds=-1)
