"""Independent Step 10D geometry checks and boundary regressions."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_coverage import verify


def problem(base=(), helpers=(), blocks=(), native=()):
    return SimpleNamespace(
        original_native_candidates=np.asarray(base, dtype=np.int64),
        additional_native_ids=np.asarray(helpers, dtype=np.int64),
        candidate_native_ids=np.union1d(base, helpers).astype(np.int64),
        protected_block_ids=np.asarray(blocks, dtype=np.int64),
        protected_native_ids=np.asarray(native, dtype=np.int64),
    )


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.eligible = np.zeros((6800, 9000), dtype=bool)

    def test_empty_selection(self):
        empty = np.array([], dtype=np.int64)
        self.assertEqual(verify(problem(), empty, self.eligible, 0)["selected"], 0)
        with self.assertRaisesRegex(ValueError, "Missed protected block"):
            verify(problem(blocks=[0]), empty, self.eligible, 0)

    def test_near_boundary_and_alternative_witness(self):
        # At row 187 the first cell is the nearest on the reduced-latitude
        # sphere but 5000.0848 m away on WGS84. The helper is 4999.2104 m away.
        target = 187 * 9000
        first, helper = 183 * 9000 + 11, 196 * 9000
        self.eligible.ravel()[[first, helper, target]] = True
        p = problem([first], [helper], native=[target])
        with self.assertRaisesRegex(ValueError, "Missed protected native"):
            verify(p, [first], self.eligible, 0)
        result = verify(p, [first, helper], self.eligible, 0)
        self.assertEqual(result["selected_gap_helpers"], 1)
        self.assertEqual(result["missed_native"], 0)
        json.dumps(result)

    def test_millimetre_cutoff(self):
        # Nine grid steps due north give 5000.000375 m from row 7 and
        # 4999.995982 m from row 8. A spherical shortcut cannot decide this.
        for row, inside in [(7, False), (8, True)]:
            candidate, target = 9000 * row, 9000 * (row + 9)
            self.eligible.ravel()[[candidate, target]] = True
            p = problem([candidate], native=[target])
            if inside:
                self.assertEqual(
                    verify(p, [candidate], self.eligible, 0)["selected"], 1
                )
            else:
                with self.assertRaisesRegex(ValueError, "Missed protected native"):
                    verify(p, [candidate], self.eligible, 1e-6)

    def test_real_coastal_block_and_two_distinct_target_sets(self):
        selected = [16246482]
        native = [16255488, 16255489, 16264488, 16264489, 16264490, 16264491]
        self.eligible.ravel()[selected + native] = True
        p = problem(selected, blocks=[1015122], native=native)
        result = verify(p, selected, self.eligible, 1e-6)
        self.assertEqual(result["protected_native"], 6)
        self.assertEqual(result["protected_blocks"], 1)
        self.assertEqual(result["missed_blocks"], 0)
        p.protected_block_ids = np.array([0, 1015122])
        with self.assertRaisesRegex(ValueError, "Missed protected block"):
            verify(p, selected, self.eligible, 0)

    def test_reject_invalid_selection_or_tolerance(self):
        self.eligible.ravel()[[0, 2, 3]] = True
        p = problem([0, 1, 2])
        for bad in ([-1], [61200000], [1], [3], [0, 0], [2, 0], [0.5], [[0]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify(p, bad, self.eligible, 0)
        with self.assertRaises(ValueError):
            verify(p, [0], self.eligible, 1)
