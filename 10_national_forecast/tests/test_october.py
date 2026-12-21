"""Synthetic October checks with ties, shared blocks and separate policy sources."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "09_regional_policies"))
import october
from regional_inputs import october_mode


def matrix(ids, fields):
    names = np.array(list(fields.values()) + ["spatial_logit"])
    return dict(
        ids=ids, names=names, X=np.zeros((len(ids), len(names)), dtype=np.float32)
    )


class OctoberNationalTests(unittest.TestCase):
    def setUp(self):
        self.branches = {r: ([], []) for r in range(1, 29)}
        self.r3 = 675100 + 30 * np.arange(10)
        self.r4 = 676100 + 30 * np.arange(10)
        self.shared = 675005
        self.branches[3] = (np.append(self.r3, self.shared), self.r3[::2])
        self.branches[4] = (self.r4, np.append(self.r4, self.shared))
        self.matrices = {
            3: matrix(self.r3[::-1], october.R3_FIELDS),
            4: matrix(self.r4[::-1], october.R4_FIELDS),
        }
        self.ids = np.r_[self.shared, self.r3, self.r4]

    def test_tied_isolated_blocks_and_shared_source(self):
        # All ranks tie. The highest IDs are pruned first. Isolated blocks
        # cannot qualify for a restoration requiring a nearby supporter.
        for year, n3, n4, versions in (
            (2021, 4, 4, ["v3", "v5", "v6"]),
            (2022, 4, 5, ["v4", "v5", "v6"]),
            (2023, 10, 3, ["v6"]),
            (2024, 5, 3, ["v4", "v5", "v6"]),
            (2025, 10, 3, ["v6"]),
        ):
            with self.subTest(year=year):
                got, trace = october.adjust(
                    year, self.ids, self.branches, self.matrices
                )
                np.testing.assert_array_equal(
                    got, np.r_[self.shared, self.r3[:n3], self.r4[:n4]]
                )
                self.assertEqual([s["version"] for s in trace["stages"]], versions)
                self.assertEqual(trace["after"], len(got))
                self.assertEqual(trace["stages"][-1]["national_count"], len(got))
                json.dumps(trace, allow_nan=False)

    def test_2023_uses_policy_branch_even_if_missing_from_v2_filter(self):
        branches = {str(r): v for r, v in self.branches.items()}
        before = np.setdiff1d(self.ids, self.r4[:2])
        got, trace = october.adjust(2023, before, branches, self.matrices)
        np.testing.assert_array_equal(np.setdiff1d(got, before), self.r4[:2])
        self.assertEqual(trace["stages"][-1]["restored"], 2)

    def test_2024_restores_only_supported_originals(self):
        ids = np.array([675100, 675101, 675201, 675202, 675305])
        # Keep one anchor, restore its neighbour and a mutually supporting pair.
        actual = october._region4(
            2024,
            ids,
            np.ones(5, bool),
            {k: np.zeros(5) for k in october.R4_FIELDS},
            np.ones(5, bool),
            np.zeros(5, bool),
        )
        np.testing.assert_array_equal(ids[actual], ids[:4])

    def test_missing_or_inconsistent_inputs(self):
        with self.assertRaisesRegex(ValueError, "28 regional"):
            october.adjust(2021, self.ids, {3: self.branches[3]}, self.matrices)
        with self.assertRaisesRegex(ValueError, "outside"):
            october.adjust(2021, [1], self.branches, self.matrices)
        with self.assertRaisesRegex(ValueError, "matrices"):
            october.adjust(2021, self.ids, self.branches, {})
        self.matrices[3]["ids"] = self.r3 + 1
        with self.assertRaisesRegex(ValueError, "missing"):
            october.adjust(2021, self.ids, self.branches, self.matrices)

    def test_after_2025_no_historical_amendments(self):
        self.assertEqual(october_mode({"october_version": "v2"}, 2027, "auto"), "v2")
        with self.assertRaises(ValueError):
            october_mode({"october_version": "v2"}, 2027, "v6")
        got, trace = october.adjust(2027, self.ids, None, None)
        np.testing.assert_array_equal(got, self.ids)
        self.assertFalse(trace["historical"])
        self.assertEqual(trace["stages"], [])
