"""Checks for the December national filter. No regional outcomes are read."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

STEP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STEP.parent / "09_regional_policies"))
sys.path.insert(0, str(STEP))

from december import (
    _cohort_filter,
    _merge,
    _opposite_support,
    _percentile,
    _regional,
    _residual,
    _thin,
    select,
    SPATIAL_MASS_CUTOFF,
)
from december_policy import LABELS, archive_directory


def forecast(ids, scores):
    return SimpleNamespace(
        ranking=SimpleNamespace(ids=np.asarray(ids), logits=np.asarray(scores))
    )


def empty_issue():
    return (
        {label: ([], []) for label in LABELS},
        {label: forecast([i], [0.0]) for i, label in enumerate(LABELS)},
    )


class DecemberNational(unittest.TestCase):
    def test_all_regions_and_empty_union(self):
        branches, forecasts = empty_issue()
        ids, receipt = select(branches, forecasts)
        self.assertEqual(ids.dtype, np.dtype("int64"))
        self.assertFalse(ids.size)
        self.assertFalse(any(receipt["stage_counts"].values()))
        self.assertFalse(receipt["outcomes_used"])
        branches["10"] = branches.pop("10.0")
        with self.assertRaisesRegex(ValueError, "40 December"):
            select(branches, forecasts)

    def test_rank_ties_and_unselected_scores(self):
        regional = forecast([4, 2, 1], [6.0, 6.0, 1.0]).ranking
        ids, _, _, raw, rate, mass = _regional(regional, [2], [4])
        np.testing.assert_array_equal(ids, [2, 4])
        np.testing.assert_array_equal(raw, [6.0, 6.0])
        self.assertAlmostEqual(rate, np.log(1.5 / 3))
        np.testing.assert_allclose(mass, np.log(1.5 / (2 + np.exp(-2.5))))
        with self.assertRaisesRegex(ValueError, "score ranking"):
            _regional(regional, [4], [2])
        with self.assertRaisesRegex(ValueError, "outside"):
            _regional(regional, [2], [5])
        with self.assertRaisesRegex(ValueError, "finite"):
            _regional(forecast([3], [np.nan]).ranking, [], [])

    def test_boundary_uses_each_score_maximum_and_both_sources(self):
        branches, forecasts = empty_issue()
        forecasts["10.0"] = forecast([41, 42], [1.0, -5.0])
        branches["10.0"] = ([41], [])
        forecasts["10.1"] = forecast([41, 45], [8.0, 9.0])
        branches["10.1"] = ([], [41])
        ids, model, policy, raw, rate, mass = _merge(branches, forecasts)
        np.testing.assert_array_equal(ids, [41])
        self.assertTrue(model[0] and policy[0])
        self.assertEqual(raw[0], 8.0)
        self.assertAlmostEqual(rate[0], np.log(0.75))
        self.assertAlmostEqual(mass[0], np.log(1.5 / (1 + np.exp(-3))))

    def test_branch_support_and_cohorts(self):
        ids = np.asarray([90000, 90001, 90002, 90100])
        model = np.asarray([True, True, False, False])
        policy = np.asarray([True, False, True, True])
        support = _opposite_support(ids, model, policy)
        np.testing.assert_array_equal(support, [2, 2, 2, 0])
        np.testing.assert_array_equal(
            _cohort_filter(model, policy, np.asarray([0.2, 0.0, 0.0, 0.2]), support),
            [False, False, True, True],
        )
        np.testing.assert_allclose(
            _percentile(np.array([1.0, 1.0, 2.0])), [1 / 3, 1 / 3, 5 / 6]
        )

    def test_residual_floors_after_each_stage(self):
        # 100 model-only alerts lose two and then one. Equal risks keep smaller IDs.
        ids = np.arange(105)
        keep = np.ones(105, bool)
        tied = np.ones(105)
        _residual(ids, keep, ids < 100, tied, tied, tied)
        np.testing.assert_array_equal(ids[~keep], [97, 98, 99])
        _residual(ids, keep, ids < 30, tied, tied, tied)
        np.testing.assert_array_equal(ids[~keep], [97, 98, 99])

    def test_spatial_thinning_is_sequential_and_strict(self):
        ids = np.array([900000, 900001, 900100])
        keep = np.ones(3, bool)
        _thin(ids, keep, np.full(3, SPATIAL_MASS_CUTOFF))
        self.assertTrue(keep.all())
        _thin(ids, keep, np.array([0.1, 0.2, 0.05]))
        np.testing.assert_array_equal(keep, [False, True, True])

    @unittest.skipUnless(
        os.environ.get("DECEMBER_ARCHIVE_2026"), "Optional historical archive"
    )
    def test_original_archive(self):
        root = Path(os.environ["DECEMBER_ARCHIVE_2026"])
        branches, forecasts = {}, {}
        for label in LABELS:
            regional = archive_directory(root, label)
            scores = root / "regions" / label / "forecasts" / "2026"
            frozen = json.loads((regional / "SELECTION_FREEZE.json").read_bytes())
            branches[label] = frozen["model_block_ids"], frozen["policy_block_ids"]
            forecasts[label] = forecast(
                np.load(scores / "global_block_ids.npy", allow_pickle=False),
                np.load(scores / "raw_logits.npy", allow_pickle=False),
            )
        ids, trace = select(branches, forecasts)
        result = (
            root
            / "policy_runs/all_regions_20261101T070000Z/national_block_filter_v1/20261117_v1/national/2026"
        )
        reference = json.loads((result / "NATIONAL_FILTER.json").read_bytes())
        expected = result / "final_filtered_block_ids.npy"
        self.assertEqual(
            sha256(expected.read_bytes()).hexdigest(), reference["file_sha256"]
        )
        np.testing.assert_array_equal(ids, np.load(expected, allow_pickle=False))
        for field, value in trace.items():
            self.assertEqual(reference[field], value)


if __name__ == "__main__":
    unittest.main()
