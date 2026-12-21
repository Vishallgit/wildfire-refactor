"""December selector, annual count guards, feature preparation and optional release replay."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

STEP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STEP))
from december_features import build
from december_policy import (LABELS, RANK, _apply, _condition, _plan, _rank, _rule,
                             archive_directory, load_features, required_features, select)


class DecemberPolicyTests(unittest.TestCase):
    def test_all_plans_and_split(self):
        self.assertEqual(len(LABELS), 40)
        self.assertEqual(sum(len(_plan(k)["stages"]) for k in LABELS), 3380)
        self.assertEqual(_plan("10.0")["budget"]["fraction"], 0.9)
        self.assertEqual(_plan("10.1")["budget"]["activity_floor"], 50)
        self.assertEqual(_plan("10.1")["budget"]["multiplier"], 40)
        self.assertEqual(_plan("13")["terminal_score_cap"], 700)
        self.assertEqual(required_features("17"), [])
        with self.assertRaises(ValueError):
            _plan("10")

    def test_inclusive_quantiles_and_missing(self):
        condition = dict(feature="x", operator="<=", quantile=0.25)
        a = np.array([1, 2, 2, 4, 5, np.nan, np.inf])
        np.testing.assert_array_equal(_condition(condition, a), [1, 1, 1, 0, 0, 0, 0])
        self.assertFalse(_condition(condition, np.ones(4)).any())
        self.assertFalse(_condition(condition, np.full(3, np.nan)).any())
        columns = {"x": a}
        second = dict(feature="x", operator=">=", quantile=0.5)
        pair = dict(conditions=[condition, second], wrapper="EACH_PARENT_CAP_30")
        self.assertFalse(_rule(pair, np.arange(7), columns).any())
        pair["wrapper"] = "JOINT_CAP_30"
        np.testing.assert_array_equal(_rule(pair, np.arange(7), columns), [0, 1, 1, 0, 0, 0, 0])

    def test_score_rank_and_terminal_guard(self):
        np.testing.assert_array_equal(_rank(np.array([8., 4., 4., 1.])), [.875, .5, .5, .125])
        self.assertNotIn(RANK, required_features("10.1"))
        stop = dict(stages=[], terminal_score_cap=2)
        np.testing.assert_array_equal(_apply(stop, 2026, np.array([11, 7, 9]), {}), [11, 7])
        with self.assertRaisesRegex(ValueError, "approved stop"):
            _apply(_plan("24"), 2027, np.array([], dtype=int), {})

    def test_feature_alignment(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.npz"
            np.savez(path, block_ids=np.array([9, 1]), feature_names=np.array(["x", RANK]),
                     values=np.array([[10., 7.], [20., 6.]]))
            features = load_features(path, [1, 9])
            self.assertEqual(list(features), ["x"])
            np.testing.assert_array_equal(features["x"], [20., 10.])
            with self.assertRaises(ValueError):
                load_features(path, [10])

    def test_prepare_from_step_5_and_6(self):
        sys.path.insert(0, str(STEP.parent / "08_spatial_model" / "tests"))
        from spatial_fixture import make_runs, forecast_only
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            targets, combined, fit = make_runs(base, label="10.1")
            forecast = forecast_only(combined, base / "forecast")
            targets.rename(base / "unavailable")
            ids = np.arange(3)
            direct = build(combined, fit, "10.1", 2021, ids, full_ids=ids)
            self.assertEqual(set(direct), set(required_features("10.1")))
            shuffled = build(forecast, fit, "10.1", 2021, [2, 0], full_ids=ids)
            for name in direct:
                np.testing.assert_array_equal(direct[name][[2, 0]], shuffled[name])

    @unittest.skipUnless(os.environ.get("DECEMBER_ARCHIVE_2026"), "Optional December 2026 replay")
    def test_original_archive(self):
        from selection import rank, combine
        root = Path(os.environ["DECEMBER_ARCHIVE_2026"])
        for label in LABELS:
            with self.subTest(label=label):
                directory = archive_directory(root, label)
                inputs = root / "regions" / label / "forecasts" / "2026"
                summary = json.loads((directory / "SUMMARY.json").read_text())
                ids = np.load(inputs / "global_block_ids.npy", allow_pickle=False)
                scores = np.load(inputs / "raw_logits.npy", allow_pickle=False)
                result = rank(12, label, 2026, summary["activity_expected_count"], ids, scores)
                self.assertEqual(len(result.candidates), summary["policy_starting_alerts"])
                features = (load_features(directory / "POLICY_FEATURES.npz", result.candidates)
                            if required_features(label) else {})
                selected = select(label, 2026, result.candidates, features, full_ids=ids, logits=scores)
                union = combine(result, result.original, selected, 12, label)
                expected = json.loads((directory / "SELECTION_FREEZE.json").read_text())
                np.testing.assert_array_equal(result.original, expected["model_block_ids"])
                np.testing.assert_array_equal(selected, expected["policy_block_ids"])
                np.testing.assert_array_equal(union, expected["combined_block_ids"])


if __name__ == "__main__":
    unittest.main()
