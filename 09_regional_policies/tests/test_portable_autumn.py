"""Exercise the shipped September–November rules without operational stores."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portable.autumn import neighbours, november, september
from portable.autumn.common import booster, models
from portable_autumn import ROOT, plans, select, yearly
from selection import rank, read


class PortableAutumnTests(unittest.TestCase):
    def test_coverage_and_annual_decisions(self):
        for month, count in ((9, 28), (10, 28), (11, 32)):
            self.assertEqual(len(plans(month)), count)
            for doc in plans(month):
                label = str(doc["region"])
                for year in range(2021, 2026):
                    annual = yearly(month, label, year)
                    self.assertEqual(annual["cap_percent"], doc["caps"][str(year)])
            with self.assertRaisesRegex(ValueError, "approval reference"):
                select(month, 2027, {}, read(ROOT / f"approval_{month:02}.json"))
        with self.assertRaises(ValueError):
            yearly(11, "1", 2027)

    def test_fitted_ensemble_and_settings(self):
        self.assertEqual(len(models()), 235)
        for key in models():
            self.assertTrue((ROOT / "weights" / (key + ".txt.gz")).is_file())
        for month, r, key in [(9, 10, "risk_2025"), (10, 7, "own_2022")]:
            model = booster(month, r, key)
            x = np.zeros((1, model.num_feature()), np.float32)
            self.assertTrue(np.isfinite(model.predict(x, num_threads=1)).all())
        # Region 23's border calculation needs a longer prefix than region 10 uses itself.
        self.assertEqual(models()["09/R10/risk_2025"]["trees"], 400)

    def test_spatial_footprint(self):
        ids = np.array([1234, 1235, 1245], dtype=np.int64)
        graph = neighbours.geometry(ids)
        np.testing.assert_array_equal(graph.toarray(), [[1, 1, 0], [1, 1, 0], [0, 0, 1]])
        other = np.array([1236, 1500], dtype=np.int64)
        centers, edges = neighbours.footprint(ids, [other])
        self.assertEqual(centers.tolist(), [1234, 1235, 1245, 1236])
        np.testing.assert_array_equal(edges[:, :3].toarray(), graph.toarray())

    def test_november_survivors(self):
        values = {"a": np.arange(100, dtype=float)}
        rule = dict(
            wrapper="SINGLE_CAP_30", conditions=[dict(feature="a", operator="<=", quantile=0.25)]
        )
        doc = dict(region=1, keep_all_under=50, steps=1)
        with patch.object(november, "read", return_value=[dict(combination="OR", rules=[rule])]):
            ids = np.arange(100)
            self.assertEqual(november.apply(doc, ids, values, 75).tolist(), ids[25:].tolist())
            with self.assertRaisesRegex(ValueError, "cannot meet"):
                november.apply(doc, ids, values, 70)

    def test_small_regional_pools_need_no_archived_forecasts(self):
        ids = np.arange(120)
        scores = np.arange(120, dtype=np.float32)
        for month in (10, 11):
            context = {
                doc["region"]: dict(
                    ranking=rank(
                        month,
                        str(doc["region"]),
                        2025,
                        0.0 if (month, doc["region"]) == (11, 4) else 0.4,
                        ids,
                        scores,
                    ),
                    master=Path("unused"),
                )
                for doc in plans(month)
            }
            picks = select(month, 2025, context, {})
            for label, (original, policy) in picks.items():
                self.assertEqual(len(original), 0)
                np.testing.assert_array_equal(policy, context[int(label)]["ranking"].candidates)
        a = rank(9, "26", 2025, 60, ids, scores)
        self.assertEqual(len(september.choose(plans(9)[25], 2025, {26: a}, None, 0, [], {})), 0)


if __name__ == "__main__":
    unittest.main()
