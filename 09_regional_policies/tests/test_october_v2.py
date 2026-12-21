"""Exercise both the retrospective replacement and prospective October decisions."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portable.autumn import october
from portable_autumn import plans, select, yearly
from selection import rank


class OctoberRegionTests(unittest.TestCase):
    def test_annual_limits(self):
        for year, pct in zip(range(2021, 2026), (20, 15, 100, 15, 100), strict=True):
            self.assertEqual(yearly(10, "3", year, october_v2=True), {"cap_percent": pct})
            self.assertEqual(yearly(10, "3", year)["cap_percent"], min(98, pct))
            self.assertEqual(yearly(10, "4", year, october_v2=True), yearly(10, "4", year))
        with self.assertRaises(ValueError):
            yearly(10, "3", 2027, october_v2=True)

    def test_real_selector_and_baseline_context(self):
        rng = np.random.default_rng(305)
        doc = plans(10)[2]
        names = sorted(
            (set(doc["auxiliary"]["models_2023"]["fields"]) - {"local_rank10"})
            | {
                "kndvi_may_jul",
                "awra_s0_may_jul",
                "cape_dmax_may_jul",
                "tmax_jul",
                "precipitation_jul",
            }
        )
        ids = 675100 + np.arange(100)
        X = rng.random((len(ids), len(names))).astype("f4")
        logits = X[:, names.index("spatial_logit")]
        a = rank(10, "3", 2021, 30, ids, logits)
        matrix = dict(ids=ids, names=names, X=X, pool=a.order[:90], balanced=rng.random(len(ids)))
        for year, pct in ((2021, 20), (2023, 100)):
            captured, prior = {}, {}
            other = np.array([], dtype=np.int64)
            old = october.choose(doc, year, a, None, min(98, pct), other, matrix=matrix)
            selection = october.choose(
                doc,
                year,
                a,
                None,
                pct,
                other,
                matrix=matrix,
                october_v2=True,
                october_matrices=captured,
                historical_context=prior,
            )
            np.testing.assert_array_equal(prior[3], old)
            np.testing.assert_array_equal(captured[3]["names"], names)
            np.testing.assert_array_equal(captured[3]["X"], X)
            self.assertEqual(len(selection), len(a.candidates) * pct // 100)
            self.assertFalse(np.array_equal(selection, old))
            np.testing.assert_array_equal(selection, a.candidates[np.isin(a.candidates, selection)])

    def test_neighbours_receive_the_intended_revision(self):
        for year in (2025, 2027):
            docs = plans(10)
            context = {}
            for doc in docs:
                r = doc["region"]
                a = rank(
                    10, str(r), year, 1, r * 1000 + np.arange(100), -np.arange(100, dtype=float)
                )
                context[r] = dict(ranking=a, master=Path("unused"))
            settings = (
                {}
                if year == 2025
                else dict(
                    year=year,
                    month=10,
                    approval_reference="fixture",
                    as_of_reviewed=True,
                    auxiliary_model_key=2025,
                    authorize_region28=True,
                    cap_percent={str(d["region"]): 23 for d in docs if d["future_cap_review"]},
                )
            )

            def pick(doc, year, a, master, pct, other, **options):
                prior = options["historical_context"]
                if doc["region"] == 3:
                    self.assertEqual(pct, 100 if year == 2025 else 23)
                    if prior is not None:
                        prior[3] = a.candidates[:1]
                    return a.candidates[1:2]
                if doc["region"] == 4:
                    self.assertEqual(3000 in other, year == 2025)
                    self.assertEqual(3001 in other, year == 2027)
                return a.original

            with patch.object(october, "choose", side_effect=pick):
                chosen = select(10, year, context, settings, october_v2=True)
            np.testing.assert_array_equal(chosen["3"][1], [3001])
