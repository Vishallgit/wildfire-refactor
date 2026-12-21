"""Exercise the portable monthly entry points and all fixed June estimators."""

from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory

import numpy as np

STEP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STEP))

from portable.winter.common import STORE
from portable.winter.numeric import FrozenTrees
from portable.winter.july import peel
from portable.winter.august import distances
from portable_winter import select
from selection import rank
from forecast_inputs import regions
from policy_package import check_month, years
from compare_release import reference_hashes


class ReleaseTests(unittest.TestCase):
    def test_complete_years_and_reference_coverage(self):
        for month in range(1, 13):
            scope = regions(month)
            check_month(month, scope)
            self.assertEqual(set(years(month)), {r.label for r in scope})
            for year in [2026] if month == 12 else range(2021, 2026):
                self.assertEqual(set(reference_hashes(month, year)), set(years(month)))
        self.assertEqual(years(8)["14"]["2023"]["cap_percent"], 10)
        self.assertEqual(years(7)["13"]["2025"]["cap_percent"], 15)

    def test_frozen_estimator_without_pickle(self):
        paths = list((STORE / "6").glob("R*/*.npz"))
        self.assertEqual(len(paths), 44)
        for path in paths:
            estimator = FrozenTrees(path)
            x = np.zeros((5, estimator.feature_count))
            x[0] = np.nan
            self.assertTrue(np.isfinite(estimator.predict(x)).all())

    def test_coverage_ties_and_boundaries(self):
        from scipy.sparse import csr_matrix

        g = csr_matrix([[1, 1], [0, 1], [1, 0]])
        self.assertEqual(
            np.flatnonzero(
                peel(g, np.ones(3, dtype="i8"), np.ones(2, dtype="i8"), 1)
            ).tolist(),
            [0],
        )
        ids = np.array([0, 1, 20, 2249, 2250])
        graph = distances(ids)
        self.assertEqual(graph.getnnz(axis=1).tolist(), [3, 3, 1, 1, 3])
        self.assertAlmostEqual(graph[0, 1], graph[1, 0], places=5)

    def test_rebuilt_feature_store_and_live_june_filters(self):
        import h5py
        from policy_context import write
        from selection import digest

        ids = np.arange(140, dtype=np.int64) + 1125000
        rng = np.random.default_rng(19)
        scores = rng.normal(size=len(ids)).astype(np.float32)
        n = len(ids)
        with TemporaryDirectory() as tmp:
            master = Path(tmp)

            def record(p):
                return dict(
                    path=p.relative_to(master).as_posix(),
                    bytes=p.stat().st_size,
                    sha256=digest(p),
                )

            rt = master / "RUNTIME_MMAP"
            rt.mkdir()
            files = []
            for name, a in dict(
                global_block_ids=ids,
                member_mask=np.ones((n, 16), bool),
                area_km2=np.full((n, 16), 0.2),
                numeric_statics=rng.normal(size=(n, 16, 9)),
                numeric_valid=np.ones((n, 16, 9), bool),
            ).items():
                path = rt / (name + ".npy")
                np.save(path, a)
                files.append(record(path))
            history = []
            for year in range(2004, 2021):
                p = master / f"HISTORICAL_TARGET_STORE/monthly/{year}06.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(p, strict_label=rng.integers(-1, 2, size=n))
                history.append(record(p))
            parts = []
            for name in (
                "awra_s0",
                "awra_sd",
                "kndvi",
                "precipitation",
                "tsf",
                "tmax",
                "vp3pm",
                "awra_e0",
                "cape_dmax",
            ):
                p = master / f"DELIVERED_FEATURE_PARTITIONS/{name}/2021.h5"
                p.parent.mkdir(parents=True, exist_ok=True)
                with h5py.File(p, "w") as h:
                    h.attrs["months"] = "[202101,202102,202103]"
                    h["values"] = rng.normal(size=(3, n, 16))
                    h["valid"] = np.ones((3, n, 16), bool)
                parts.append(record(p))
            receipt = rt / "RUNTIME_RECEIPT.json"
            write(receipt, dict(files=files, target_files=history))
            write(
                master / "MASTER_DATA_MANIFEST.json",
                dict(
                    runtime_receipt=record(receipt), authoritative_files=parts + history
                ),
            )
            for i in range(2, 26):
                with self.subTest(region=i):
                    ranked = rank(6, str(i), 2021, 22.0, ids, scores)
                    got = select(6, str(i), 2021, ranked, master)
                    self.assertTrue(np.isin(got, ranked.candidates).all())
                    self.assertEqual(len(got), len(np.unique(got)))


if __name__ == "__main__":
    unittest.main()
