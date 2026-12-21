"""Exercise the native policy inputs with three synthetic regional fragments."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

STEP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STEP), str(STEP.parent / "08_spatial_model/tests")]
from spatial_fixture import make_runs
from build_master import CONTRACT, build, digest, read_json, write_json
from forecast_inputs import Forecast, dates, regions, frozen
from policy_context import prepare, write
from selection import rank


class MasterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.base = Path(temp.name)
        cls.targets, cls.features, _ = make_runs(cls.base, 7, "1")
        cls.ids = np.arange(3, dtype=np.int64)
        source = cls.base / "models/R01/2025"
        source.mkdir(parents=True)
        records = []
        with np.load(cls.targets / "07_july/R01/membership.npz") as member:
            for key in ("fragment_id", "global_block_id"):
                p = source / (key + "s.npy")
                np.save(p, member[key])
                records.append(dict(path=p.name, sha256=digest(p)))
        write_json(source / "FORECAST_SOURCE.json", dict(
            year=2025, target_month=202507, region_id=1, region_label="1",
            source_contract_sha256=CONTRACT, region_sha256="d"*64, prediction_files=records))

    def test_master(self):
        folder = self.base / "master"
        build(self.features, self.targets, 7, "1", 2021, self.ids, self.base, folder)
        index = read_json(folder / "MASTER_DATA_MANIFEST.json")
        rt = read_json(folder / index["runtime_receipt"]["path"])
        self.assertEqual(rt["year_months"]["2021"], [202101, 202102, 202103, 202104])
        self.assertEqual(rt["target_files"][-1]["path"], "HISTORICAL_TARGET_STORE/monthly/202007.npz")
        self.assertFalse((folder / "EVALUATION_ONLY_TARGETS").exists())
        run = folder / "RUNTIME_MMAP"
        np.testing.assert_array_equal(np.load(run / "native_cell_ids.npy")[:, :2],
                                      [[0, 1], [4, 5], [8, 9]])
        valid = np.load(run / "validity_2021.npy")
        values = np.load(run / "values_2021.npy")
        self.assertEqual(values.shape, (3, 4, 16, 22))
        self.assertEqual(valid[0, -1, 1], ((1 << 22) - 1) ^ (1 << 12))
        self.assertTrue(np.isnan(values[0, -1, 1, 12]))
        self.assertEqual(np.load(run / "categorical_statics.npy").dtype, np.int64)
        with h5py.File(folder / "DELIVERED_FEATURE_PARTITIONS/ignitions/2021.h5") as f:
            self.assertEqual(f["values"].dtype, np.int32)
            np.testing.assert_array_equal(f["values"][:, :, 0].T, values[:, :, 0, 8])
            self.assertFalse(f["valid"][:, :, 2:].any())

        context = self.base / "preexisting"
        write(context / "regions/R01.json", {"master": str(folder)})
        region, = regions(7, "1")
        forecasts = self.base / "forecasts"
        activity = dict(year=2021, target_month=202107, input_cutoff=dates(7, 2021)[-1],
                        training_end=202007, distribution=dict(mean=1.25, N=3))
        value = Forecast(rank(7, "1", 2021, 1.25, self.ids, np.array([1., 5., 3.])),
                         activity, "test")
        checksum = prepare(forecasts, self.base, region, 2021, value, native=context)
        reread = frozen(forecasts, 2021, region, {})
        self.assertEqual(reread.fingerprint, checksum)
        self.assertEqual(reread.ranking.original.tolist(), [1])
        self.assertEqual(reread.ranking.candidates.tolist(), [1, 2, 0])

    def test_reject_different_order(self):
        with self.assertRaisesRegex(ValueError, "forecast domain"):
            build(self.features, self.targets, 7, "1", 2021, self.ids[::-1],
                  self.base, self.base / "wrong")
