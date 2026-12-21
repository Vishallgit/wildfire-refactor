"""Check the history, fixed coverage and evaluation path on a tiny dated NetCDF."""

import csv
import json
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import netCDF4
import numpy as np

STEP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STEP))
import prepare_targets as prep
from geometry import coordinates, regions
from definitions import array_hash
from target_source import TargetSource


class Dates(unittest.TestCase):
    def test_model_month_controls_the_calendar(self):
        for i in range(1, 13):
            dates, evaluation = prep.schedule(i, 2025, "both")
            self.assertEqual(len(dates), 241)
            self.assertEqual(dates[0], 200400 + i)
            self.assertEqual(dates[60], 200900 + i)
            self.assertEqual(dates[-1], 202400 + i)
            self.assertEqual(evaluation, [202500 + i])
            self.assertTrue(set(evaluation).isdisjoint(dates))
            self.assertEqual(prep.schedule(i, 2025, "train"), (dates, []))
            self.assertEqual(prep.schedule(i, 2025, "evaluate"), ([], evaluation))
        self.assertEqual(len(prep.schedule(1, 2027, "train")[0]), 265)

    def test_invalid_or_ambiguous_requests(self):
        with redirect_stderr(StringIO()):
            for args in (["--year", "2020", "--month", "1"],
                         ["--year", "2027", "--month", "all", "--region", "5.1"],
                         ["--year", "2027", "--month", "Feb", "--mode", "forecast"]):
                with self.assertRaises(SystemExit) as error:
                    prep.main(["--data-dir", "test", *args])
                self.assertEqual(error.exception.code, 2)


class DecemberSplit(unittest.TestCase):
    def test_shared_block_has_separate_labels_and_initial_coverage(self):
        # One cell per region, with both parts of former region 10 in block zero.
        owner = np.zeros((4, 12), np.uint8)
        owner.flat[:40] = np.arange(1, 41)
        owner.flat[[0, 1, 9, 39]] = [10, 40, 1, 2]
        labels = [str(i) for i in range(1, 41)]
        labels[9], labels[39] = "10.0", "10.1"
        coords = coordinates(owner.shape)
        geom = [a for _, a in regions(owner, coords[0], "test")]
        info = dict(labels=labels, prefix="test", map_sha256="test",
                    fragments=[1] * 40, cells=[1] * 40,
                    area_km2=[a["effective_area_km2"].sum() for a in geom],
                    slots_sha256=[array_hash(a["native_cell_ids"]) for a in geom],
                    mask_sha256=[array_hash(a["member_mask"]) for a in geom])
        with TemporaryDirectory() as tmp, patch.object(prep, "load_map", return_value=(owner, info)), \
                patch.object(prep, "coordinates", return_value=coords):
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Unknown model label"):
                prep.stores_for_month(12, root, "10")
            dates = prep.schedule(12, 2026, "train")[0][:61]
            for label, index in (("10.0", 10), ("10.1", 40)):
                stores, record = prep.stores_for_month(12, root, label)
                self.assertEqual(record["regions"], [dict(index=index, label=label, fragments=1)])
                store, = stores
                plane = np.zeros_like(owner, dtype=np.int8)
                plane[0, 0] = 1  # Only the outer area burned.
                for date in dates:
                    if date == dates[-1]:
                        plane[0, 1] = -1  # Only the middle area loses coverage.
                    store.add(date, plane)
                store.finish(dates)
                folder = root / f"R{index:02d}"
                with np.load(folder / "membership.npz") as saved:
                    self.assertEqual(saved["region_label"].item(), label)
                    self.assertEqual(saved["global_block_id"].tolist(), [0])
                with np.load(folder / "HISTORICAL_TARGET_STORE/monthly/200412.npz") as saved:
                    self.assertEqual(saved["strict_label"].tolist(), [1 if index == 10 else 0])
                mask = np.load(folder / "ACTIVITY_DATA/S_initial_block_mask.npy")
                self.assertEqual(mask.tolist(), [index == 10])


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.data = self.base / "data"
        self.output = self.base / "results"
        self.path = self.data / "01_target" / "MODIS_VNP64A1_BA_005_Aus.nc"
        self.path.parent.mkdir(parents=True)
        # Two regions share the first national block. Other cells stay unassigned.
        self.map = np.zeros((4, 8), np.uint8)
        self.map[0] = [1, 1, 2, 2, 1, 1, 0, 0]
        self.coords = coordinates(self.map.shape)
        geom = [a for _, a in regions(self.map, self.coords[0], "test")]
        info = dict(labels=["1", "5.1"], prefix="test", map_sha256="test",
                    fragments=[2, 1], cells=[4, 2],
                    area_km2=[a["effective_area_km2"].sum() for a in geom],
                    slots_sha256=[array_hash(a["native_cell_ids"]) for a in geom],
                    mask_sha256=[array_hash(a["member_mask"]) for a in geom])
        for mock in (patch.object(prep, "load_map", return_value=(self.map, info)),
                     patch.object(prep, "coordinates", return_value=self.coords),
                     patch.object(prep, "TargetSource",
                                  side_effect=lambda p, d: TargetSource(p, d, shape=self.map.shape))):
            mock.start()
            self.addCleanup(mock.stop)

    def write(self, dates):
        with netCDF4.Dataset(self.path, "w") as f:
            f.createDimension("band", len(dates))
            band = f.createVariable("band", str, ("band",))
            band[:] = np.array([f"{m//100:04d}-{m%100:02d}" for m in dates], object)
            for name, axis in zip(("lat", "lon"), self.coords):
                f.createDimension(name, len(axis))
                f.createVariable(name, "f8", (name,))[:] = axis
            fire = f.createVariable("burned_area", "i1", ("band", "lat", "lon"), fill_value=-128)
            fire[:] = np.zeros(fire.shape, np.int8)
            fire[:, -1, -1] = 1  # Outside both regions. Also catches accidental indexing of -1.
            if 200901 in dates:
                fire[dates.index(200901), 0, 4] = -1  # Incomplete in the 61st month.
            if 200902 in dates:
                fire[dates.index(200902), 0, 0] = -128  # After the fixed period.
            if 202101 in dates:
                fire[dates.index(202101), 0, :4] = [1, -1, 0, 0]

    def run_prep(self, mode, region=None):
        with redirect_stdout(StringIO()):
            return prep.prepare(self.data, self.output, [1], 2021, mode, region)

    def test_history_and_evaluation_keep_independent_files_and_masks(self):
        history, test = prep.schedule(1, 2021, "both")
        self.write(history + test)
        result = self.run_prep("both")
        report = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "COMPLETE")
        self.assertEqual(report["models"][0]["initial_support_months"], history[:61])
        for region, labels in (("R01", [1, 0]), ("R02", [0])):
            root = result / "01_january" / region
            store = root / "HISTORICAL_TARGET_STORE" / "monthly"
            self.assertEqual(sorted(int(p.stem) for p in store.glob("*.npz")), history)
            with np.load(root / "EVALUATION_ONLY_TARGETS" / "202101" / "202101.npz") as z:
                self.assertEqual(z["strict_label"].tolist(), labels)
                if region == "R01":
                    self.assertEqual(z["complete_observation_loss_mask"].tolist(), [False, True])
        activity = result / "01_january" / "R01" / "ACTIVITY_DATA"
        self.assertEqual(np.load(activity / "S_initial_block_mask.npy").tolist(), [True, False])
        with (activity / "target_counts.csv").open(newline="", encoding="utf-8") as f:
            counts = list(csv.DictReader(f))
        self.assertEqual(len(counts), len(history))
        self.assertEqual(counts[61]["unknown_blocks"], "1")
        self.assertEqual(counts[61]["exact_count"], "")
        self.assertEqual(counts[61]["upper_count"], "1")

    def test_evaluate_alone_accepts_only_requested_date_and_label(self):
        self.write([202101])
        directory = self.run_prep("evaluate", "5.1") / "01_january"
        self.assertFalse((directory / "R01").exists())
        self.assertTrue((directory / "R02" / "membership.npz").exists())
        self.assertFalse(list(directory.rglob("ACTIVITY_DATA")))
        self.assertFalse(list(directory.rglob("HISTORICAL_TARGET_STORE")))
        self.assertFalse(list(directory.rglob("activity_counts.csv")))

    def test_training_can_run_without_held_out_observations(self):
        self.write(prep.schedule(1, 2021, "train")[0])
        result = self.run_prep("train", "5.1")
        self.assertFalse(list(result.rglob("EVALUATION_ONLY_TARGETS")))
        self.assertEqual(len(list(result.rglob("S_initial_block_mask.npy"))), 1)

    def test_missing_or_invalid_data_cannot_publish_a_complete_run(self):
        self.write([202101])
        with self.assertRaisesRegex(ValueError, "missing"):
            self.run_prep("train")
        with netCDF4.Dataset(self.path, "r+") as ds:
            ds["burned_area"][0, 0, 0] = 2
        with self.assertRaisesRegex(ValueError, "Invalid burned_area"):
            self.run_prep("evaluate")
        self.assertFalse(list(self.output.rglob("manifest.json")))
        self.assertTrue(all(p.suffix == ".partial" for p in self.output.iterdir()))


if __name__ == "__main__":
    unittest.main()
