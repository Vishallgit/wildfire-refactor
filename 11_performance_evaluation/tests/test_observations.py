"""Step 4 observations decoded from the original NetCDF or evaluation run."""

import json
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import observations as obs
from definitions import array_hash
from geometry import coordinates, regions
from target_store import RegionStore

DATE = 202512
GRID = (4, 8)


class ObservationTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.base = Path(stack.enter_context(TemporaryDirectory()))
        self.run = self.base / "targets"
        self.month = self.run / "12_december"
        self.month.mkdir(parents=True)
        stack.enter_context(
            patch.multiple(
                obs, GRID=GRID, DEFINITIONS=self.base, REGION_COUNTS=(2,) * 12
            )
        )

        # Both blocks are shared. Confirmed burns in a partial fragment count.
        self.plane = np.full(GRID, -1, np.int8)
        self.plane.flat[[0, 2, 4, 31]] = 1
        self.plane.flat[[1, 6, 16]] = 0
        self.land = np.ones(GRID, bool)
        self.land.flat[[4, 6]] = False
        owner = np.tile(np.array([1, 1, 2, 2, 1, 1, 2, 2], np.uint8), (4, 1))
        lat, lon = coordinates(GRID)
        geom = [a for _, a in regions(owner, lat, "test")]
        labels = ["10.0", "10.1"]
        np.savez_compressed(
            self.base / "12_december.npz",
            map_sha256="current",
            labels=labels,
            fragments=[2, 2],
            cells=[16, 16],
            area_km2=[a["effective_area_km2"].sum() for a in geom],
            slots_sha256=[array_hash(a["native_cell_ids"]) for a in geom],
            mask_sha256=[array_hash(a["member_mask"]) for a in geom],
        )
        records = []
        for i, (label, data) in enumerate(zip(labels, geom), 1):
            store = RegionStore(self.month, i, label, data)
            store.add(DATE, self.plane, evaluation=True)
            records.append({"index": i, "label": label, "fragments": 2})
        self.model = {
            "regions": records,
            "model_month": 12,
            "target_year": 2025,
            "evaluation": [DATE],
            "map_sha256": "current",
        }
        self.doc = {
            "models": [self.model],
            "mode": "evaluate",
            "status": "COMPLETE",
            "year": 2025,
        }
        self.write_manifest()
        self.first = self.month / "R01"
        self.evaluation = self.first / "EVALUATION_ONLY_TARGETS" / str(DATE)

        # The raw path also tests the Step 4 reader's axis reversal.
        raw = self.base / "01_target" / "MODIS_VNP64A1_BA_005_Aus.nc"
        raw.parent.mkdir()
        with netCDF4.Dataset(raw, "w") as ds:
            ds.createDimension("band", 1)
            band = ds.createVariable("band", "i4", ("band",))
            band.units = "days since 2025-12-01"
            band[:] = [0]
            for key, axis in [("lat", lat), ("lon", lon)]:
                ds.createDimension(key, len(axis))
                ds.createVariable(key, "f8", (key,))[:] = axis[::-1]
            var = ds.createVariable(
                "burned_area", "i1", ("band", "lat", "lon"), fill_value=-128
            )
            var[0] = self.plane[::-1, ::-1]

    def write_manifest(self):
        (self.run / "manifest.json").write_text(json.dumps(self.doc), encoding="utf-8")

    def test_two_sources_agree_on_observation_counts_and_ids(self):
        for raw, targets in ((self.base, None), (None, self.run)):
            with obs.open_observations(raw, targets, [DATE]) as read:
                ids, known = read(DATE, self.land)
                np.testing.assert_array_equal(ids, [0, 2, 31])
                self.assertEqual(ids.dtype, np.int64)
                self.assertEqual(known, 5)
                ids, known = read(DATE, self.plane == 0)
                self.assertEqual((ids.size, known), (0, 3))
                with self.assertRaisesRegex(ValueError, "No observed"):
                    read(DATE, self.plane < 0)
                with self.assertRaises(ValueError):
                    read(202412, self.land)

    def test_held_out_store_only(self):
        self.doc["mode"] = "both"
        self.write_manifest()
        with obs.open_observations(None, self.run, [DATE]) as read:
            self.assertEqual(read(DATE, self.land)[1], 5)
        for key, val in (("status", "INCOMPLETE"), ("mode", "train"), ("year", 2024)):
            with patch.dict(self.doc, {key: val}), self.assertRaises(ValueError):
                self.write_manifest()
                with obs.open_observations(None, self.run, [DATE]) as read:
                    read(DATE, self.land)
        for key, val in (
            ("evaluation", [202412]),
            ("regions", self.model["regions"][:1]),
            ("map_sha256", "other"),
        ):
            with patch.dict(self.model, {key: val}), self.assertRaises(ValueError):
                self.write_manifest()
                with obs.open_observations(None, self.run, [DATE]) as read:
                    read(DATE, self.land)

    def test_reject_overlapping_slots(self):
        path = self.first / "membership.npz"
        with np.load(path, allow_pickle=False) as z:
            arrays = dict(z)
        arrays["member_mask"][:, [0, 2]] = arrays["member_mask"][:, [2, 0]]
        np.savez(path, **arrays)
        with (
            obs.open_observations(None, self.run, [DATE]) as read,
            self.assertRaises(ValueError),
        ):
            read(DATE, self.land)

    def test_reject_impossible_masks_and_summary(self):
        path = self.evaluation / f"{DATE}.npz"
        with np.load(path, allow_pickle=False) as z:
            original = dict(z)
        with obs.open_observations(None, self.run, [DATE]) as read:
            for key, value in (
                ("observed_mask", 0),
                ("burned_mask", 4),
                ("strict_label", -1),
            ):
                arrays = {k: v.copy() for k, v in original.items()}
                arrays[key][0] = value
                np.savez(path, **arrays)
                with self.subTest(key=key), self.assertRaises(ValueError):
                    read(DATE, self.land)
            np.savez(path, **original)
            (self.evaluation / "summary.csv").write_text(
                "month\n202412\n", encoding="utf8"
            )
            with self.assertRaisesRegex(ValueError, "summary"):
                read(DATE, self.land)
