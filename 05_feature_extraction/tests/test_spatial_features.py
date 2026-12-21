"""Synthetic Step 5 reader checks, independent of the production writer."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import netCDF4
import numpy as np

STEP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STEP))
from spatial_features import SpatialFeatures, _spans
from definitions import DEFINITIONS
from temporal_windows import windows


def january(year):
    return [100 * (year - 3) + 11, 100 * (year - 3) + 12,
            *[100 * (year - 2) + i for i in range(1, 13)],
            *[100 * (year - 1) + i for i in range(1, 11)]]


class SpatialFeatureTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.layout = self.root / "layout" / "01_january" / "R02.npz"
        self.layout.parent.mkdir(parents=True)
        self.features = self.root / "features"
        self.features.mkdir()
        self.write_layout()
        with (STEP.parent / "input_data" / "variables.csv").open(encoding="utf-8-sig") as stream:
            self.fields = [dict(name=r["name"], role=r["role"]) for r in csv.DictReader(stream)
                           if r["role"] != "target"]
        self.model = dict(month=1, windows={"200401": january(2004), "202701": january(2027)},
                          regions=[dict(index=2, label="5.1", fragments=3,
                                        layout_sha256=sha256(self.layout.read_bytes()).hexdigest())])
        dates = [*january(2004), 202410, *january(2027), 202611]
        self.manifest = dict(status="COMPLETE", dates=dates, models=[self.model], fields=self.fields)
        self.write_manifest()

    def write_manifest(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def write_layout(self, positions=(0, 2, 4), bits=(0x8001, 7, 0xFFFF)):
        np.savez(self.layout, positions=np.array(positions, np.int32),
                 global_block_id=np.array([10, 12, 14], np.int64), member_bits=np.array(bits, np.uint16))

    def write_fields(self):
        for column, field in enumerate(self.fields):
            name, role = field["name"], field["role"]
            dates = self.manifest["dates"] if role == "monthly" else [0]
            kind = {"monthly": "f4", "numeric_static": "f8", "categorical_static": "i8"}[role]
            if name == "ignitions":
                kind = "i4"
            with netCDF4.Dataset(str(self.features / f"{name}.nc"), "w") as ds:
                ds.field = name
                ds.createDimension("time", len(dates))
                ds.createDimension("block", 5)
                ds.createDimension("slot", 16)
                ds.createVariable("date", "i4", ("time",))[:] = dates
                ds.createVariable("global_block_id", "i8", ("block",))[:] = np.arange(10, 15)
                # All slots except 1 are observed. Stored values include cells of other regions.
                ds.createVariable("valid_bits", "u2", ("time", "block"))[:] = 0xFFFD
                arr = ds.createVariable("values", kind, ("time", "block", "slot"))
                arr[:] = (10000 * column + 100 * np.arange(len(dates))[:, None, None]
                          + np.arange(80).reshape(1, 5, 16))

    def test_exact_output_alignment_and_padding(self):
        self.write_fields()
        with SpatialFeatures(self.root, 1, "5.1", 2027) as source:
            self.assertEqual(source.block_count, 3)
            result = source.batch(0, 3)
            self.assertEqual(set(result), {"months", "global_block_id", "member_mask", "monthly",
                                           "monthly_valid", "numeric_static", "numeric_valid",
                                           "categorical_static", "categorical_valid"})
            np.testing.assert_array_equal(result["months"], january(2027))
            np.testing.assert_array_equal(result["global_block_id"], [10, 12, 14])
            expected = np.zeros((3, 16), dtype=bool)
            expected[0, [0, 15]] = True
            expected[1, :3] = True
            expected[2, :] = True
            np.testing.assert_array_equal(result["member_mask"], expected)
            expected[:, 1] = False
            for key, valid_key, dtype, shape in (
                ("monthly", "monthly_valid", np.float32, (3, 24, 16, 22)),
                ("numeric_static", "numeric_valid", np.float64, (3, 16, 9)),
                ("categorical_static", "categorical_valid", np.int64, (3, 16, 3)),
            ):
                data, valid = result[key], result[valid_key]
                self.assertEqual(data.shape, shape)
                self.assertEqual(data.dtype, dtype)
                self.assertEqual(valid.dtype, np.bool_)
                want = expected[:, None, :, None] if key == "monthly" else expected[:, :, None]
                np.testing.assert_array_equal(valid, np.broadcast_to(want, shape))
                if dtype == np.int64:
                    self.assertTrue((data[~valid] == np.iinfo(np.int64).min).all())
                else:
                    self.assertTrue(np.isnan(data[~valid]).all())
            # The middle region row maps to physical block 2, not block 1.
            np.testing.assert_array_equal(result["monthly"][1, :, 2, :],
                                          np.arange(25, 49)[:, None]*100 + 34 + np.arange(22)*10000)
            np.testing.assert_array_equal(result["numeric_static"][1, 2], np.arange(22, 31)*10000 + 34)
            np.testing.assert_array_equal(result["categorical_static"][1, 2], np.arange(31, 34)*10000 + 34)
            partial = source.batch(1, 2)
            for key in result.keys() - {"months"}:
                np.testing.assert_array_equal(partial[key], result[key][1:2])
        with self.assertRaises(ValueError):
            source.batch(0, 1)

    def test_december_split_shares_block_storage_but_separates_cells(self):
        dates = windows(12, 2027, "forecast")[202712]
        self.manifest["dates"] = dates
        with np.load(DEFINITIONS / "12_december.npz", allow_pickle=False) as archive:
            current_map = str(archive["map_sha256"])
        self.model.update(month=12, windows={"202712": dates}, map_sha256=current_map, regions=[])
        folder = self.root / "layout" / "12_december"
        folder.mkdir(parents=True)
        for index, label, mask in [(10, "10.0", 1), (40, "10.1", 4)]:
            self.layout = folder / f"R{index:02d}.npz"
            self.write_layout(bits=(mask,) * 3)
            self.model["regions"].append(dict(index=index, label=label, fragments=3,
                                              layout_sha256=sha256(self.layout.read_bytes()).hexdigest()))
        self.write_manifest()
        self.write_fields()
        with SpatialFeatures(self.root, 12, "10.0", 2027) as outer:
            a = outer.batch(0, 3)
        with SpatialFeatures(self.root, 12, "10.1", 2027) as middle:
            b = middle.batch(0, 3)
        np.testing.assert_array_equal(a["global_block_id"], b["global_block_id"])
        self.assertFalse(np.any(a["member_mask"] & b["member_mask"]))
        self.assertEqual(a["monthly"][0, 0, 0, 0], 0)
        self.assertEqual(b["monthly"][0, 0, 2, 0], 2)
        self.assertFalse(a["monthly_valid"][:, :, 2].any())
        self.assertFalse(b["monthly_valid"][:, :, 0].any())
        with self.assertRaises(ValueError):
            SpatialFeatures(self.root, 12, "10", 2027)
        # A stale map, a combined label or swapped labels must fail even with valid layout hashes.
        for sha, labels in [("0" * 64, ("10.0", "10.1")), (current_map, ("10", "10.1")),
                            (current_map, ("10.1", "10.0"))]:
            self.model["map_sha256"] = sha
            for row, label in zip(self.model["regions"], labels):
                row["label"] = label
            self.write_manifest()
            with self.subTest(labels=labels, sha=sha), self.assertRaises(ValueError):
                SpatialFeatures(self.root, 12, labels[0], 2027)

    def test_first_training_window_ignores_unrelated_dates(self):
        self.write_fields()
        with netCDF4.Dataset(str(self.features / "awra_dd.nc"), "r+") as ds:
            ds["values"][24:, :, :] = np.nan
        with SpatialFeatures(self.root, 1, "5.1", 2004) as source:
            batch = source.batch(0, 1)
            np.testing.assert_array_equal(batch["months"], january(2004))
            np.testing.assert_array_equal(batch["monthly"][0, :, 0, 0], np.arange(24)*100)

    def test_wrong_month_region_year_and_bounds(self):
        for month, label, year in [(2, "5.1", 2027), (1, "2", 2027), (1, "5.1", 2026),
                                   (1, "5.1", 2003)]:
            with self.subTest(month=month, label=label, year=year), self.assertRaises(ValueError):
                SpatialFeatures(self.root, month, label, year)
        with SpatialFeatures(self.root, 1, "5.1", 2027) as source:
            for start, stop in [(-1, 1), (2, 2), (0, 4), (0.5, 2)]:
                with self.assertRaises(ValueError):
                    source.batch(start, stop)

    def test_fail_closed_on_manifest_changes(self):
        for key, value in [("status", "PARTIAL"), ("fields", self.fields[::-1]),
                           ("dates", self.manifest["dates"][:-2])]:
            with self.subTest(key=key):
                original = self.manifest[key]
                self.manifest[key] = value
                self.write_manifest()
                with self.assertRaises(ValueError):
                    SpatialFeatures(self.root, 1, "5.1", 2027)
                self.manifest[key] = original
        self.model["windows"]["202701"][-1] = 202611
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "window"):
            SpatialFeatures(self.root, 1, "5.1", 2027)

    def test_reject_modified_region_membership(self):
        self.write_layout(bits=(1, 7, 0xFFFF))
        with self.assertRaisesRegex(ValueError, "differs"):
            SpatialFeatures(self.root, 1, "5.1", 2027)

    def test_reject_invalid_layout_order_and_empty_membership(self):
        self.write_layout(positions=(0, 2, 2))
        self.model["regions"][0]["layout_sha256"] = sha256(self.layout.read_bytes()).hexdigest()
        self.write_manifest()
        with self.assertRaises(ValueError):
            SpatialFeatures(self.root, 1, "5.1", 2027)
        self.write_layout(bits=(1, 0, 1))
        self.model["regions"][0]["layout_sha256"] = sha256(self.layout.read_bytes()).hexdigest()
        self.write_manifest()
        with self.assertRaises(ValueError):
            SpatialFeatures(self.root, 1, "5.1", 2027)

    def test_reject_misaligned_block_id_and_dates(self):
        self.write_fields()
        path = str(self.features / "awra_dd.nc")
        with netCDF4.Dataset(path, "r+") as ds:
            ds["global_block_id"][2] = 99
        with SpatialFeatures(self.root, 1, "5.1", 2027) as source:
            with self.assertRaisesRegex(ValueError, "block ID"):
                source.batch(1, 2)
        with netCDF4.Dataset(path, "r+") as ds:
            ds["global_block_id"][2] = 12
            ds["date"][25] = 202611
        with SpatialFeatures(self.root, 1, "5.1", 2027) as source:
            with self.assertRaisesRegex(ValueError, "dates"):
                source.batch(1, 2)

    def test_sparse_selection_has_bounded_read_spans(self):
        positions = np.array([0, 5, 2047, 2048, 900001, 3800000], np.int32)
        reads = list(_spans(positions))
        self.assertEqual(len(reads), 4)
        for batch, physical, offsets in reads:
            self.assertLessEqual(physical.stop - physical.start, 2048)
            np.testing.assert_array_equal(positions[batch], physical.start + offsets)


if __name__ == "__main__":
    unittest.main()
