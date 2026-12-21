"""Exercise the public file register, Step 4 coverage and shared Step 5 read path."""

from contextlib import redirect_stdout
import csv
import gzip
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import netCDF4
import numpy as np

STEP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STEP))
import extract_features as app
import prepare_targets
import regional_extraction
from definitions import array_hash
from file_checks import fields
from geometry import coordinates, regions
from spatial_features import SpatialFeatures
from target_source import TargetSource


SHAPE = (8, 12)
DATES = [year * 100 + month for year in range(2001, 2022) for month in range(1, 13)]


def tiny_map(month):
    owner = np.zeros(SHAPE, "u1")
    owner[0, :4] = [1, 1, 2, 2]
    owner[4, 4:6] = 1
    if month > 1:
        owner[0, 0] = 2
        owner[5, 8] = 2
    prefix = f"tiny{month}"
    arrays = [a for _, a in regions(owner, coordinates(SHAPE)[0], prefix)]
    info = dict(labels=["1", "5.1"], map_sha256=hashlib.sha256(owner).hexdigest(), prefix=prefix,
                fragments=[len(a["member_count"]) for a in arrays],
                cells=[a["member_count"].sum() for a in arrays],
                area_km2=[a["effective_area_km2"].sum() for a in arrays],
                slots_sha256=[array_hash(a["native_cell_ids"]) for a in arrays],
                mask_sha256=[array_hash(a["member_mask"]) for a in arrays])
    return owner, info


def write_field(root, field):
    path = root / field.path
    path.parent.mkdir(exist_ok=True, parents=True)
    reverse = field.name in {"tmax", "vegetation", "precipitation"}
    step = -1 if reverse else 1
    with netCDF4.Dataset(path, "w") as ds:
        if len(field.dims) == 3:
            name = field.dims[0]
            ds.createDimension(name, len(DATES))
            band = ds.createVariable(name, str, (name,))
            band[:] = np.array([f"{d//100:04d}-{d%100:02d}" for d in DATES[::step]], object)
        for key, axis in zip(("lat", "lon"), coordinates(SHAPE)):
            ds.createDimension(key, len(axis))
            ds.createVariable(key, "f8", (key,))[:] = axis[::step]
        v = ds.createVariable(field.key, field.dtype, field.dims, fill_value=-99)
        codes = np.indices(SHAPE)[1]
        a = np.broadcast_to(codes, v.shape).copy().astype(field.dtype)
        if field.name == "burned_area":
            a.fill(0)
            a[DATES.index(200901), 4, 4] = -99
        elif field.name == "precipitation":
            a += np.arange(len(DATES))[:, None, None]
            a[:, 0, 1] = -99
        elif field.name in ("tmax", "tmean", "tmin"):
            a += {"tmax": 10, "tmean": 5, "tmin": -1}[field.name]
        elif field.name in {"aspect_cos", "aspect_sin", "kndvi"}:
            a /= 12
        elif field.name == "elevation":
            a += 2**-31
        v[:] = a[(slice(None, None, step),) * a.ndim]
    return path


class Workflow(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.output = self.root / "features"
        self.paths = {f.name: write_field(self.data, f) for f in fields() if f.role != "target"}
        for mock in (patch.object(app, "GRID", SHAPE),
                     patch.object(regional_extraction, "load_map", side_effect=tiny_map),
                     patch.object(prepare_targets, "load_map", side_effect=tiny_map),
                     patch.object(prepare_targets, "coordinates", return_value=coordinates(SHAPE)),
                     patch.object(prepare_targets, "TargetSource",
                                  side_effect=lambda p, d: TargetSource(p, d, shape=SHAPE))):
            mock.start()
            self.addCleanup(mock.stop)

    def run_job(self, months=(1,), mode="forecast", targets=None, region=None):
        with redirect_stdout(StringIO()):
            return app.extract(self.data, self.output, months, 2021, mode,
                               full_region_only=targets is None, targets_dir=targets, region=region)

    def test_all_twelve_share_values_and_keep_separate_masks_without_a_target(self):
        run = self.run_job(range(1, 13))
        info = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(info["fields"]), 34)
        self.assertEqual(len(info["models"]), 12)
        self.assertEqual(len(info["dates"]), 35)
        self.assertEqual(len(list((run / "features").iterdir())), 34)
        self.assertFalse((self.data / "01_target").exists())
        with netCDF4.Dataset(run / "features" / "precipitation.nc") as ds:
            self.assertEqual(ds["values"].shape, (35, 3, 16))
            # The third physical block is only in the February–December maps.
            self.assertEqual(int(ds["valid_bits"][0, 2]), 0)
            self.assertNotEqual(int(ds["valid_bits"][1, 2]), 0)
        with netCDF4.Dataset(run / "features" / "elevation.nc") as ds:
            self.assertEqual(ds["values"].shape, (1, 3, 16))
        with SpatialFeatures(run, 1, "1", 2021) as subset:
            a = subset.batch(0, subset.block_count)
        with SpatialFeatures(run, 1, "5.1", 2021) as subset:
            b = subset.batch(0, 1)
        self.assertEqual(a["monthly"].shape, (2, 24, 16, 22))
        self.assertEqual(a["numeric_static"].shape, (2, 16, 9))
        self.assertEqual(b["categorical_static"].shape, (1, 16, 3))
        self.assertEqual(a["global_block_id"].tolist(), [0, 4])
        self.assertEqual(b["global_block_id"].tolist(), [0])
        self.assertFalse(np.any(a["member_mask"][0] & b["member_mask"][0]))
        self.assertEqual(a["months"][[0, -1]].tolist(), [201811, 202010])
        self.assertEqual(a["monthly"][0, 0, 0, 12], DATES.index(201811))
        self.assertEqual(b["monthly"][0, -1, 2, 12], DATES.index(202010) + 2)
        self.assertTrue(np.isnan(a["monthly"][0, 0, 1, 12]))
        self.assertFalse(a["monthly_valid"][0, 0, 1, 12])
        self.assertFalse(a["monthly_valid"][0, 0, 2, 12])
        self.assertEqual(a["numeric_static"][0, 0, 0], 2**-31)
        self.assertEqual(a["categorical_static"][0, 0, 0], 0)
        self.assertEqual(b["categorical_static"][0, 3, 0], 3)
        self.assertFalse(b["categorical_valid"][0, 0, 0])
        self.assertEqual(a["monthly"][0, 0, 0, 8], 0)
        self.assertTrue(a["monthly_valid"][0, 0, 0, 8])
        self.assertEqual(info["activity_rows"]["numeric"], 24 * (22 * 24 + 9))
        self.assertEqual(info["activity_rows"]["categorical"], 24 * 3)

    def test_step_four_to_step_five_without_target_leakage(self):
        write_field(self.data, fields()[-1])
        with redirect_stdout(StringIO()):
            targets = prepare_targets.prepare(self.data, self.root / "support", [1], 2021, "train", "1")
        run = self.run_job(mode="both", targets=targets, region="1")
        with SpatialFeatures(run, 1, "1", 2004) as reader:
            batch = reader.batch(0, 1)
        self.assertEqual(batch["months"][[0, -1]].tolist(), [200111, 200310])
        with SpatialFeatures(run, 1, "1", 2021) as reader:
            self.assertEqual(reader.batch(0, 1)["months"][-1], 202010)
        with self.assertRaises(ValueError):
            SpatialFeatures(run, 1, "1", 2022)
        with gzip.open(run / "activity" / "numeric.csv.gz", "rt", encoding="utf-8") as f:
            rows = [row for row in csv.DictReader(f) if row["field"] == "precipitation"
                    and row["month"] == "202010"]
        self.assertEqual([r["support"] for r in rows], ["full_region", "S_initial"])
        self.assertEqual([int(r["eligible_native_count"]) for r in rows], [4, 2])
        self.assertEqual([int(r["valid_native_count"]) for r in rows], [3, 1])
        self.assertEqual(float(rows[1]["mean"]), DATES.index(202010))
        with (run / "activity" / "categories.jsonl").open(encoding="utf-8") as f:
            categories = [json.loads(line) for line in f]
        self.assertEqual(categories[1]["codes"], [0, 1])
        self.assertEqual(categories[1]["counts"], [1, 1])
        self.assertFalse((run / "features" / "burned_area.nc").exists())

    def test_plan_only_produces_no_store(self):
        with redirect_stdout(StringIO()) as log:
            result = app.extract(self.data, self.output, [1], 2021, "forecast",
                                 full_region_only=True, plan_only=True)
        self.assertIsNone(result)
        self.assertFalse(self.output.exists())
        self.assertIn("24 unique source months", log.getvalue())

    def test_invalid_selected_value_leaves_no_complete_output(self):
        with netCDF4.Dataset(self.paths["ignitions"], "r+") as ds:
            ds["ignition"][DATES.index(202010), 0, 0] = -7
        with self.assertRaisesRegex(ValueError, "ignitions at 202010"):
            self.run_job()
        self.assertFalse(list(self.output.rglob("manifest.json")))

    def test_placeholder_preflight_fails_before_output_creation(self):
        with netCDF4.Dataset(self.paths["tmin"], "r+") as ds:
            ds.placeholder = "true"
        with self.assertRaisesRegex(ValueError, "Dummy file"):
            self.run_job()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
