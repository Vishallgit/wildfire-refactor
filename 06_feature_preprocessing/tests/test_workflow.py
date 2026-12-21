"""Exercise Steps 4–6 with actual NetCDF files and the shared Step 5 fixture."""

from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import netCDF4
import numpy as np

STEP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STEP))
sys.path.insert(0, str(STEP.parent / "05_feature_extraction" / "tests"))
import preprocess_features as app
from preprocessing_inputs import FeatureRun, read_json
from preprocess_features import FrozenFit
import test_extraction as fixture


class Preparation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = fixture.Workflow()
        cls.addClassCleanup(case.doCleanups)
        case.setUp()
        cls.root = case.root
        fixture.write_field(case.data, fixture.fields()[-1])
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            targets = fixture.prepare_targets.prepare(case.data, case.root / "support", [1],
                                                     2021, "train", "1")
            cls.source = case.run_job(mode="both", targets=targets, region="1")
            cls.forecast = case.run_job(mode="forecast", targets=targets, region="1")
            cls.fitted = app.fit(cls.source, case.root / "fits", [1], batch_size=1)
        cls.part = Path("01_january/R01")

    def test_checksums_cover_all_files_and_prevent_fit_after_edits(self):
        manifest = read_json(self.source / "manifest.json")
        files = [f"features/{row['name']}.nc" for row in manifest["fields"]]
        files += ["activity/numeric.csv.gz", "activity/categories.jsonl"]
        self.assertEqual(len(files), 36)
        expected = {name: app.digest(self.source / name) for name in files}
        self.assertEqual(manifest["feature_sha256"], expected)
        self.assertEqual(read_json(self.fitted / "manifest.json")["feature_sha256"], expected)
        path = self.source / "activity/categories.jsonl"
        self.addCleanup(path.write_bytes, path.read_bytes())
        with path.open("ab") as stream:
            stream.write(b" ")
        out = self.root / "changed"
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "Step 5.*categories.jsonl"):
            app.fit(self.source, out, [1], workflow="activity")
        self.assertFalse(out.exists())

    def test_fit_uses_distinct_training_dates_only(self):
        path = self.fitted / self.part
        record = read_json(path / "FIT_RECEIPT.json")
        dates = [d for d in fixture.DATES if 200111 <= d <= 201910]
        self.assertEqual(record["source_months"], dates)
        index = np.array([fixture.DATES.index(d) for d in dates], dtype=float)
        rain = index[:, None] + np.array([0, 4, 5])
        self.assertEqual(np.load(path / "absolute_mean.npy")[12], rain.mean())
        self.assertAlmostEqual(float(np.load(path / "absolute_scale.npy")[12]), rain.std(), places=5)
        with netCDF4.Dataset(path / "seasonal.nc") as ds:
            self.assertEqual(ds["support_years"][0, 10, 0, 12], 18)
            self.assertEqual(ds["support_years"][0, 10, 1, 12], 0)
            self.assertEqual(int(ds["fallback_flags"][0, 10, 1, 12]) & 3, 3)
            self.assertAlmostEqual(float(ds["seasonal_mean"][0, 10, 0, 12]), index[::12].mean())
        receipt = read_json(path / "PREPROCESSING_RECEIPT.json")
        col = receipt["feature_names"].index("S_initial:precipitation:mean")
        with np.load(path / "preprocessing.npz") as frozen:
            self.assertAlmostEqual(frozen["absolute_mean"][col], index.mean())

    def test_forecast_only_uses_frozen_fit_and_preserves_masks(self):
        with app.prepared_region(self.forecast, self.fitted, 1, "1") as data:
            self.assertEqual((data.months[0], data.months[-1]), (201811, 202010))
            self.assertEqual(data.activity["activity"].shape, (24, 396))
            b = data.spatial.batch(0, 2)
        self.assertEqual(b["absolute"].shape, (2, 24, 16, 22))
        self.assertEqual(b["numeric"].shape, (2, 16, 10))
        self.assertEqual(b["categories"].shape, (2, 16, 3))
        self.assertEqual(b["calendar"][:3].tolist(), [10, 11, 0])
        self.assertEqual(b["target"], 0)
        self.assertTrue(np.all(b["anomaly"][~b["valid"]] == 0))
        self.assertTrue(np.all(b["absolute"][~b["valid"]] == 0))
        self.assertFalse(b["valid"][0, 0, 1, 12])
        self.assertFalse(b["member"][0, 2])
        x = np.array([fixture.DATES.index(y * 100 + 10) for y in range(2002, 2020)])
        expected = (fixture.DATES.index(202010) - x.mean()) / x.std(ddof=1)
        self.assertAlmostEqual(float(b["anomaly"][0, -1, 0, 12]), expected, places=5)
        self.assertGreater(b["absolute"][0, -1, 0, 12], 0)
        with self.assertRaises(ValueError):
            app.fit(self.forecast, self.root / "invalid", [1])
        with self.assertRaises(ValueError):
            with app.prepared_region(self.forecast, self.fitted, 1, "1", 2020):
                pass

    def test_training_year_and_opt_in_spatial_export(self):
        with redirect_stdout(io.StringIO()):
            out = app.transform(self.source, self.fitted, self.root / "transforms", [1],
                                target_year=2004, export_batches=True, batch_size=1)
        region = out / self.part
        self.assertEqual(len(list(region.glob("spatial_*.npz"))), 2)
        with np.load(region / "activity.npz") as data:
            self.assertEqual(data["months"][[0, -1]].tolist(), [200111, 200310])
            self.assertEqual(data["target"], 200401)
        with np.load(region / "spatial_00000001.npz") as data:
            self.assertEqual(data["global_block_id"].tolist(), [4])
        self.assertEqual(read_json(out / "manifest.json")["status"], "COMPLETE")

    def test_plan_and_default_transform_avoid_spatial_exports(self):
        path = self.root / "plan"
        with redirect_stdout(io.StringIO()):
            status = app.main(["fit", "--month", "Jan", "--region", "1", "--plan-only",
                               "--features-dir", str(self.source), "--output-dir", str(path)])
            self.assertEqual(status, 0)
            self.assertFalse(path.exists())
            out = app.transform(self.forecast, self.fitted, self.root / "check", [1])
        self.assertFalse(list(out.rglob("spatial_*.npz")))
        result = read_json(out / "manifest.json")["regions"][self.part.as_posix()]
        self.assertEqual(result["member_cells"], 4)
        self.assertEqual(result["valid_monthly_values"], 24 * (4 * 22 - 1))

    def test_reject_changed_region_identity_and_fit_payload(self):
        source = FeatureRun(self.source)
        region, = source.select([1], "1", "both")
        frozen = FrozenFit(self.fitted, source)
        region.identity["initial_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            frozen.verify(region)
        region, = source.select([1], "1", "both")
        original = app.digest
        with patch.object(app, "digest", side_effect=lambda p: (
                "changed" if p.name == "seasonal.nc" else original(p))):
            with self.assertRaisesRegex(ValueError, "Changed fitted file"):
                frozen.verify(region)

    def test_reject_missing_training_window_and_wrong_year(self):
        manifest = read_json(self.source / "manifest.json")
        manifest["models"][0]["windows"].pop("201501")
        with patch("preprocessing_inputs.read_json", return_value=manifest):
            with self.assertRaisesRegex(ValueError, "Unexpected predictor windows"):
                FeatureRun(self.source)
        run = FeatureRun(self.source)
        run.year += 1
        with self.assertRaisesRegex(ValueError, "Fit year"):
            FrozenFit(self.fitted, run)

    def test_coverage_is_required_only_for_activity(self):
        run = FeatureRun(self.source)
        run.manifest["initial_support"] = False
        with self.assertRaisesRegex(ValueError, "Activity requires"):
            run.select([1], "1", "both")
        r, = run.select([1], "1", "spatial")
        self.assertNotIn("initial_sha256", r.identity)

    def test_old_december_layout_rejected_even_for_activity_only(self):
        run = FeatureRun(self.source)
        run.manifest["models"].append(dict(month=12, map_sha256="0" * 64,
                                           regions=[dict(index=10, label="10", fragments=42460)]))
        january, = run.select([1], "1", "activity")
        self.assertEqual(january.month, 1)
        for workflow in ("activity", "spatial", "both"):
            with self.subTest(workflow=workflow), self.assertRaises(ValueError):
                run.select([12], None, workflow)

    def test_activity_fit_can_run_without_spatial_arrays(self):
        with redirect_stdout(io.StringIO()):
            result = app.fit(self.source, self.root / "fits", [1], workflow="activity")
        self.assertFalse(list(result.rglob("*.nc")))
        with app.prepared_region(self.forecast, result, 1, "1") as data:
            self.assertIsNone(data.spatial)
            self.assertEqual(data.activity["activity"].shape, (24, 396))


if __name__ == "__main__":
    unittest.main()
