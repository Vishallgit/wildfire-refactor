"""Build a real offline atlas from Step 10 exports and optional Step 11 scores."""

import csv
import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import generate_atlas
import verify_atlas


def forecast_fixture():
    """Borrow just the synthetic 4-row grid and paired Step 10 runs."""
    path = ROOT.parent / "11_performance_evaluation" / "tests" / "test_evaluate.py"
    spec = importlib.util.spec_from_file_location("step11_fixture", path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    return fixture.EvaluationCliTests()


def js_object(path, name):
    """Read the exported assignment as data, without executing JavaScript."""
    text = path.read_text(encoding="utf-8")
    value = text.split(name, 1)[1].split("=", 1)[1].lstrip()
    return json.JSONDecoder().raw_decode(value)[0]


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class AtlasPipelineTests(unittest.TestCase):
    def setUp(self):
        self.forecast = forecast_fixture()
        self.addCleanup(self.forecast.doCleanups)
        self.forecast.setUp()
        self.output = self.forecast.data.parent / "atlases"

    def test_rejects_unlisted_files_in_copied_atlas(self):
        run, _, _ = self.atlas()
        verify_atlas.verify(run)
        for name in ("exports/202511/cells.csv", "old-results.csv"):
            with self.subTest(name=name):
                extra = run / name
                extra.parent.mkdir(parents=True, exist_ok=True)
                extra.write_bytes((run / "exports/202512/cells.csv").read_bytes())
                with self.assertRaisesRegex(ValueError, f"Unexpected atlas file {name}"):
                    verify_atlas.verify(run)
                extra.unlink()

    def evaluate(self):
        self.forecast.cli(*self.forecast.pair_args())
        (folder,) = self.forecast.out.glob("evaluation_*")
        return folder

    def atlas(self, *options, expected=0):
        args = [*self.forecast.pair_args(), "--output-dir", str(self.output), *options]
        errors = io.StringIO()
        with redirect_stderr(errors), redirect_stdout(io.StringIO()):
            status = generate_atlas.main(args)
        self.assertEqual(status, expected, errors.getvalue())
        if expected:
            self.assertFalse(list(self.output.glob("*/manifest.json")))
            return errors.getvalue()

        (run,) = self.output.glob("atlas_*")
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "COMPLETE")
        page = (run / "index.html").read_text(encoding="utf-8")
        self.assertIn("catalog.js", page)
        self.assertIn("same calendar month in the preceding five years", page)
        self.assertIn("fires observed in each forecast month", page)
        self.assertIn("V6 national adjustments", page)
        catalog = js_object(run / "catalog.js", "window.CATALOG")
        self.assertEqual(catalog["radii"], [0, 5, 8, 10, 12, 15])
        (issue,) = catalog["issues"]
        self.assertEqual((issue["date"], issue["regions"]), (202512, 40))
        data = js_object(run / "data/202512.js", "ATLAS_DATA[202512]")
        self.assertEqual(data["blocks"]["predicted_bits"], [65535])
        history = js_object(run / "history/12.js", "ATLAS_HISTORY[12]")
        national = history["geographies"]["australia"][0]
        self.assertEqual(national["releasedForecast"]["2025"], 1)
        # The synthetic block at the grid corner is outside the historical footprint.
        self.assertEqual(national["forecast"]["2025"], 0)
        exports = run / "exports/202512"
        for scale, ids in (("blocks", [0]), ("cells", [0, 4])):
            self.assertEqual(data[scale]["predicted"], ids)
            self.assertEqual(issue[scale]["predicted"], len(ids))
            table = rows(exports / f"{scale}.csv")
            field = "native_id" if scale == "cells" else "global_block_id"
            self.assertEqual([int(r[field]) for r in table], ids)
            if scale == "blocks":
                self.assertEqual(int(table[0]["modeled_land_slot_bits"]), 65535)
                self.assertEqual(float(table[0]["latitude"]), -43.9925)
            else:
                self.assertEqual([int(r["gap_helper"]) for r in table], [0, 1])
                self.assertEqual([float(r["longitude"]) for r in table], [110, 110.02])
            self.assertTrue(all(int(r["fire"]) == 1 for r in table))
            with Image.open(exports / f"{scale}.png") as image:
                self.assertEqual(image.info["Scale"], scale)
                self.assertEqual(image.info["ForecastDate"], "202512")
                self.assertEqual(int(image.info["AlertCount"]), len(ids))
                image.verify()
        return run, issue, data

    def test_evaluated(self):
        evaluation = self.evaluate()
        run, issue, data = self.atlas("--evaluation-dir", str(evaluation))
        self.assertEqual(data["blocks"]["observed_bits"], [65535] * 4)
        for scale, observed, hits in (
            ("blocks", [0, 1, 6, 25], [1, 2, 2, 3, 3, 3]),
            ("cells", [0, 1, 4, 24, 100], [2, 3, 3, 4, 4, 4]),
        ):
            self.assertEqual(data[scale]["observed"], observed)
            self.assertEqual(issue[scale]["observed"], len(observed))
            self.assertEqual(issue[scale]["hits"], hits)
        scores = rows(run / "results.csv")
        self.assertEqual(len(scores), 12)
        for row in scores:
            self.assertEqual(row.pop("status"), "evaluated")
        self.assertCountEqual(scores, rows(evaluation / "results.csv"))

    def test_forecast_only(self):
        run, issue, data = self.atlas()
        for scale in ("blocks", "cells"):
            self.assertIsNone(data[scale]["observed"])
            self.assertIsNone(issue[scale]["observed"])
            self.assertIsNone(issue[scale]["hits"])
        scores = rows(run / "results.csv")
        self.assertEqual(len(scores), 12)
        for row in scores:
            self.assertEqual(row["status"], "forecast")
            for field in ("observed", "matched", "missed", "recall_pct"):
                self.assertEqual(row[field], "")

    def test_reject_tampering(self):
        evaluation = self.evaluate()
        (evaluation / "202512/cells_matches.npz").write_bytes(b"altered")
        error = self.atlas("--evaluation-dir", str(evaluation), expected=1)
        self.assertIn("cells_matches.npz", error)
        (self.forecast.cells / "12_december/selected_cells.npz").write_bytes(b"altered")
        self.assertIn("selected_cells.npz", self.atlas(expected=1))

    def test_reject_evaluation_from_different_run(self):
        evaluation = self.evaluate()
        # A valid but different Step 10D manifest cannot be paired with these scores.
        with (self.forecast.cells / "manifest.json").open("a", encoding="utf-8") as f:
            f.write(" ")
        error = self.atlas("--evaluation-dir", str(evaluation), expected=1)
        self.assertIn("Step 11", error)
