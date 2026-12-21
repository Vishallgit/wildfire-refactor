"""Exercise the Step 10C and 10D handoff and complete Step 11 command."""

import csv
import io
import sys
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate
import observations
from geometry import coordinates
from merge import id_hash, merge
from policy_context import write
from predictions import cell_selection, land_water
from selection import read

# A single strip of the national grid keeps all cell and block strides intact.
GRID = (4, 9000)


class EvaluationCliTests(unittest.TestCase):
    def make_forecast(self, command, option, source, out):
        with redirect_stdout(io.StringIO()):
            args = [option, str(source), "--month", "12", "--output-dir", str(out)]
            self.assertEqual(command(args), 0)
        return next(out.iterdir())

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        base = Path(stack.enter_context(TemporaryDirectory()))
        self.data = base / "data"
        self.out = base / "scores"
        mask = np.ones(GRID, bool)
        mask[:, 8:12] = False
        owner = np.ones(GRID, np.uint8)
        owner[:, 12:16] = 0
        info = {"labels": range(40), "map_sha256": "fixture"}
        for module in (land_water, cell_selection, observations):
            stack.enter_context(patch.object(module, "GRID", GRID))
        for module in (land_water, cell_selection):
            stack.enter_context(
                patch.object(module, "load_map", return_value=(owner, info))
            )
        stack.enter_context(patch.object(land_water, "load_mask", return_value=mask))

        # Step 10C drops water block 2. Step 10D adds a helper in block 1.
        source = base / "national"
        source.mkdir()
        write(
            source / "manifest.json",
            {
                "format": "wildfire-national-v1",
                "stage": "10B",
                "status": "COMPLETE",
                "year": 2025,
                "land_mask_applied": False,
                "months": {"12_december": {"regions": 40, "summary_sha256": "fixture"}},
            },
        )
        alerts = merge({"1": ([0, 2], [])})
        table = source / "filtered.csv"
        alerts.csv(table, 12, 2025, alerts.ids)
        with patch.object(land_water, "inputs", return_value=(alerts.ids, table, None)):
            self.land = self.make_forecast(
                land_water.main, "--national-dir", source, base / "land"
            )
        ids = np.array([0, 4], np.int64)
        qa = {
            "month": 12,
            "year": 2025,
            "selected": 2,
            "selected_gap_helpers": 1,
            "missed_blocks": 0,
            "missed_native": 0,
            "exact_match": None,
            "selected_ids_sha256": id_hash(ids),
        }
        engine = SimpleNamespace(select_cells=Mock(return_value=(ids, qa)))
        with patch.dict(sys.modules, cell_engine=engine):
            self.cells = self.make_forecast(
                cell_selection.main, "--land-dir", self.land, base / "cells"
            )

        # Observations 8 and 12 fall outside eligible land. Cells 0 and 1
        # count separately at native scale and only once in their shared block.
        path = self.data / "01_target" / "MODIS_VNP64A1_BA_005_Aus.nc"
        path.parent.mkdir(parents=True)
        with netCDF4.Dataset(path, "w") as ds:
            ds.createDimension("band", 1)
            band = ds.createVariable("band", "i4", ("band",))
            band.units = "days since 2025-12-01"
            band[:] = [0]
            for key, axis in zip(("lat", "lon"), coordinates(GRID), strict=True):
                ds.createDimension(key, len(axis))
                ds.createVariable(key, "f8", (key,))[:] = axis
            plane = np.zeros(GRID, np.int8)
            plane.flat[[0, 1, 4, 8, 12, 24, 100]] = 1
            plane.flat[[5, 6]] = -1
            ds.createVariable("burned_area", "i1", ("band", "lat", "lon"))[0] = plane

    def cli(self, *args, expected=0):
        errors = io.StringIO()
        with redirect_stderr(errors), redirect_stdout(io.StringIO()):
            status = evaluate.main(
                ["--data-dir", str(self.data), "--output-dir", str(self.out), *args]
            )
        self.assertEqual(status, expected, errors.getvalue())
        if expected:
            self.assertFalse(list(self.out.glob("*/manifest.json")))
        return errors.getvalue()

    def pair_args(self):
        return [
            "--land-dir",
            str(self.land),
            "--cells-dir",
            str(self.cells),
            "--year",
            "2025",
            "--month",
            "12",
        ]

    def test_complete_month(self):
        self.cli(*self.pair_args())
        (run,) = self.out.glob("evaluation_*")
        doc = read(run / "manifest.json")
        self.assertEqual(doc["status"], "COMPLETE")
        self.assertEqual((doc["results"], doc["verified_results"]), (12, 0))
        summary = read(run / "202512" / "summary.json")
        self.assertEqual((summary["known_cells"], summary["unknown_cells"]), (35966, 2))
        self.assertTrue((run / "report.html").is_file())
        with (run / "results.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 12)
        with (run / "pooled.csv").open(newline="", encoding="utf-8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 36)
        for scale, predicted, observed, flags in (
            ("blocks", 1, [0, 1, 6, 25], [63, 62, 56, 0]),
            ("cells", 2, [0, 1, 4, 24, 100], [63, 62, 63, 56, 0]),
        ):
            with np.load(
                run / "202512" / f"{scale}_matches.npz", allow_pickle=False
            ) as z:
                np.testing.assert_array_equal(z["observed_ids"], observed)
                np.testing.assert_array_equal(z["matched_by_radius"], flags)
            scores = {int(r["distance_km"]): r for r in rows if r["scale"] == scale}
            self.assertEqual(set(scores), {0, 5, 8, 10, 12, 15})
            for bit, radius in enumerate(sorted(scores)):
                record = scores[radius]
                hits = sum((value >> bit) & 1 for value in flags)
                self.assertEqual(int(record["predicted"]), predicted)
                self.assertEqual(int(record["observed"]), len(observed))
                self.assertEqual(int(record["matched"]), hits)
                self.assertAlmostEqual(
                    float(record["recall_pct"]), 100 * hits / len(observed)
                )

    def test_tampered_cells_not_published(self):
        (self.cells / "12_december" / "selected_cells.npz").write_bytes(b"altered")
        error = self.cli(*self.pair_args(), expected=1)
        self.assertIn("selected_cells.npz", error)

    def test_batch_rejects_partial_history_and_different_forecasts(self):
        folder = self.data.parent
        table = folder / "runs.csv"
        with table.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["year", "month", "land_dir", "cells_dir"])
            writer.writerow(
                [
                    2025,
                    12,
                    self.land.relative_to(folder),
                    self.cells.relative_to(folder),
                ]
            )
        error = self.cli("--runs-csv", str(table), "--verify-history", expected=1)
        self.assertIn("60 months", error)
        error = self.cli("--runs-csv", str(table), "--compare", expected=1)
        self.assertIn("Different predicted locations", error)

        with table.open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow([2025, "December", self.land, self.cells])
        error = self.cli("--runs-csv", str(table), expected=1)
        self.assertIn("Duplicate evaluation month", error)

    def test_mismatched_pair_and_wrong_year(self):
        args = self.pair_args()
        args[5] = "2024"
        self.assertIn("requested year", self.cli(*args, expected=1))
        # Even a semantically identical, modified manifest breaks the pairing.
        with (self.land / "manifest.json").open("a", encoding="utf-8") as f:
            f.write(" ")
        self.assertIn("paired", self.cli(*self.pair_args(), expected=1))

    def test_reference_is_optional_and_asset_check_cannot_verify_scores(self):
        self.assertIn(
            "separately", self.cli("--check-assets", "--verify-history", expected=1)
        )
        with patch.object(
            evaluate.metrics,
            "references",
            side_effect=AssertionError("reference accessed"),
        ):
            self.cli(*self.pair_args())
