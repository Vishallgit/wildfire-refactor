"""Step 10D handoff and file formats. The solver is tested separately."""

import csv
import io
import json
import shutil
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cell_selection
import land_water
from definitions import GRID
from generate_forecast import save_alerts
from merge import merge
from policy_context import write
from selection import digest, read


class CellCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Run the real Step 10C command on two small Step 10B alerts."""
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        base = Path(temp.name)
        source = base / "national"
        folder = source / "12_december"
        folder.mkdir(parents=True)
        union = merge({"25": ([1012872, 1015122], [])})
        filtered = save_alerts(folder, "filtered", 12, 2026, union, union.ids)
        write(
            folder / "summary.json",
            {
                "year": 2026,
                "month": 12,
                "version": None,
                "stage": "10B",
                "regions": 40,
                "filtered": filtered,
                "files": {f.name: digest(f) for f in folder.iterdir()},
            },
        )
        write(
            source / "manifest.json",
            {
                "format": "wildfire-national-v1",
                "stage": "10B",
                "status": "COMPLETE",
                "year": 2026,
                "land_mask_applied": False,
                "months": {
                    "12_december": {
                        "regions": 40,
                        "filtered": 2,
                        "summary_sha256": digest(folder / "summary.json"),
                    }
                },
            },
        )
        out = base / "land"
        with redirect_stdout(io.StringIO()):
            status = land_water.main(
                [
                    "--national-dir",
                    str(source),
                    "--month",
                    "dec",
                    "--output-dir",
                    str(out),
                ]
            )
        if status:
            raise RuntimeError("Failed to build Step 10C fixture")
        cls.fixture = next(out.iterdir())

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.source = shutil.copytree(self.fixture, base / "land")
        self.out = base / "results"
        # The first ID is an eligible cell outside this fixture's only alert block.
        self.ids = np.array([16246482, 16255488], dtype=np.int64)

    def cli(self, *options, exact=True, error=None):
        engine = Mock(return_value=(self.ids, {"exact_match": exact}))
        command = [
            "--land-dir",
            str(self.source),
            "--output-dir",
            str(self.out),
            "--month",
            "December",
            *options,
        ]
        stderr = io.StringIO()
        with (
            patch.dict(sys.modules, cell_engine=SimpleNamespace(select_cells=engine)),
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            status = cell_selection.main(command)
        self.assertEqual(status, int(error is not None), stderr.getvalue())
        if error:
            self.assertIn(error, stderr.getvalue())
            self.assertFalse(list(self.out.glob("*/manifest.json")))
        return engine

    def test_real_coastal_selection(self):
        command = [
            "--land-dir",
            str(self.source),
            "--month",
            "12",
            "--output-dir",
            str(self.out),
        ]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cell_selection.main(command), 0)
        folder = next(self.out.iterdir()) / "12_december"
        report = read(folder / "verification.json")
        self.assertIsNone(report["exact_match"])
        self.assertIsNone(report["replay_patches"])
        self.assertEqual(report["original_candidates"], 6)
        self.assertEqual(report["protected_blocks"], 17)
        self.assertEqual(report["protected_native"], 199)
        self.assertEqual(report["missed_blocks"] + report["missed_native"], 0)
        with np.load(folder / "selected_cells.npz") as cells:
            self.assertEqual(report["selected"], len(cells["native_id"]))
            self.assertTrue(cells["gap_helper"].any())

    def test_handoff_and_downloads(self):
        engine = self.cli("--year", "2026", "--full-grid", "--compare")
        month, year, ids, eligible = engine.call_args.args
        self.assertEqual((month, year), (12, 2026))
        np.testing.assert_array_equal(ids, [1015122])
        self.assertTrue(eligible.ravel()[self.ids].all())

        run = next(self.out.iterdir())
        folder = run / "12_december"
        manifest = read(run / "manifest.json")
        self.assertEqual(manifest["stage"], "10D")
        self.assertEqual(manifest["status"], "COMPLETE")
        self.assertEqual(
            manifest["months"]["12_december"]["summary_sha256"],
            digest(folder / "summary.json"),
        )
        summary = read(folder / "summary.json")
        self.assertEqual(summary["gap_helpers"], 1)
        self.assertTrue(read(folder / "verification.json")["exact_match"])
        for name, expected in summary["files"].items():
            self.assertEqual(digest(folder / name), expected)
        with np.load(folder / "selected_cells.npz") as data:
            np.testing.assert_array_equal(data["native_id"], self.ids)
            np.testing.assert_array_equal(data["global_block_id"], [1015120, 1015122])
            np.testing.assert_array_equal(data["gap_helper"], [True, False])
            np.testing.assert_array_equal(data["fire"], [1, 1])
            np.testing.assert_allclose(data["longitude"], [117.41, 117.44])
            np.testing.assert_allclose(data["latitude"], [-34.975, -34.97])
        with (folder / "selected_cells.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["fire"] for r in rows], ["1", "1"])
        self.assertEqual([r["gap_helper"] for r in rows], ["1", "0"])
        with np.load(folder / "full_grid.npz") as data:
            fire = data["fire"]
            self.assertEqual(fire.shape, GRID)
            self.assertEqual(fire.dtype, np.int8)
            self.assertEqual(data["longitude"].shape, (GRID[1],))
            self.assertEqual(data["latitude"].shape, (GRID[0],))
            np.testing.assert_array_equal(
                fire.ravel()[[0, 16246482, 16255488, 16255489]], [-1, 1, 1, 0]
            )
            self.assertEqual(np.count_nonzero(fire == 1), 2)

    def test_reference_is_optional_but_compare_is_strict(self):
        for exact, error in [
            (None, "no matching release"),
            (False, "selected native IDs differ"),
        ]:
            with self.subTest(exact=exact):
                self.cli("--compare", exact=exact, error=error)
        self.cli(exact=None)
        self.assertEqual(len(list(self.out.glob("*/manifest.json"))), 1)
        self.assertFalse(list(self.out.glob("*/*/full_grid.npz")))

    def test_incomplete_or_changed_land_inputs(self):
        self.cli("--year", "2025", error="requested year").assert_not_called()
        self.cli("--month", "all", error="lacks a requested month").assert_not_called()
        path = self.source / "12_december" / "blocks.npz"
        path.write_bytes(b"changed")
        self.cli(error="Unexpected file contents").assert_not_called()

    def test_reject_wrong_land_membership_even_with_updated_file_hashes(self):
        folder = self.source / "12_december"
        with np.load(folder / "blocks.npz") as data:
            arrays = dict(data)
        arrays["modeled_land_slot_bits"][0] ^= np.uint16(1)
        np.savez_compressed(folder / "blocks.npz", **arrays)
        summary = read(folder / "summary.json")
        summary["files"]["blocks.npz"] = digest(folder / "blocks.npz")
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        manifest = read(self.source / "manifest.json")
        manifest["months"]["12_december"]["summary_sha256"] = digest(
            folder / "summary.json"
        )
        (self.source / "manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        self.cli(error="geometry mismatch").assert_not_called()

    def test_no_positive_output_on_water_or_duplicates(self):
        for ids in [[0], [16255488, 16255488]]:
            with self.subTest(ids=ids):
                self.ids = np.array(ids, dtype=np.int64)
                self.cli(error="unique selected IDs")
