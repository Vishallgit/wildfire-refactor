"""Step 10C cell eligibility, release geometry and Step 10B handoff."""

import csv
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate_forecast
from definitions import GRID
from forecast_inputs import regions
from land_water import MASKS, correct, inputs, load_mask, main
from policy_context import write
from selection import read


class LandWaterTests(unittest.TestCase):
    def test_all_land_water_and_mixed_blocks_at_grid_edges(self):
        owner = np.zeros(GRID, dtype=np.uint8)
        mask = np.zeros(GRID, dtype=bool)
        owner[:4, :8] = 1
        mask[:4, :4] = True
        owner[:4, -4:] = 1
        owner[4, 0] = owner[5, 3] = 1
        mask[4:8, :4] = True  # Unassigned cells still cannot qualify.
        owner[-4:, -4:] = 1
        owner[-1, -1] = 2
        mask[-1, -1] = True
        ids = np.array([0, 1, 2249, 2250, 3824999], dtype=np.int64)
        kept, removed, bits = correct(ids, owner, mask)
        np.testing.assert_array_equal(kept, [0, 2250, 3824999])
        np.testing.assert_array_equal(removed, [1, 2249])
        np.testing.assert_array_equal(bits, [65535, 1 | (1 << 7), 1 << 15])
        self.assertEqual(bits.dtype, np.uint16)
        self.assertEqual(kept.dtype, np.int64)
        self.assertEqual(removed.dtype, np.int64)

    def test_mask_integrity(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            meta = "mask_metadata.json"
            (folder / meta).write_bytes((MASKS / meta).read_bytes())
            (folder / "land_water_mask.npz").write_bytes(b"broken")
            with patch("land_water.MASKS", folder), self.assertRaises(ValueError):
                load_mask()

    def test_empty_and_invalid_selections(self):
        owner = np.zeros(GRID, dtype=np.uint8)
        mask = np.zeros(GRID, dtype=bool)
        owner[:4, :8] = 1
        for values in correct(np.array([], dtype=np.int64), owner, mask):
            self.assertEqual(values.shape, (0,))
        for ids in ([1, 1], [1, 0], [-1], [3825000], [0.5], [[1]]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                correct(np.asarray(ids), owner, mask)


class LandWaterCliTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        policies = base / "policies"
        national = base / "national"
        self.out = base / "corrected"
        write(
            policies / "manifest.json",
            {
                "status": "COMPLETE",
                "format": "wildfire-regional-v1",
                "stage": "policies",
                "year": 2026,
            },
        )
        # Exercise the real Step 10B writers with a small fixed alert selection.
        branches = {r.label: ([], []) for r in regions(12)}
        branches["36"] = ([640760], [])
        branches["25"] = ([1012872, 1015122], [])
        branches["10.0"] = ([], [1493899])
        ids = np.array([640760, 1012872, 1015122, 1493899], dtype=np.int64)
        december = SimpleNamespace(select=lambda *_: (ids, {}))
        cmd = [
            "--year",
            "2026",
            "--month",
            "december",
            "--policies-dir",
            str(policies),
            "--archive-run",
            str(base / "archive"),
            "--output-dir",
            str(national),
        ]
        with (
            patch.object(generate_forecast, "regional", return_value=(branches, {})),
            patch.dict(sys.modules, december=december),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(generate_forecast.main(cmd), 0)
        self.source = next(national.iterdir())

    def cli(self, *options, ok=True):
        cmd = [
            "--national-dir",
            str(self.source),
            "--month",
            "december",
            "--output-dir",
            str(self.out),
            *options,
        ]
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            status = main(cmd)
        self.assertEqual(status, 0 if ok else 1, err.getvalue())
        if not ok:
            self.assertFalse(list(self.out.glob("*/manifest.json")))

    def test_coastal_and_split_region_footprints(self):
        self.cli()
        run = next(self.out.iterdir())
        manifest = read(run / "manifest.json")
        self.assertEqual(manifest["status"], "COMPLETE")
        self.assertEqual(manifest["year"], 2026)
        self.assertEqual(manifest["stage"], "10C")
        with np.load(run / "12_december/blocks.npz", allow_pickle=False) as blocks:
            # Only region 10.0 alerted on 1493899. Its surviving land is in 10.1.
            np.testing.assert_array_equal(
                blocks["global_block_id"], [640760, 1015122, 1493899]
            )
            np.testing.assert_array_equal(blocks["removed_global_block_id"], [1012872])
            np.testing.assert_array_equal(
                blocks["modeled_land_slot_bits"], [32768, 62208, 13107]
            )
            self.assertAlmostEqual(blocks["centre_latitude"][1], -34.9725)
            self.assertAlmostEqual(blocks["centre_longitude"][1], 117.4475)

        folder = run / "12_december"
        with (folder / "blocks.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["eligible_cells"] for r in rows], ["1", "6", "8"])
        self.assertEqual(json.loads(rows[-1]["regional_policy_regions"]), ["10.0"])
        with (folder / "removed.csv").open(encoding="utf8", newline="") as f:
            self.assertEqual(
                [r["global_block_id"] for r in csv.DictReader(f)], ["1012872"]
            )

    def test_reject_historical_october_intermediate(self):
        entry = {"regions": 28, "summary_sha256": "example"}
        summary = {
            "stage": "10B",
            "year": 2025,
            "month": 10,
            "regions": 28,
            "version": "v2",
        }
        with (
            patch("land_water.check_file"),
            patch("land_water.read", return_value=summary),
            self.assertRaisesRegex(ValueError, "v6"),
        ):
            inputs(self.source, {"months": {"10_october": entry}}, 10, 2025)

    def test_reject_wrong_reference_and_changed_input(self):
        self.cli("--compare", ok=False)
        # Keep the array sorted and the count unchanged to test the content check.
        path = self.source / "12_december/filtered.npy"
        ids = np.load(path)
        ids[2] += 1
        np.save(path, ids)
        self.cli(ok=False)

    def test_reject_union_only(self):
        path = self.source / "manifest.json"
        manifest = read(path)
        manifest["stage"] = "10A"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        self.cli(ok=False)
