"""Historical activity-count admission against a real Step 4 regional store."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

STEP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STEP), str(STEP.parent / "06_feature_preprocessing")]
from training_dataset import TargetIndex
from preprocessing_inputs import Region
from geometry import coordinates, regions
from labels import _slot_mask
from target_store import RegionStore
from temporal_checks import required_months


class TrainingDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        folder = cls.root / "01_january"
        folder.mkdir()

        # Three split blocks, with slots 0 and 15 assigned to the test region.
        grid = np.ones((4, 12), dtype=np.uint8)
        grid[0, ::4] = grid[-1, 3::4] = 2
        a = dict(regions(grid, coordinates(grid.shape)[0], "test"))[2]
        store = RegionStore(folder, 2, "5.1", a)
        dates = required_months(1, 2021, "train", "target")
        for date in dates:
            plane = np.zeros(grid.shape, np.int8)
            plane[grid == 1] = 1  # Neighboring burns must never enter this region.
            if date == dates[60]:
                plane[0, 8] = -1  # Remove the last block from S_initial.
            elif date == 200401:
                plane[0, 0] = plane[3, 3] = plane[0, 8] = 1
            elif date == 200501:
                plane[0, 0] = plane[0, 4] = 1
            elif date == 201001:
                plane[0, 0], plane[3, 3] = 1, -1  # Known positive but incomplete.
            elif date == 201101:
                plane[0, 0] = -1  # Unknown block outcome.
            elif date == 201201:
                plane[0, 8] = -1  # Incomplete outside S_initial, still eligible.
            store.add(date, plane)
        store.finish(dates)
        fixed = store.support
        summary = dict(fragments=int(fixed.sum()), eligible_cells=int(store.eligible[fixed].sum()),
                       area_km2=float(store.area[fixed].sum()))
        record = dict(index=2, label="5.1", fragments=3, initial_support=summary)
        model = dict(model_month=1, target_year=2021, map_sha256="a" * 64, regions=[record],
                     history=dates, initial_support_months=dates[:61], evaluation=[202101])
        metadata = dict(mode="both", status="COMPLETE", year=2021, models=[model],
                        finished_utc="2021-03-01T12:00:00+00:00",
                        target=dict(role="target", name="burned_area",
                                    variable="burned_area", placeholder=False))
        (cls.root / "manifest.json").write_text(json.dumps(metadata), encoding="utf-8")
        identity = dict(forecast_year=2021, month=1, label="5.1", index=2, fragments=3,
                        map_sha256=model["map_sha256"], initial_sha256=sha256(fixed).hexdigest(),
                        global_block_id_sha256=sha256(a["global_block_id"]).hexdigest(),
                        member_bits_sha256=sha256(_slot_mask(a["member_mask"])).hexdigest())
        cls.region = Region(1, "5.1", 2, 3, identity)
        cls.monthly = store.root / "HISTORICAL_TARGET_STORE" / "monthly"
        cls.table = store.root / "ACTIVITY_DATA" / "target_counts.csv"

    def test_annual_targets_exclude_partial_positives_and_unknowns(self):
        data = TargetIndex(self.root, 2021).counts(self.region)
        self.assertEqual(data.N, 2)
        self.assertEqual(data.targets, [y * 100 + 1 for y in range(2004, 2021) if y not in (2010, 2011)])
        self.assertEqual(data.counts, [1, 2] + [0] * 13)
        self.assertEqual(data.excluded, [201001, 201101])
        self.assertEqual(len(data.rows), 17)
        partial, unknown = data.rows[6:8]
        self.assertTrue(partial["step4_exact_count_available"])
        self.assertFalse(partial["exact_count_available"])
        self.assertIsNone(partial["exact_count"])
        self.assertEqual(partial["lower_bound"], partial["upper_bound"])
        self.assertEqual(unknown["unknown_count"], 1)
        self.assertEqual(unknown["upper_bound"] - unknown["lower_bound"], 1)
        self.assertEqual(data.support_sha256, sha256(np.array([True, True, False])).hexdigest())

    def test_year_layout_and_support_must_match_the_fitted_region(self):
        with self.assertRaisesRegex(ValueError, "forecast year"):
            TargetIndex(self.root, 2022)
        targets = TargetIndex(self.root, 2021)
        for key in ("global_block_id_sha256", "member_bits_sha256", "map_sha256", "initial_sha256"):
            changed = replace(self.region, identity={**self.region.identity, key: "b" * 64})
            with self.subTest(key=key), self.assertRaises(ValueError):
                targets.counts(changed)

    def test_shifted_history_and_changed_summary_fail(self):
        original = self.table.read_bytes()
        self.addCleanup(self.table.write_bytes, original)
        targets = TargetIndex(self.root, 2021)
        self.table.write_bytes(original.replace(b"200401,", b"202101,", 1))
        with self.assertRaisesRegex(ValueError, "calendar"):
            targets.counts(self.region)
        self.table.write_bytes(original.replace(b"S_initial,2,1,", b"S_initial,2,0,", 1))
        with self.assertRaisesRegex(ValueError, "positive_blocks"):
            targets.counts(self.region)

    def test_corrupt_masks_and_labels_fail(self):
        target = self.monthly / "202001.npz"
        self.addCleanup(target.write_bytes, target.read_bytes())
        with np.load(target, allow_pickle=False) as data:
            arrays = dict(data)
        for key in ("complete_observation_loss_mask", "strict_label", "observed_mask", "burned_mask"):
            changed = arrays[key].copy()
            changed[0] ^= True
            np.savez(target, **{**arrays, key: changed})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "202001"):
                TargetIndex(self.root, 2021).counts(self.region)


if __name__ == "__main__":
    unittest.main()
