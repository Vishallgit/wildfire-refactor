"""Synthetic Step 4 runs with a split block and an external decimal region label."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feature_validation import SupportRun
from geometry import coordinates, regions
from temporal_checks import required_months


class SupportValidation(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name) / "both_2027"
        root = self.run / "01_january" / "R02"
        self.monthly = root / "HISTORICAL_TARGET_STORE" / "monthly"
        self.monthly.mkdir(parents=True)
        self.mask_file = root / "ACTIVITY_DATA" / "S_initial_block_mask.npy"
        self.mask_file.parent.mkdir()
        self.membership = root / "membership.npz"

        owner = np.zeros((4, 12), np.uint8)
        owner[0] = [1, 1, 2, 0] * 3
        self.arrays = dict(regions(owner, coordinates(owner.shape)[0], "fixture"))[2]
        a = self.arrays
        self.members = dict(region_index=2, region_label="5.1", global_block_id=a["global_block_id"],
                            fragment_id=a["fragment_id"], member_mask=a["member_mask"],
                            eligible_count=a["member_count"], area_km2=a["effective_area_km2"])
        np.savez_compressed(self.membership, **self.members)
        self.mask = np.array([True, False, True])
        np.save(self.mask_file, self.mask)
        dates = required_months(1, 2027, "train", "target")
        for i, date in enumerate(dates[:62]):
            # The 61st month determines support. The 62nd must never affect it.
            complete = self.mask if i == 60 else np.full(3, i < 61)
            np.savez_compressed(self.monthly / f"{date}.npz",
                                complete_observation_loss_mask=complete,
                                strict_label=np.array(["must not be read"], dtype=object))
        self.summary = dict(fragments=2, eligible_cells=2,
                            area_km2=float(a["effective_area_km2"][self.mask].sum()))
        self.region = dict(index=2, label="5.1", fragments=3, initial_support=self.summary)
        self.model = dict(model_month=1, target_year=2027, history=dates, evaluation=[202701],
                          initial_support_months=dates[:61], map_sha256="a" * 64, regions=[self.region])
        self.report = dict(mode="both", status="COMPLETE", year=2027,
                           finished_utc="2027-03-02T10:00:00+00:00",
                           target=dict(name="burned_area", role="target",
                                       variable="burned_area", placeholder=False),
                           models=[self.model])
        self.write()

    def write(self, report=None):
        (self.run / "manifest.json").write_text(
            json.dumps(self.report if report is None else report), encoding="utf-8")

    def load(self, **changes):
        args = dict(month=1, index=2, label="5.1", map_sha256="a" * 64, arrays=self.arrays)
        args.update(changes)
        return SupportRun(self.run, 2027).load(**args)

    def test_subset_does_not_require_evaluation_other_regions_or_later_outcomes(self):
        mask = self.load()
        np.testing.assert_array_equal(mask, self.mask)
        self.assertFalse(mask.flags.writeable)
        self.assertEqual(mask.dtype, np.bool_)
        self.report["mode"] = "train"
        self.model["evaluation"] = []
        self.model["regions"].append(dict(self.region, index=1, label="1"))
        self.write()
        np.testing.assert_array_equal(self.load(), self.mask)

    def test_missing_and_malformed_metadata(self):
        for change in (dict(status="PARTIAL"), dict(mode="evaluate"), dict(year=2026),
                       dict(models=[]), dict(target={}), dict(finished_utc=None),
                       dict(models=[self.model, self.model])):
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                self.write(dict(self.report, **change))
                SupportRun(self.run, 2027)
        for change in (dict(target_year=2026), dict(map_sha256="invalid"),
                       dict(history=self.model["history"][:-1]),
                       dict(initial_support_months=self.model["history"][1:62]),
                       dict(regions=[self.region, dict(self.region, index=1)]),
                       dict(regions=[self.region, dict(self.region, label="3")]),
                       dict(regions=[dict(self.region, label="../R01")])):
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                self.write(dict(self.report, models=[dict(self.model, **change)]))
                SupportRun(self.run, 2027)

    def test_partial_directory_is_never_accepted(self):
        partial = self.run.with_suffix(".partial")
        self.run.rename(partial)
        with self.assertRaisesRegex(ValueError, "partial"):
            SupportRun(partial, 2027)

    def test_wrong_map_or_region(self):
        for change in (dict(month=2), dict(index=1), dict(label="2"),
                       dict(label="../R02"), dict(map_sha256="b" * 64)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load(**change)

    def test_reject_combined_december_support_before_opening_membership(self):
        dates = required_months(12, 2027, "train", "target")
        self.model.update(model_month=12, history=dates, initial_support_months=dates[:61],
                          evaluation=[202712], regions=[dict(self.region, index=10, label="10")])
        self.write()
        for index, label in [(10, "10.0"), (40, "10.1")]:
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "Regenerate December"):
                self.load(month=12, index=index, label=label, map_sha256="b" * 64)

    def test_membership_must_match_every_field(self):
        bad = dict(region_label="2", region_index=1, global_block_id=np.array([2, 1, 0]),
                   fragment_id=self.arrays["fragment_id"][::-1],
                   member_mask=self.arrays["member_mask"][:, ::-1],
                   eligible_count=np.full(3, 2, np.uint8),
                   area_km2=self.arrays["effective_area_km2"] + 0.01)
        for key, value in bad.items():
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                np.savez_compressed(self.membership, **{**self.members, key: value})
                self.load()

    def test_tampered_population_and_area(self):
        for key, value in (("fragments", 1), ("eligible_cells", 3), ("area_km2", 2.0)):
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "population"):
                report = deepcopy(self.report)
                report["models"][0]["regions"][0]["initial_support"][key] = value
                self.write(report)
                self.load()

    def test_same_counts_and_area_cannot_hide_a_swapped_mask(self):
        np.save(self.mask_file, np.array([False, True, True]))
        with self.assertRaisesRegex(ValueError, "61"):
            self.load()
        for mask in (self.mask.astype(np.uint8), self.mask[:, None]):
            np.save(self.mask_file, mask)
            with self.assertRaisesRegex(ValueError, "boolean"):
                self.load()

    def test_historical_mask_must_be_present_and_boolean(self):
        path = self.monthly / "200901.npz"
        np.savez(path, complete_observation_loss_mask=self.mask.astype(np.uint8))
        with self.assertRaises(ValueError):
            self.load()
        np.savez(path, strict_label=np.zeros(3))
        with self.assertRaisesRegex(ValueError, "200901"):
            self.load()


if __name__ == "__main__":
    unittest.main()
