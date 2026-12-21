"""Check the nine-month pre-issue extension on two regions sharing a block."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import additional_history as extension
from definitions import array_hash
from geometry import coordinates, regions
from target_source import TargetSource
from temporal_checks import required_months


class RecentHistory(unittest.TestCase):
    def test_cutoffs(self):
        self.assertEqual(extension.dates(10, 2027), [202611, 202612, *range(202701, 202708)])
        self.assertEqual(extension.dates(11, 2027), [202612, *range(202701, 202709)])
        with self.assertRaises(ValueError):
            extension.dates(9, 2027)
        with self.assertRaisesRegex(ValueError, "data-dir"):
            extension.prepare(None, None, 10, 2027)

    def test_historical_unknowns_do_not_override_future_requirements(self):
        for month in (10, 11):
            r = SimpleNamespace(month=month)
            for year in range(2021, 2026):
                history = required_months(month, year, "train", "target")
                self.assertIsNone(extension.prepare(None, None, month, year))
                self.assertEqual(extension.append(None, r, year, None, None, history, [], None), history)
            history = required_months(month, 2026, "train", "target")
            with self.assertRaisesRegex(ValueError, "recent observations"):
                extension.append(None, r, 2026, None, None, history, [], None)

    def test_recent_labels_by_fragment(self):
        owner = np.zeros((4, 4), np.uint8)
        owner[0] = [1, 1, 2, 2]
        axes = coordinates(owner.shape)
        geom = [a for _, a in regions(owner, axes[0], "test")]
        info = dict(labels=["1", "2"], prefix="test", map_sha256="test",
                    fragments=[1, 1], cells=[2, 2],
                    area_km2=[a["effective_area_km2"].sum() for a in geom],
                    slots_sha256=[array_hash(a["native_cell_ids"]) for a in geom],
                    mask_sha256=[array_hash(a["member_mask"]) for a in geom])
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        target = root / "01_target/MODIS_VNP64A1_BA_005_Aus.nc"
        target.parent.mkdir()
        recent = extension.dates(10, 2027)
        with netCDF4.Dataset(target, "w") as ds:
            ds.createDimension("band", 10)
            band = ds.createVariable("band", str, ("band",))
            band[:] = np.array([f"{m//100:04d}-{m%100:02d}" for m in recent + [202708]], object)
            for name, axis in zip(("lat", "lon"), axes):
                ds.createDimension(name, len(axis))
                ds.createVariable(name, "f8", (name,))[:] = axis
            fire = ds.createVariable("burned_area", "i1", ("band", "lat", "lon"), fill_value=-128)
            fire[:] = np.zeros(fire.shape, np.int8)
            fire[:, 0, 0] = 1
            fire[:, 0, 2] = -128
            fire[-1] = 7  # Bad post-cutoff data must never enter the calculation.
        with patch("prepare_targets.load_map", return_value=(owner, info)), \
                patch("prepare_targets.coordinates", return_value=axes), \
                patch.object(extension, "TargetSource", side_effect=lambda path, dates:
                             TargetSource(path, dates, shape=owner.shape)):
            extra = extension.prepare(root, root, 10, 2027)
        for index, expected in ((1, 1), (2, -1)):
            r = SimpleNamespace(month=10, index=index, label=str(index), size=1)
            source = geom[index-1]
            match = dict(global_block_ids=source["global_block_id"], fragment_ids=source["fragment_id"],
                         member_mask=source["member_mask"])
            master = root / f"master{index}"
            (master / "HISTORICAL_TARGET_STORE/monthly").mkdir(parents=True)
            history = required_months(10, 2027, "train", "target")
            files = []
            extended = extension.append(extra, r, 2027, match, master, history, files, Path)
            self.assertEqual(extended, history + recent)
            self.assertEqual(history[-1], 202610)
            self.assertEqual([int(p.stem) for p in files], recent)
            with np.load(files[-1], allow_pickle=False) as labels:
                self.assertEqual(labels["strict_label"].tolist(), [expected])
            match["member_mask"] = ~match["member_mask"]
            with self.assertRaisesRegex(ValueError, "geometry"):
                extension.append(extra, r, 2027, match, master, history, files, Path)


if __name__ == "__main__":
    unittest.main()
