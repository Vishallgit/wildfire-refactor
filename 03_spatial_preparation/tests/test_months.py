"""Test the final monthly definitions and exported files independently of training."""

from pathlib import Path
import csv
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from definitions import (GRID, MONTHS, array_hash, expand_spans, load_map, select_months,
                         verify_december_model, verify_region)
from geometry import coordinates, regions
from prepare_spatial import write_grid


class DefinitionsTests(unittest.TestCase):
    def test_month_selection(self):
        for i, name in enumerate(MONTHS, 1):
            for text in (name.upper(), name[:3], str(i), f"{i:02d}"):
                self.assertEqual(select_months(text), [i])
        self.assertEqual(select_months("ALL"), list(range(1, 13)))
        for bad in ("", "0", "13", "Janu"):
            with self.assertRaises(ValueError):
                select_months(bad)

    def test_span_end_is_exclusive_and_gaps_stay_unassigned(self):
        spans = np.array([[0, 0, 1, 1], [0, 2, 4, 1], [1, 1, 4, 2]])
        actual = expand_spans(spans, (2, 4), 2)
        np.testing.assert_array_equal(actual, [[1, 0, 1, 1], [0, 2, 2, 2]])

    def test_invalid_or_overlapping_spans_never_overwrite_cells(self):
        for rows in ([[0, 0, 2, 1], [0, 1, 3, 2]], [[0, -1, 1, 1]], [[1, 1, 5, 1]],
                     [[0, 0, 0, 1]], [[2, 0, 1, 1]], [[1, 0, 1, 3]], [[0, 0, 1, 0]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                expand_spans(np.array(rows), (2, 4), 2)

    def test_twelve_final_maps(self):
        counts = (39, 38, 35, 33, 29, 25, 26, 30, 28, 28, 32, 40)
        totals = (1760112, 1760078, 1759221, 1758893, 1757846, 1757096,
                  1757613, 1757823, 1757037, 1757476, 1758394, 1742688)
        lat, _ = coordinates()
        hashes = set()
        for i, count in enumerate(counts, 1):
            with self.subTest(month=i):
                owner, info = load_map(i)
                self.assertEqual(owner.shape, GRID)
                self.assertEqual(len(info["labels"]), count)
                self.assertEqual(info["fragments"].sum(), totals[i-1])
                self.assertEqual(np.count_nonzero(owner), 27_546_095 if i == 12 else 27_825_869)
                self.assertEqual(np.count_nonzero(owner[lat < -40]), 0 if i == 12 else 279_774)
                hashes.add(str(info["map_sha256"]))
                if i == 1:
                    self.assertEqual(list(info["labels"][[5, 11, 30]]), ["5.1", "10.1", "30.1"])
        self.assertEqual(len(hashes), 12)

    def test_december_production_split(self):
        from hashlib import sha256
        owner, info = load_map(12)
        labels = [str(i) for i in range(1, 40)] + ["10.1"]
        labels[9] = "10.0"
        self.assertEqual(info["labels"].tolist(), labels)
        verify_december_model(dict(month=12, map_sha256=str(info["map_sha256"]),
                                   regions=[dict(index=i, label=labels[i-1]) for i in (10, 40)]))
        # Recombining the two areas must recover every cell of the original map.
        parent = owner.copy()
        parent[parent == 40] = 10
        self.assertEqual(sha256(parent).hexdigest(),
                         "fe94ca52a4fe95f78417103fd2e8f9b5ea787ecde356b86b251e520cbff83dc5")
        parts = {}
        for i, a in regions(owner, coordinates()[0], str(info["prefix"])):
            if i in (10, 40):
                verify_region(i, a, info)
                parts[i] = a
        # Independent fingerprints from the production geometry and forecast records.
        for i, n, cells, slots, names in [
            (10, 21761, 339561, "6d6576cd4dafcc6fede758a5de3fd6bf1019049b2298b2fbf9b9114aaec51151",
             "98444a7a0a883ceab32009797e06cd53529d5a743fa696c10fbd447a7435b981"),
            (40, 20956, 330518, "e4daf58f06a103a4873a1d0c16b1655d215ede0f70a37dcedab6a38092583365",
             "4bbc7fa9f86c44294faeae050442ba801f0547f01b45538877617957ed683411")
        ]:
            self.assertEqual(len(parts[i]["global_block_id"]), n)
            self.assertEqual(int(parts[i]["member_mask"].sum()), cells)
            self.assertEqual(array_hash(parts[i]["native_cell_ids"]), slots)
            self.assertEqual(array_hash(parts[i]["fragment_id"]), names)
        shared, a, b = np.intersect1d(parts[10]["global_block_id"], parts[40]["global_block_id"],
                                     return_indices=True)
        self.assertEqual(len(shared), 257)
        self.assertFalse(np.any(parts[10]["member_mask"][a] & parts[40]["member_mask"][b]))
        self.assertTrue(parts[10]["shared_global_block"][a].all())
        self.assertTrue(parts[40]["shared_global_block"][b].all())

    def test_wrong_slot_or_mask_is_detected(self):
        owner, info = load_map(1)
        index, arrays = next(regions(owner, coordinates()[0], str(info["prefix"])))
        verify_region(index, arrays, info)
        for key in ("native_cell_ids", "member_mask"):
            altered = arrays[key].copy()
            altered[0, 0] ^= 1
            with self.assertRaisesRegex(ValueError, key):
                verify_region(index, {**arrays, key: altered}, info)


class ExportTests(unittest.TestCase):
    def test_netcdf_and_csv_index_lookup(self):
        grid = np.array([[0, 1, 2, 0], [2, 2, 0, 1]], dtype="u1")
        from hashlib import sha256
        info = dict(labels=["5", "5.1"], cells=[2, 3], fragments=[1, 1],
                    area_km2=[0.45, 0.67], map_sha256=sha256(grid).hexdigest())
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_grid(path, 1, grid, info, *coordinates(grid.shape))
            with Dataset(path / "regions.nc") as ds:
                self.assertEqual(ds.month_number, 1)
                self.assertEqual(ds["region_index"].dimensions, ("lat", "lon"))
                self.assertFalse(np.ma.is_masked(ds["region_index"][:]))
                np.testing.assert_array_equal(ds["region_index"][:], grid)
            with (path / "regions.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[1]["region_label"], "5.1")
            self.assertEqual(rows[1]["region_index"], "2")


if __name__ == "__main__":
    unittest.main()
