"""Synthetic tests for native-cell coordinates and regional block fragments."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import block_slots, cell_area, coordinates, regions


def reference_areas(latitude):
    """Integrate the WGS84 surface element across each cell with Simpson's rule."""
    a = 6378.137  # kilometres
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    step = np.deg2rad(0.005)
    phi = np.deg2rad(latitude)

    def density(angle):
        factor = 1 - e2 * np.sin(angle) ** 2
        meridian_radius = a * (1 - e2) / factor ** 1.5
        parallel_radius = a * np.cos(angle) / np.sqrt(factor)
        return meridian_radius * parallel_radius

    return step ** 2 * (density(phi - step / 2) + 4 * density(phi) + density(phi + step / 2)) / 6


class GridTests(unittest.TestCase):
    def test_native_centres_and_custom_shape(self):
        for height, width in ((6800, 9000), (8, 12)):
            with self.subTest(shape=(height, width)):
                lat, lon = coordinates((height, width))
                self.assertEqual(lat.dtype, np.float64)
                self.assertEqual(lon.dtype, np.float64)
                np.testing.assert_allclose(lat, -44 + np.arange(height) * 0.005, rtol=0, atol=1e-11)
                np.testing.assert_allclose(lon, 110 + np.arange(width) * 0.005, rtol=0, atol=1e-11)

    def test_cell_area_matches_ellipsoid_and_equatorial_symmetry(self):
        lat = np.array([-44.0, -23.125, -10.005, 0.0, 10.005, 23.125, 44.0])
        area = cell_area(lat)
        np.testing.assert_allclose(area, reference_areas(lat), rtol=1e-8, atol=0)
        np.testing.assert_allclose(area, area[::-1], rtol=1e-8, atol=0)
        self.assertTrue(np.all(np.diff(area[:4]) > 0))

    def test_native_grid_corner_ids(self):
        ids = np.array([0, 8999, 6799 * 9000, 6800 * 9000 - 1], dtype=np.int64)
        blocks, slots = block_slots(ids)
        self.assertEqual(blocks.dtype, np.int64)
        self.assertEqual(slots.dtype, np.int64)
        np.testing.assert_array_equal(blocks, [0, 2249, 3822750, 3824999])
        np.testing.assert_array_equal(slots, [0, 3, 12, 15])

    def test_every_slot_round_trips_across_block_rows_and_columns(self):
        ids = np.arange(8 * 12, dtype=np.int64)
        blocks, slots = block_slots(ids, width=12)
        np.testing.assert_array_equal(np.sort(blocks * 16 + slots), ids)
        row = (blocks // 3) * 4 + slots // 4
        col = (blocks % 3) * 4 + slots % 4
        np.testing.assert_array_equal(row * 12 + col, ids)


class FragmentTests(unittest.TestCase):
    def setUp(self):
        # Top row of blocks: full, coastal, wholly unassigned.
        # Bottom row: split with gaps, split without gaps, full.
        self.owner = np.array([
            [1, 1, 1, 1,   2, 0, 0, 2,   0, 0, 0, 0],
            [1, 1, 1, 1,   2, 0, 0, 0,   0, 0, 0, 0],
            [1, 1, 1, 1,   0, 0, 0, 2,   0, 0, 0, 0],
            [1, 1, 1, 1,   2, 0, 0, 0,   0, 0, 0, 0],
            [1, 1, 2, 0,   2, 2, 3, 3,   3, 3, 3, 3],
            [1, 0, 2, 0,   2, 2, 3, 3,   3, 3, 3, 3],
            [1, 0, 0, 2,   2, 2, 3, 3,   3, 3, 3, 3],
            [0, 0, 0, 2,   2, 2, 3, 3,   3, 3, 3, 3],
        ], dtype=np.uint8)
        self.lat = -44 + 0.005 * np.arange(8)
        self.prefix = "synthetic:three:example"
        self.parts = list(regions(self.owner, self.lat, self.prefix))

    def test_order_shared_blocks_and_fragment_names(self):
        self.assertEqual([index for index, _ in self.parts], [1, 2, 3])
        expected = {
            1: ([0, 3], [16, 4], [False, True]),
            2: ([1, 3, 4], [5, 4, 8], [False, True, True]),
            3: ([4, 5], [8, 16], [True, False]),
        }
        for index, arrays in self.parts:
            blocks, counts, shared = expected[index]
            np.testing.assert_array_equal(arrays["global_block_id"], blocks)
            np.testing.assert_array_equal(arrays["member_count"], counts)
            np.testing.assert_array_equal(arrays["shared_global_block"], shared)
            labels = [f"{self.prefix}:R{index:02d}:r{b // 3:04d}:c{b % 3:04d}" for b in blocks]
            np.testing.assert_array_equal(arrays["fragment_id"], labels)

    def test_fragment_arrays_use_the_expected_storage_types_and_shapes(self):
        for _, arrays in self.parts:
            n = len(arrays["global_block_id"])
            for key, dtype in (
                ("global_block_id", np.int64), ("native_cell_ids", np.int64),
                ("member_mask", np.bool_), ("member_count", np.uint8),
                ("effective_area_km2", np.float64), ("shared_global_block", np.bool_),
            ):
                shape = (n, 16) if key in ("native_cell_ids", "member_mask") else (n,)
                self.assertEqual(arrays[key].shape, shape, key)
                self.assertEqual(arrays[key].dtype, dtype, key)
            self.assertEqual(arrays["fragment_id"].shape, (n,))
            self.assertEqual(arrays["fragment_id"].dtype.kind, "U")

    def test_members_keep_native_slots_without_overlaps_or_missing_cells(self):
        recovered = np.zeros(self.owner.size, dtype=np.uint8)
        row_areas = reference_areas(self.lat)
        for index, arrays in self.parts:
            ids = arrays["native_cell_ids"]
            mask = arrays["member_mask"]
            np.testing.assert_array_equal(mask.sum(axis=1), arrays["member_count"])
            self.assertTrue(np.all(ids[~mask] == -1))
            for i, block in enumerate(arrays["global_block_id"]):
                r, c = divmod(int(block), 3)
                tile = self.owner[4*r:4*r+4, 4*c:4*c+4].ravel()
                np.testing.assert_array_equal(mask[i], tile == index)
                slots = np.flatnonzero(mask[i])
                expected = (4*r + slots // 4) * 12 + 4*c + slots % 4
                members = ids[i, mask[i]]
                np.testing.assert_array_equal(members, expected)
                self.assertFalse(recovered[members].any())
                recovered[members] = index
                np.testing.assert_allclose(arrays["effective_area_km2"][i],
                                           row_areas[expected // 12].sum(), rtol=1e-8, atol=0)
        np.testing.assert_array_equal(recovered.reshape(self.owner.shape), self.owner)


if __name__ == "__main__":
    unittest.main()
