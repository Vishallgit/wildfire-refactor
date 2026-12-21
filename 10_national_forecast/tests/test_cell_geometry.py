"""Compare national row spans against direct WGS84 distances on small domains."""

import sys
import unittest
from pathlib import Path

import numpy as np
from pyproj import Geod

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cell_geometry import GRID, build_problem, centres
from land_water import load_map, load_mask


def distances(a, b):
    """Minimum distance from each point in a to any point in b."""
    if len(b[0]) == 0:
        return np.full(len(a[0]), np.inf)
    n, m = len(a[0]), len(b[0])
    _, _, d = Geod(ellps="WGS84").inv(
        np.repeat(a[0], m), np.repeat(a[1], m), np.tile(b[0], n), np.tile(b[1], n)
    )
    return d.reshape(n, m).min(axis=1)


class CellGeometryTests(unittest.TestCase):
    def test_coastal_footprint(self):
        eligible = load_mask() & (load_map(12)[0] > 0)
        p = build_problem(np.array([1015122]), eligible, 1e-6)
        np.testing.assert_array_equal(
            p.original_native_candidates,
            [16255488, 16255489, 16264488, 16264489, 16264490, 16264491],
        )
        lon, lat = centres(p.original_alert_ids, "block")
        self.assertAlmostEqual(lon[0], 117.4475)
        self.assertAlmostEqual(lat[0], -34.9725)
        self.assertEqual(len(p.unreachable_original_native_ids), 3)
        self.assertEqual(len(p.unreachable_original_block_ids), 1)
        self.assertEqual(len(p.additional_native_ids), 307)
        self.assertTrue(eligible.flat[p.additional_native_ids].all())

    def test_exact_targets_and_helpers(self):
        # Include all corners, varied latitudes, row boundaries and partial blocks.
        rng = np.random.default_rng(1803)
        land = np.zeros(GRID, dtype=bool)
        ids = np.array([0, 2249, 1855805, 2125001, 3822750, 3824999])
        for bid in ids:
            row, col = divmod(bid, 2250)
            r, c = 4 * row, 4 * col
            x = land[max(0, r - 25) : r + 30, max(0, c - 30) : c + 34]
            x[:] = rng.random(x.shape) < 0.04
            land[r, c] = True

        native = np.flatnonzero(land)
        parents = (native // 36000) * 2250 + (native % 9000) // 4
        blocks = np.unique(parents)
        base = native[np.isin(parents, ids)]
        for tol in (0, 1e-6):
            p = build_problem(ids, land, tol)
            np.testing.assert_array_equal(p.original_native_candidates, base)
            expected = np.array([], dtype=np.int64)
            for kind, domain in [("native", native), ("block", blocks)]:
                near = distances(centres(domain, kind), centres(ids, "block"))
                protected = domain[near <= 5000 + tol]
                np.testing.assert_array_equal(
                    getattr(p, f"protected_{kind}_ids"), protected
                )
                nearest = distances(centres(protected, kind), centres(base, "native"))
                gaps = protected[nearest > 5000 + tol]
                np.testing.assert_array_equal(
                    getattr(p, f"unreachable_original_{kind}_ids"), gaps
                )
                helper_distances = distances(
                    centres(native, "native"), centres(gaps, kind)
                )
                expected = np.union1d(expected, native[helper_distances <= 5000 + tol])
            np.testing.assert_array_equal(p.additional_native_ids, expected)
            np.testing.assert_array_equal(
                p.candidate_native_ids, np.union1d(base, expected)
            )
            self.assertTrue(all(a.dtype == np.int64 for a in vars(p).values()))

    def test_empty_and_invalid(self):
        land = np.zeros(GRID, dtype=bool)
        empty = build_problem(np.array([], dtype=np.int64), land, 0.0)
        self.assertTrue(all(a.shape == (0,) for a in vars(empty).values()))
        land[0, :8] = True
        for ids in ([0.5], [-1], [3825000], [[0]], [1, 0], [0, 0], [2]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                build_problem(ids, land, 0)
        with self.assertRaises(ValueError):
            build_problem([0], land, 1)
        with self.assertRaises(ValueError):
            build_problem([0], land[:20], 0)
        with self.assertRaises(ValueError):
            build_problem([0], land.view(np.uint8), 0)
