"""Observed-location matching, boundary and independent WGS84 checks."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyproj import Geod

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import distance_matching as dm


def direct(predicted, observed, scale):
    """Compute every pair's ellipsoid distance without using the search tree."""

    def coordinates(ids):
        if scale == "blocks":
            r, c = np.divmod(ids, 2250)
            return 110.0075 + c * 0.02, -43.9925 + r * 0.02
        r, c = np.divmod(ids, 9000)
        return 110 + c * 0.005, -44 + r * 0.005

    n, m = len(observed), len(predicted)
    x, y = coordinates(predicted)
    u, v = coordinates(observed)
    _, _, distance = Geod(ellps="WGS84").inv(
        np.tile(x, n), np.tile(y, n), np.repeat(u, m), np.repeat(v, m)
    )
    minimum = distance.reshape(n, m).min(axis=1)
    columns = [np.isin(observed, predicted)]
    columns.extend(
        minimum <= radius + 1e-6 for radius in (5000, 8000, 10000, 12000, 15000)
    )
    return np.packbits(np.column_stack(columns), axis=1, bitorder="little").ravel()


class MatchingTests(unittest.TestCase):
    def test_threshold_bits_and_shared_prediction(self):
        self.assertEqual(dm.RADII, (0, 5, 8, 10, 12, 15))
        for scale, row, width, offsets in (
            ("cells", 2000, 9000, [0, 1, 10, 15, 19, 23, 28]),
            ("blocks", 500, 2250, [0, 1, 3, 4, 5, 6, 7]),
        ):
            observed = (row + np.array(offsets)) * width
            flags = dm.match([observed[0]], observed, scale)
            self.assertEqual(flags.dtype, np.uint8)
            np.testing.assert_array_equal(flags, [63, 62, 60, 56, 48, 32, 0])
            # Multiple close alerts give one match for this observation.
            self.assertEqual(dm.match([0, 2, 3], [1], scale).tolist(), [62])

    def test_millimetre_boundary_and_non_nearest_witness(self):
        # Nine row steps from row 7 measure 5000.000375 m, from row 8
        # they measure 4999.995982 m. Only the second should match at 5 km.
        for row, expected in ((7, 60), (8, 62)):
            result = dm.match([row * 9000], [(row + 9) * 9000], "cells")
            self.assertEqual(result.tolist(), [expected])
        # The nearer point on the reduced sphere is too far on WGS84.
        target = [187 * 9000]
        near, other = 183 * 9000 + 11, 196 * 9000
        self.assertEqual(dm.match([near], target, "cells").tolist(), [60])
        self.assertEqual(dm.match([near, other], target, "cells").tolist(), [62])

    def test_direct_wgs84_across_latitudes_and_chunks(self):
        rng = np.random.default_rng(2025)
        for scale, width in (("blocks", 2250), ("cells", 9000)):
            for row in (0, 700, 1330):
                origin = row * width + 260
                points = origin + rng.integers(0, 300, size=1250) * width
                points += rng.integers(0, 300, size=1250)
                predicted = np.unique(points[:67])
                observed = np.unique(points[60:])
                with patch.object(dm, "_CHUNK", 127):
                    result = dm.match(predicted, observed, scale)
                np.testing.assert_array_equal(
                    result, direct(predicted, observed, scale)
                )

    def test_empty_input_and_grid_edges(self):
        for scale, end in (("blocks", 3824999), ("cells", 61199999)):
            self.assertEqual(dm.match([], [1, 2], scale).tolist(), [0, 0])
            self.assertEqual(dm.match([0], [], scale).size, 0)
            self.assertEqual(dm.match([], [], scale).dtype, np.uint8)
            self.assertEqual(dm.match([0, end], [0, end], scale).tolist(), [63, 63])
            with self.assertRaises(ValueError):
                dm.match([], [end + 1], scale)

    def test_invalid_ids(self):
        for values in ([-1], [2, 2], [3, 1], [1.5], [[1]], [True]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                dm.match(values, [], "blocks")
            with self.subTest(values=values), self.assertRaises(ValueError):
                dm.match([], values, "cells")
        with self.assertRaises(ValueError):
            dm.match([1], [1], "fragments")
