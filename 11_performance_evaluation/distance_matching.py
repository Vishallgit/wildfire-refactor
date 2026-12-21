"""National observed-to-predicted recall on the two Australian grids."""

from itertools import chain

import numpy as np
from pyproj import Geod
from scipy.spatial import cKDTree

RADII = (0, 5, 8, 10, 12, 15)
_WGS84 = Geod(ellps="WGS84")
_TOLERANCE_M = 1e-6
_CHUNK = 65536


def _ids(values, size):
    ids = np.asarray(values)
    if (
        ids.ndim != 1
        or (ids.size and ids.dtype.kind not in "iu")
        or (ids.size and (ids[0] < 0 or ids[-1] >= size))
        or np.any(ids[1:] <= ids[:-1])
    ):
        raise ValueError(
            "Expected ascending, unique integer IDs inside the selected grid"
        )
    return ids.astype(np.int64, copy=False)


def _centres(ids, stride):
    row, col = np.divmod(ids, 9000 // stride)
    offset = (stride - 1) / 2
    lon = 110 + (col * stride + offset) * 0.005
    lat = -44 + (row * stride + offset) * 0.005
    return lon, lat


def _sphere(lon, lat):
    """Reduced latitude maps the WGS84 ellipsoid to the unit sphere."""
    beta = np.arctan((_WGS84.b / _WGS84.a) * np.tan(np.radians(lat)))
    angle = np.radians(lon)
    xy = np.cos(beta)
    return np.column_stack((xy * np.cos(angle), xy * np.sin(angle), np.sin(beta)))


def _inside(tree, points, targets, xyz, nearest, radius):
    # Scaling the unit sphere by (a, a, b) produces WGS84. For central
    # angle theta the shortest surface path therefore lies in [b*theta,
    # a*theta]. Round the bounds outwards, then test ambiguous pairs exactly.
    inner = 2 * np.sin(radius / (2 * _WGS84.a)) - 1e-12
    outer = 2 * np.sin(radius / (2 * _WGS84.b)) + 1e-12
    hit = nearest < inner
    uncertain = np.flatnonzero((nearest <= outer) & ~hit)
    if uncertain.size:
        # A different neighbour may be nearer on the ellipsoid.
        groups = tree.query_ball_point(xyz[uncertain], outer)
        p = np.fromiter(chain.from_iterable(groups), dtype=np.intp)
        t = np.repeat(uncertain, np.fromiter(map(len, groups), dtype=np.intp))
        _, _, metres = _WGS84.inv(
            targets[0][t].tolist(),
            targets[1][t].tolist(),
            points[0][p].tolist(),
            points[1][p].tolist(),
        )
        hit[t[np.asarray(metres) <= radius]] = True
    return hit


def match(predicted, observed, scale):
    """Return one byte per observed ID, in input order.

    Bit 0 means the identical ID, bits 1–5 mean at least one predicted
    centre within 5, 8, 10, 12 or 15 km, respectively. National matching
    allows the same alert to cover any number of observed locations.
    """
    if scale not in ("blocks", "cells"):
        raise ValueError("Expected 'blocks' or 'cells'")
    stride = 4 if scale == "blocks" else 1
    size = (6800 // stride) * (9000 // stride)
    predicted = _ids(predicted, size)
    observed = _ids(observed, size)
    flags = np.zeros(len(observed), dtype=np.uint8)
    if not len(predicted) or not len(observed):
        return flags

    points = _centres(predicted, stride)
    tree = cKDTree(_sphere(*points))
    for start in range(0, len(observed), _CHUNK):
        rows = slice(start, start + _CHUNK)
        targets = _centres(observed[rows], stride)
        xyz = _sphere(*targets)
        nearest, index = tree.query(xyz)
        flags[rows] = predicted[index] == observed[rows]
        for bit, km in enumerate(RADII[1:], 1):
            radius = 1000 * km + _TOLERANCE_M
            hits = _inside(tree, points, targets, xyz, nearest, radius)
            flags[rows] |= hits.astype(np.uint8) << bit
    return flags
