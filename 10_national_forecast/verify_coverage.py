"""Independently verify national Step 10D selections on WGS84."""

from itertools import chain

import numpy as np
from pyproj import Geod
from scipy.spatial import cKDTree

_WGS84 = Geod(ellps="WGS84")
_SHAPE = (6800, 9000)
_CHUNK = 131072


def _ids(values, label, size):
    ids = np.asarray(values)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or (ids.size and (ids[0] < 0 or ids[-1] >= size))
        or np.any(ids[1:] <= ids[:-1])
    ):
        raise ValueError(f"Expected unique ascending in-grid {label} IDs")
    return ids.astype(np.int64, copy=False)


def _centres(ids, blocks):
    """Decode IDs here so a mistake in the selector's coordinates cannot pass unnoticed."""
    if blocks:
        row, col = np.divmod(ids, 2250)
        row, col = row * 4 + 1.5, col * 4 + 1.5
    else:
        row, col = np.divmod(ids, 9000)
    return 110 + 0.005 * col, -44 + 0.005 * row


def _sphere(lon, lat):
    """Map the WGS84 ellipsoid to the unit sphere using reduced latitude."""
    angle = np.radians(lon)
    beta = np.arctan((_WGS84.b / _WGS84.a) * np.tan(np.radians(lat)))
    xy = np.cos(beta)
    return np.column_stack((xy * np.cos(angle), xy * np.sin(angle), np.sin(beta)))


def _covered(tree, points, lon, lat, radius):
    # Scaling the unit sphere by (a, a, b) gives WGS84. Every path length
    # scales by a factor in [b, a], so the shortest surface distance lies
    # between b*theta and a*theta for spherical angle theta. The guard band
    # expands the exact checks only. It never changes the acceptance radius.
    inner = 2 * np.sin(radius / (2 * _WGS84.a)) - 1e-12
    outer = 2 * np.sin(radius / (2 * _WGS84.b)) + 1e-12
    xyz = _sphere(lon, lat)
    nearest, _ = tree.query(xyz, distance_upper_bound=outer)
    covered = nearest < inner
    uncertain = np.flatnonzero(np.isfinite(nearest) & ~covered)
    if uncertain.size:
        # The nearest spherical neighbour need not be nearest on the ellipsoid.
        groups = tree.query_ball_point(xyz[uncertain], outer)
        candidates = np.fromiter(chain.from_iterable(groups), dtype=np.intp)
        targets = np.repeat(uncertain, np.fromiter(map(len, groups), dtype=np.intp))
        _, _, metres = _WGS84.inv(
            lon[targets].tolist(),
            lat[targets].tolist(),
            points[0][candidates].tolist(),
            points[1][candidates].tolist(),
        )
        covered[targets[np.asarray(metres) <= radius]] = True
    return covered


def verify(problem, selected, eligible, tolerance):
    """Check every protected block and native centre against the selected locations.

    The inputs are geographic arrays only. The search uses neither the solver's
    coverage edges nor its distances. A missed centre invalidates the result.
    """
    if tolerance not in (0.0, 1e-6):
        raise ValueError("Expected the monthly tolerance of 0 or 1e-6 metres")
    if eligible.shape != _SHAPE or eligible.dtype != np.bool_:
        raise ValueError("Expected the boolean 6800 by 9000 eligibility grid")
    selected = _ids(selected, "selected native", eligible.size)
    if not np.all(eligible.ravel()[selected]):
        raise ValueError("Selected cells include ineligible locations")
    if not np.isin(selected, problem.candidate_native_ids).all():
        raise ValueError("Selected cells outside the permitted candidate pool")
    helpers = np.isin(selected, problem.additional_native_ids)
    if not np.array_equal(
        ~helpers, np.isin(selected, problem.original_native_candidates)
    ):
        raise ValueError("Inconsistent original and gap-helper candidate membership")

    points = _centres(selected, blocks=False)
    tree = cKDTree(_sphere(*points))
    radius = 5000.0 + tolerance
    for blocks, label, ids in (
        (True, "block", problem.protected_block_ids),
        (False, "native", problem.protected_native_ids),
    ):
        limit = eligible.size // 16 if blocks else eligible.size
        targets = _ids(ids, f"protected {label}", limit)
        for start in range(0, len(targets), _CHUNK):
            batch = targets[start : start + _CHUNK]
            covered = _covered(tree, points, *_centres(batch, blocks), radius)
            if not covered.all():
                first = batch[np.flatnonzero(~covered)[0]]
                raise ValueError(f"Missed protected {label} centre {first} at 5 km")

    return {
        "protected_blocks": len(problem.protected_block_ids),
        "protected_native": len(problem.protected_native_ids),
        "missed_blocks": 0,
        "missed_native": 0,
        "selected": len(selected),
        "selected_gap_helpers": int(helpers.sum()),
    }
