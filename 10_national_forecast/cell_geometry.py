"""Build the two discrete WGS84 coverage targets and the allowed Step 10D pool."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from pyproj import Geod

GRID = (6800, 9000)
STEP = {"block": 4, "native": 1}
RADIUS = 5000.0


@dataclass(frozen=True)
class CoverProblem:
    original_alert_ids: np.ndarray
    original_native_candidates: np.ndarray
    protected_block_ids: np.ndarray
    protected_native_ids: np.ndarray
    candidate_native_ids: np.ndarray
    additional_native_ids: np.ndarray
    unreachable_original_block_ids: np.ndarray
    unreachable_original_native_ids: np.ndarray


def centres(ids, kind):
    """Longitudes and latitudes of cell or block centres in national ID order."""
    if kind not in STEP:
        raise ValueError("Expected block or native coordinates")
    stride = STEP[kind]
    row, col = np.divmod(np.asarray(ids, dtype=np.int64), GRID[1] // stride)
    offset = (stride - 1) / 2
    return 110 + (col * stride + offset) * 0.005, -44 + (row * stride + offset) * 0.005


@lru_cache(maxsize=3)
def _profiles(source, target):
    """Tabulate the east half of each 5 km disk by row, nearest rows first.

    On WGS84 a common longitude shift does not change distance. Every centre
    in a row therefore shares these intervals. Across the whole grid a native
    row spans over 550 m north to south and a column over 400 m east to west.
    The extra offsets below are outside the disk even at the southern edge.
    """
    src, dst = STEP[source], STEP[target]
    middle = (src - dst) / (2 * dst)
    rows = np.arange(GRID[0] // src)
    lat = -44 + 0.005 * (rows * src + (src - 1) / 2)
    dx = (np.arange(15 // dst + 1) + np.ceil(middle) - middle) * dst * 0.005
    lon = np.tile(dx, len(lat))
    zero = np.zeros_like(lon)
    origin = np.repeat(lat, len(dx))
    geod = Geod(ellps="WGS84")
    offsets = range(-(11 // dst), 11 // dst + src // dst)
    result = []
    for dy in sorted(offsets, key=lambda x: abs(x - middle)):
        _, _, metres = geod.inv(zero, origin, lon, origin + (dy - middle) * dst * 0.005)
        metres = metres.reshape(len(lat), -1)
        # Store both published cutoffs in the same pass over the geodesics.
        widths = {tol: (metres <= RADIUS + tol).sum(axis=1) for tol in (0.0, 1e-6)}
        if widths[1e-6].any():
            result.append((dy, widths))
    return result


def _intervals(ids, source, target, dy, widths):
    """Half-open flattened target intervals clipped independently on each row."""
    src, dst = STEP[source], STEP[target]
    row, col = np.divmod(ids, GRID[1] // src)
    ratio = src // dst
    height, width = GRID[0] // dst, GRID[1] // dst
    n = widths[row]
    y = row * ratio + dy
    x = col * ratio + ratio // 2
    first = np.maximum(x - n + ratio % 2, 0)
    stop = np.minimum(x + n, width)
    valid = (y >= 0) & (y < height) & (n > 0)
    return np.where(valid, y * width + first, 0), np.where(valid, y * width + stop, 0)


def _covered(ids, source, target, tolerance):
    """Union of all centre disks, without a dense pairwise distance matrix."""
    stride = STEP[target]
    width = GRID[1] // stride
    covered = np.zeros((GRID[0] // stride) * width, dtype=bool)
    for dy, profile in _profiles(source, target):
        widths = profile[tolerance]
        start, stop = _intervals(ids, source, target, dy, widths)
        # A disk spans at most 2 * max(widths) columns across this row.
        x = np.arange(2 * widths.max())
        indices = start[:, None] + x
        covered[indices[indices < stop[:, None]]] = True
    return np.flatnonzero(covered)


def _gaps(targets, kind, base, tolerance):
    """Keep only centres that no candidate in the entire base pool can reach."""
    search = np.append(base, GRID[0] * GRID[1])
    chunks = []
    # Bound temporary interval arrays for the multi-million-centre issues.
    for i in range(0, len(targets), 65536):
        gaps = targets[i : i + 65536]
        for dy, profile in _profiles(kind, "native"):
            if not len(gaps):
                break
            first, stop = _intervals(gaps, kind, "native", dy, profile[tolerance])
            gaps = gaps[search[np.searchsorted(search, first)] >= stop]
        chunks.append(gaps)
    return np.concatenate(chunks) if chunks else targets


def _members(block_ids):
    row, col = np.divmod(block_ids, GRID[1] // 4)
    slot = np.arange(16)
    return (row * GRID[1] * 4 + col * 4)[:, None] + (slot // 4 * GRID[1] + slot % 4)


def build_problem(block_ids, eligible, tolerance):
    """Expand Step 10C alerts and add land candidates only for uncovered targets."""
    ids = np.asarray(block_ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= GRID[0] * GRID[1] // 16)
        or np.any(ids[1:] <= ids[:-1])
    ):
        raise ValueError("Expected sorted, unique Step 10C block IDs")
    if eligible.shape != GRID or eligible.dtype != np.bool_:
        raise ValueError("Expected a boolean eligible cell grid")
    if tolerance not in (0.0, 1e-6):
        raise ValueError("Expected the released distance tolerance in metres")
    ids = ids.astype(np.int64, copy=False)
    land = eligible.ravel()
    members = _members(ids)
    valid = land[members]
    if not valid.any(axis=1).all():
        raise ValueError("A retained alert block has no eligible member")
    base = np.sort(members[valid])
    if not len(ids):
        return CoverProblem(ids, base, ids, base, base, base, ids, base)

    blocks = _covered(ids, "block", "block", tolerance)
    blocks = blocks[land[_members(blocks)].any(axis=1)]
    native = _covered(ids, "block", "native", tolerance)
    native = native[land[native]]
    missing_blocks = _gaps(blocks, "block", base, tolerance)
    missing_native = _gaps(native, "native", base, tolerance)
    helpers = np.empty(0, dtype=np.int64)
    for gaps, kind in [(missing_blocks, "block"), (missing_native, "native")]:
        if len(gaps):
            near = _covered(gaps, kind, "native", tolerance)
            helpers = np.union1d(helpers, near[land[near]])
    return CoverProblem(
        ids,
        base,
        blocks,
        native,
        np.union1d(base, helpers),
        helpers,
        missing_blocks,
        missing_native,
    )
