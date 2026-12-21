"""Canonical native cells and region-specific fragments of the Australian 4×4 grid."""

import numpy as np


def coordinates(shape=(6800, 9000)):
    """Return native centre coordinates in increasing south-to-north, west-to-east order."""
    rows, cols = shape
    lat = np.round(-44.0 + 0.005 * np.arange(rows, dtype=np.float64), 3)
    lon = np.round(110.0 + 0.005 * np.arange(cols, dtype=np.float64), 3)
    return lat, lon


def cell_area(lat):
    """WGS84 surface area in km² bounded by meridians and parallels 0.005° apart."""
    a = 6378.137
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    e = np.sqrt(e2)
    phi = np.deg2rad(np.asarray(lat, dtype=np.float64))
    step = np.deg2rad(0.005)
    lo, hi = np.sin(phi - step / 2), np.sin(phi + step / 2)
    # Integrate (1 - e²u²)^-2 with u = sin(latitude). Difference the two
    # endpoint terms analytically to retain precision across a narrow cell.
    du = 2.0 * np.cos(phi) * np.sin(step / 2)
    rational = du * (1.0 + e2 * hi * lo) / ((1.0 - e2 * hi**2) * (1.0 - e2 * lo**2))
    hyperbolic = np.arctanh(e * du / (1.0 - e2 * hi * lo)) / e
    return a**2 * (1.0 - e2) * step * (rational + hyperbolic) / 2.0


def block_slots(ids, width=9000):
    """Map zero-based native IDs to global block IDs and row-major slots 0–15."""
    if not isinstance(width, (int, np.integer)) or width <= 0 or width % 4:
        raise ValueError("Grid width must be a positive multiple of four")
    ids = np.asarray(ids)
    if ids.size and ids.dtype.kind not in "iu":
        raise ValueError("Native cell IDs must be integers")
    ids = ids.astype(np.int64, copy=False)
    if np.any(ids < 0):
        raise ValueError("Exclude padding before mapping native cell IDs")
    row, col = np.divmod(ids, int(width))
    return (row // 4) * (int(width) // 4) + col // 4, (row % 4) * 4 + col % 4


def _block_owners(owner, count):
    """Store one bit per region per block. Zero denotes an excluded cell."""
    h, w = owner.shape
    words = np.zeros(((count + 63) // 64, h // 4, w // 4), dtype=np.uint64)
    occupied = np.zeros((h // 4, w // 4), dtype=bool)
    shared = np.zeros_like(occupied)
    for group, word in enumerate(words):
        first = 64 * group + 1
        size = min(64, count - first + 1)
        codes = np.zeros(256, dtype=np.uint64)
        codes[first:first + size] = np.uint64(1) << np.arange(size, dtype=np.uint64)
        for dy in range(4):
            for dx in range(4):
                word |= codes[owner[dy::4, dx::4]]
        if int(np.bitwise_or.reduce(word, axis=None)) != (1 << size) - 1:
            raise ValueError("Positive owner indices must be contiguous from 1")
        # A second bit within one word, or owners in two different words.
        shared |= (word & (word - np.uint64(1))) != 0
        shared |= occupied & (word != 0)
        occupied |= word != 0
    return words, shared


def _fragments(index, blocks, labels, shared, areas, prefix):
    block_rows, block_cols = shared.shape
    row, col = np.divmod(blocks, block_cols)
    mask = labels[row, col].reshape(-1, 16) == index
    slots = np.arange(16, dtype=np.int64)
    width = block_cols * 4
    ids = (4 * (row * width + col))[:, None] + ((slots // 4) * width + slots % 4)
    ids[~mask] = -1
    area = np.zeros(blocks.size, dtype=np.float64)
    for dy in range(4):
        strip = areas[4 * row + dy]
        for slot in range(4 * dy, 4 * dy + 4):
            np.add(area, strip, out=area, where=mask[:, slot])

    stem = f"{prefix}:R{index:02d}"
    suffix_size = len(f":r{block_rows - 1:04d}:c{block_cols - 1:04d}")
    names = np.fromiter(
        (f"{stem}:r{r:04d}:c{c:04d}" for r, c in zip(row, col)),
        dtype=f"U{len(stem) + suffix_size}", count=blocks.size,
    )
    return {
        "global_block_id": blocks,
        "native_cell_ids": ids,
        "member_mask": mask,
        "member_count": mask.sum(axis=1, dtype=np.uint8),
        "effective_area_km2": area,
        "shared_global_block": shared[row, col],
        "fragment_id": names,
    }


def regions(owner, latitude, prefix):
    """Yield (region number, fragment arrays) in region then global block order."""
    owner = np.asarray(owner)
    if owner.ndim != 2 or owner.dtype != np.uint8:
        raise ValueError("Expected a two-dimensional uint8 owner array")
    h, w = owner.shape
    if min(h, w) == 0 or h % 4 or w % 4:
        raise ValueError("Both native grid dimensions must be positive multiples of four")
    latitude = np.asarray(latitude, dtype=np.float64)
    if latitude.shape != (h,) or not np.isfinite(latitude).all():
        raise ValueError("Supply one finite latitude per native row")
    areas = cell_area(latitude)
    count = int(owner.max())
    words, shared = _block_owners(owner, count)
    # Transpose the view so both local axes precede flattening into 16 slots.
    labels = owner.reshape(h // 4, 4, w // 4, 4).transpose(0, 2, 1, 3)
    for index in range(1, count + 1):
        group, bit = divmod(index - 1, 64)
        blocks = np.flatnonzero(words[group] & np.uint64(1 << bit)).astype(np.int64, copy=False)
        arrays = _fragments(index, blocks, labels, shared, areas, prefix)
        # Both December subregions retain R10 in their production fragment IDs.
        # The distinct prefixes identify each side of a shared physical block.
        if count == 40 and prefix.startswith("December_final_model:") and index in (10, 40):
            part = "OUTER" if index == 10 else "MIDDLE"
            stem = f"R10_SPLIT_{part}:R10:"
            arrays["fragment_id"] = np.fromiter(
                (f"{stem}{b}" for b in blocks), dtype=f"U{len(stem) + 7}", count=blocks.size)
        yield index, arrays
