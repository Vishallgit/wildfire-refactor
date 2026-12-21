"""Build the WGS84 block-centre graphs without a regional archive."""

import numpy as np
from scipy.sparse import csr_matrix

from geodesic import geodesic_distance_m


def graph(ids, month, positions=None):
    # Regional selectors read only the 5, 8, 10, 12 and 15 km thresholds.
    # Bands 1 and 2 refer to self and immediate neighbours.
    ids = np.asarray(ids, dtype=np.int64)
    selected = np.arange(len(ids)) if positions is None else np.asarray(positions)
    lookup = np.full(1700 * 2250, -1, np.int32)
    lookup[ids] = np.arange(len(ids))
    dy, dx = np.mgrid[-8:9, -11:12].reshape(2, -1)
    offsets = dy * 2250 + dx
    rows, cols = np.divmod(ids[selected], 2250)
    radii = (
        np.array([0, 2.5, 5, 8, 10, 12, 15]) if month == 4 else np.array([10])
    ) * 1000.0 + 1e-6
    row_parts, col_parts, kinds = [], [], []
    # All neighbours at the same grid offset and latitude share their distance.
    for row in np.unique(rows):
        lat = -44 + (int(row) * 4 + 1.5) * 0.005
        metres = geodesic_distance_m(lat, 0.0, lat + 0.02 * dy, 0.02 * dx)
        near = metres <= radii[-1]
        band = 1 + np.searchsorted(radii, metres[near])
        indices = np.flatnonzero(rows == row)
        candidate = ids[selected[indices], None] + offsets[near]
        col = cols[indices, None] + dx[near]
        inside = (
            (candidate >= 0) & (candidate < len(lookup)) & (col >= 0) & (col < 2250)
        )
        target = lookup[np.clip(candidate, 0, len(lookup) - 1)]
        ii, jj = np.nonzero(inside & (target >= 0))
        row_parts.append(indices[ii])
        col_parts.append(target[ii, jj])
        kinds.append(band[jj].astype(np.uint8 if month == 4 else np.int16))
    return csr_matrix(
        (np.concatenate(kinds), (np.concatenate(row_parts), np.concatenate(col_parts))),
        shape=(len(selected), len(ids)),
    )


def pool_distances(ids):
    lon = 110 + 0.005 * (4 * (ids % 2250) + 1.5)
    lat = -44 + 0.005 * (4 * (ids // 2250) + 1.5)
    return np.array([geodesic_distance_m(y, x, lat, lon) for x, y in zip(lon, lat)])
