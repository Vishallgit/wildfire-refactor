"""Geodesic neighbour searches in national block order."""

import geodesic as geo
import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.spatial import cKDTree


def centres(ids):
    return (-44 + (ids // 2250 * 4 + 1.5) * 0.005, 110 + (ids % 2250 * 4 + 1.5) * 0.005)


def earth_xyz(lat, lon):
    phi, lam = (np.deg2rad(lat), np.deg2rad(lon))
    e2 = geo.WGS84_F * (2 - geo.WGS84_F)
    radius = geo.WGS84_A / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    return np.column_stack(
        (
            radius * np.cos(phi) * np.cos(lam),
            radius * np.cos(phi) * np.sin(lam),
            radius * (1 - e2) * np.sin(phi),
        )
    )


def distance_hits(observed, selected, radii=(10,)):
    result = {r: np.zeros(len(observed), bool) for r in radii}
    if not len(observed) or not len(selected):
        return result
    plat, plon = centres(np.unique(selected))
    olat, olon = centres(observed)
    tree = cKDTree(earth_xyz(plat, plon))
    for start in range(0, len(observed), 20000):
        end = min(start + 20000, len(observed))
        xyz = earth_xyz(olat[start:end], olon[start:end])
        chord, near = tree.query(xyz, workers=1)
        upper = geo.geodesic_distance_m(olat[start:end], olon[start:end], plat[near], plon[near])
        assert np.isfinite(upper).all()
        for r in radii:
            threshold = r * 1000 + 1e-06
            hit = upper <= threshold
            for local in np.flatnonzero(~hit & (chord <= threshold + 1e-07)):
                idx = np.asarray(tree.query_ball_point(xyz[local], threshold + 1e-07), dtype=int)
                metres = geo.geodesic_distance_m(
                    np.full(len(idx), olat[start + local]),
                    np.full(len(idx), olon[start + local]),
                    plat[idx],
                    plon[idx],
                )
                hit[local] = np.any(metres <= threshold)
            result[r][start:end] = hit
    return result


coords = centres
xyz = earth_xyz


def nearest_within_15km(observed, selected):
    """Chord-ball supersets followed by WGS84 surface distance, never pair counts."""
    distance = np.full(len(observed), np.inf)
    if not len(observed) or not len(selected):
        return distance
    plat, plon = coords(np.unique(selected))
    olat, olon = coords(observed)
    tree = cKDTree(xyz(plat, plon))
    for start in range(0, len(observed), 250):
        stop = min(start + 250, len(observed))
        candidates = tree.query_ball_point(
            xyz(olat[start:stop], olon[start:stop]), 15000.000001, workers=1
        )
        owner = np.repeat(np.arange(start, stop), [len(x) for x in candidates])
        if owner.size:
            ix = np.concatenate([np.asarray(x, dtype=np.int64) for x in candidates if len(x)])
            d = geo.geodesic_distance_m(olat[owner], olon[owner], plat[ix], plon[ix])
            np.minimum.at(distance, owner, d)
    return distance


def geometry(ids):
    lat, lon = coords(ids)
    xyz = earth_xyz(lat, lon)
    tree = cKDTree(xyz)
    parts = []
    for start in range(0, len(ids), 750):
        stop = min(start + 750, len(ids))
        edges = cKDTree(xyz[start:stop]).sparse_distance_matrix(
            tree, 10000.00001, output_type="coo_matrix"
        )
        a, b = (edges.row + start, edges.col)
        dy = ids[b] // 2250 - ids[a] // 2250
        dx = ids[b] % 2250 - ids[a] % 2250
        assert np.abs(dx).max() < 15 and np.abs(dy).max() < 15
        key = (ids[a] // 2250 * 32 + dy + 16) * 32 + dx + 16
        _, rep, rev = np.unique(key, return_index=True, return_inverse=True)
        dist = geo.geodesic_distance_m(lat[a[rep]], lon[a[rep]], lat[b[rep]], lon[b[rep]])
        ok = dist[rev] <= 10000.000001
        parts.append(
            csr_matrix(
                (np.ones(int(ok.sum()), bool), (edges.row[ok], b[ok])), shape=(stop - start, len(ids))
            )
        )
    return vstack(parts, format="csr")


def footprint(own, others):
    """Own regional centres first, then neighbouring fragments in regional order."""
    own_xyz = earth_xyz(*centres(own))
    tree = cKDTree(own_xyz)
    pieces = [own]
    for other in others:
        distance = tree.query(earth_xyz(*centres(other)), distance_upper_bound=10000.00002)[0]
        pieces.append(other[distance <= 10000.00001])
    centers = np.concatenate(pieces)
    clat, clon = centres(centers)
    ct = cKDTree(earth_xyz(clat, clon))
    lat, lon = centres(own)
    offsets = [0]
    indices = []
    for start in range(0, len(own), 2000):
        stop = min(start + 2000, len(own))
        graph = cKDTree(own_xyz[start:stop]).sparse_distance_matrix(
            ct, 10000.00001, output_type="coo_matrix"
        )
        i, j = (graph.row + start, graph.col)
        dy = centers[j] // 2250 - own[i] // 2250
        dx = centers[j] % 2250 - own[i] % 2250
        assert np.abs(dx).max() < 16 and np.abs(dy).max() < 16
        keys = (own[i] // 2250 * 32 + dy + 16) * 32 + dx + 16
        _, rep, rev = np.unique(keys, return_index=True, return_inverse=True)
        dist = geo.geodesic_distance_m(lat[i[rep]], lon[i[rep]], clat[j[rep]], clon[j[rep]])
        use = dist[rev] <= 10000.000001
        part = csr_matrix(
            (np.ones(use.sum(), dtype=np.uint8), (i[use] - start, j[use])),
            shape=(stop - start, len(centers)),
        )
        indices.append(part.indices)
        offsets.extend(offsets[-1] + part.indptr[1:])
    g = csr_matrix(
        (np.ones(offsets[-1], dtype=np.uint8), np.concatenate(indices), np.array(offsets)),
        shape=(len(own), len(centers)),
    )
    return centers, g
