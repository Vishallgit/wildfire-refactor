"""Apply the October V3–V6 historical amendments after the V2 national quota."""

from hashlib import sha256

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from portable.autumn import neighbours as geo
from selection import block_ids


R3 = {
    # smoothing km, component score, percent removed, restoration slots
    2021: (0, "-r-t-b", 40, 50),
    2022: (50, "-r+b+p", 50, 100),
    2024: (50, "+c-m-p", 40, 50),
}
R4 = {
    # smoothing km, block score, source, percent retained
    2021: (80, "-p-r+t", "survivors", 40),
    2022: (40, "-j-j-d-i", "survivors", 54),
    2023: (90, "+r-u+t+i", "policy", 31),
    2024: (0, "-h+u+j", "survivors", 38),
    2025: (80, "+c+c+l+e", "survivors", 38),
}
R4_RESTORE = {2024: ("+f+l", 10), 2025: ("+k-h", 40)}
R3_FIELDS = dict(
    k="kndvi_may_jul",
    d="awra_s0_quarter_change",
    s="awra_s0_may_jul",
    f="tsf_jul",
    e="environmental_risk",
    o="oct_history",
    r="precipitation_may_jul",
    t="tmax_may_jul",
    b="awra_ss_quarter_change",
    p="last_season",
    c="kndvi_quarter_change",
)
R4_FIELDS = dict(
    p="precipitation_may_jul",
    r="precipitation_quarter_change",
    t="tmax_may_jul",
    h="tmax_quarter_change",
    u="awra_ss_quarter_change",
    d="awra_ss_may_jul",
    k="kndvi_may_jul",
    c="kndvi_quarter_change",
    f="tsf_jul",
    l="last_season",
    j="recent_fire",
    e="environmental_risk",
    i="ignitions_may_jul",
)


def _fields(matrix, u, region):
    """10 km means across all modelled blocks, including the centre."""
    ids = block_ids(matrix["ids"])
    names = np.asarray(matrix["names"])
    X = np.asarray(matrix["X"])
    if (
        names.ndim != 1
        or names.dtype.kind != "U"
        or len(np.unique(names)) != len(names)
        or X.shape != (len(ids), len(names))
        or X.dtype.kind != "f"
        or np.isinf(X).any()
        or not np.isin(u, ids).all()
    ):
        raise ValueError(
            f"Invalid October predictor matrix or missing region {region} IDs"
        )
    names = names.tolist()
    fields = R3_FIELDS if region == 3 else R4_FIELDS
    indexes = [names.index(name) for name in fields.values()]
    if region == 3:
        logit = names.index("spatial_logit")
    order = np.argsort(ids)
    rows = order[np.searchsorted(ids[order], u)]
    if not len(u):
        return {}
    graph = geo.geometry(ids)[rows]
    values = graph @ np.nan_to_num(X[:, indexes].astype(float))
    values /= np.diff(graph.indptr)[:, None]
    out = dict(zip(fields, values.T, strict=True))
    if region == 3:
        out["d"] = -out["d"]
        out["m"] = X[rows, logit].astype(float)
        if not np.isfinite(out["m"]).all():
            raise ValueError("Nonfinite spatial score in October region 3")
    return out


def _adjacency(u, tolerance):
    """Undirected WGS84 edges, excluding the centre itself."""
    lat, lon = geo.centres(u)
    tree = cKDTree(geo.earth_xyz(lat, lon))
    a, b = tree.query_pairs(5000.001, output_type="ndarray").T
    dist = geo.geo.geodesic_distance_m(lat[a], lon[a], lat[b], lon[b])

    def graph(radius):
        inside = dist <= radius + tolerance
        i = np.concatenate((a[inside], b[inside]))
        j = np.concatenate((b[inside], a[inside]))
        return csr_matrix((np.ones(len(i), np.int32), (i, j)), shape=(len(u), len(u)))

    return graph(3200), graph(5000)


def _ranks(u, fields, km=0):
    """Average tied ranks across the entire exclusive union for this region."""
    values = np.column_stack(list(fields.values()))
    if km:
        # The wider landscape windows use ECEF chord distance, including self.
        points = geo.earth_xyz(*geo.centres(u))
        tree = cKDTree(points)
        out = np.empty_like(values)
        for start in range(0, len(u), 500):
            sl = slice(start, start + 500)
            graph = (
                cKDTree(points[sl])
                .sparse_distance_matrix(tree, km * 1000, output_type="coo_matrix")
                .tocsr()
            )
            graph.data[:] = 1
            out[sl] = (graph @ values) / np.diff(graph.indptr)[:, None]
        values = out
    return {
        key: (rankdata(x) - 0.5) / len(u)
        for key, x in zip(fields, values.T, strict=True)
    }


def _terms(key):
    return [
        (1 if sign == "+" else -1, field)
        for sign, field in zip(key[::2], key[1::2], strict=True)
    ]


def _top(ids, active, score, count):
    ix = np.flatnonzero(active)
    chosen = np.zeros(len(ids), bool)
    order = np.lexsort((ids[ix], -score[ix]))
    chosen[ix[order[:count]]] = True
    return chosen


def _prune(year, u, z, x, ranks, at5):
    def bottom(mask, score, pct):
        return _top(-u, mask, -score, int(mask.sum()) * pct // 100)

    if year == 2021:
        sparse = z & (at5 @ z <= 2)
        first = bottom(z, ranks["d"], 10)
        second = bottom(sparse, ranks["k"] + ranks["d"], 40)
    elif year == 2022:
        first = bottom(z, ranks["k"] + ranks["f"], 25) & (x["d"] < 0.5)
        second = bottom(z, ranks["s"], 10) & (x["d"] < 0.4)
    else:
        first = bottom(z, ranks["k"] + ranks["f"], 35) & (x["k"] < 0.08)
        second = bottom(z, ranks["s"], 5) & (x["d"] < 0.5)
    return z & ~(first | second)


def _components(year, u, z, x, ranks, adjacent, at5):
    """R03 V5 adds supported blocks, then removes unprotected small components."""
    km, key, pct, count = R3[year]
    eligible = ~z
    if year == 2024:
        eligible &= adjacent @ z > 0
    score = ranks["d"] if year == 2022 else ranks["e"] + ranks["o"]
    plus = _top(u, eligible, score - ranks["r"], count)
    plus &= adjacent @ (z | plus) > 0

    ix = np.flatnonzero(z)
    n, groups = connected_components(at5[ix][:, ix], directed=False)
    sizes = np.bincount(groups, minlength=n)
    protected = np.zeros(n, bool)
    protected[groups[(at5 @ plus)[ix] > 0]] = True
    minimum = np.full(n, u.max() + 1, dtype=np.int64)
    np.minimum.at(minimum, groups, u[ix])
    ranks = _ranks(u, x, km) if km else ranks
    score = sum(
        sign * np.bincount(groups, weights=ranks[name][ix], minlength=n) / sizes
        for sign, name in _terms(key)
    )
    small = (sizes <= 10) & ~protected
    drop = _top(-minimum, small, -score, int(small.sum()) * pct // 100)
    result = z | plus
    result[ix[drop[groups]]] = False
    if np.any((adjacent @ result)[plus] == 0):
        raise ValueError("An October region 3 restoration lost its required neighbour")
    return result


def _region4(year, u, z, x, original, policy):
    def score(km, key):
        ranks = _ranks(u, x, km)
        return sum(sign * ranks[name] for sign, name in _terms(key))

    km, key, source, pct = R4[year]
    active = policy if source == "policy" else z
    keep = _top(u, active, score(km, key), int(active.sum()) * pct // 100)
    if year in R4_RESTORE:
        key, slots = R4_RESTORE[year]
        core = _top(u, original & ~keep, score(0, key), slots)
        adjacent, _ = _adjacency(u, 1e-6)
        keep |= core & (adjacent @ (keep | core) >= 1)
    return keep


def _digest(ids):
    return sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def adjust(year, filtered_ids, branches, matrices):
    """Return pre-land IDs and a JSON-ready record. Later issues stop at V2."""
    ids = np.sort(block_ids(filtered_ids))
    receipt = {"year": year, "before": len(ids), "stages": []}
    if year < 2021:
        raise ValueError("No October policy before 2021")
    if year > 2025:
        receipt.update(after=len(ids), historical=False)
        return ids, receipt
    if branches and set(branches) == {str(r) for r in range(1, 29)}:
        branches = {int(r): pair for r, pair in branches.items()}
    if not branches or set(branches) != set(range(1, 29)):
        raise ValueError("October adjustments need all 28 regional source pairs")
    if not matrices or not {3, 4}.issubset(matrices):
        raise ValueError("October adjustments need the Step 9 region 3 and 4 matrices")
    sources = {}
    for region, (original, policy) in branches.items():
        sources[region] = np.union1d(block_ids(original), block_ids(policy))
    if not np.isin(ids, np.concatenate(list(sources.values()))).all():
        raise ValueError("A national selection is outside the October union")

    def record(version, u, old, new):
        nonlocal ids
        removed, restored = u[old & ~new], u[new & ~old]
        ids = np.union1d(np.setdiff1d(ids, removed), restored)
        receipt["stages"].append(
            dict(
                version=version,
                exclusive_union=len(u),
                before=int(old.sum()),
                after=int(new.sum()),
                removed=len(removed),
                restored=len(restored),
                removed_sha256=_digest(removed),
                restored_sha256=_digest(restored),
                national_count=len(ids),
                national_sha256=_digest(ids),
            )
        )

    for region in [3, 4] if year in R3 else [4]:
        other = np.concatenate([v for r, v in sources.items() if r != region])
        u = np.setdiff1d(sources[region], other)
        z = np.isin(u, ids)
        x = _fields(matrices[region], u, region)
        if region == 3:
            if len(u):
                ranks = _ranks(u, x)
                adjacent, at5 = _adjacency(u, 0)
                close = _adjacency(u, 1e-6)[1] if year == 2021 else None
                pruned = _prune(year, u, z, x, ranks, close)
                result = _components(year, u, pruned, x, ranks, adjacent, at5)
            else:
                pruned = result = z
            record("v3" if year == 2021 else "v4", u, z, pruned)
            record("v5", u, pruned, result)
        else:
            original, policy = (np.isin(u, v) for v in branches[region])
            result = _region4(year, u, z, x, original, policy) if len(u) else z
            record("v6", u, z, result)
    receipt.update(after=len(ids), historical=True)
    return ids, receipt
