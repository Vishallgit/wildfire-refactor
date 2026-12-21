"""September coverage, risk and boundary policies in the released region order."""

import math
from decimal import Decimal
from heapq import heapify, heappop, heappush

import numpy as np
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from . import neighbours as ref
from .common import booster, need
from .features import september


@njit
def greedy(ptr, indices, exact, weights, scale, limit):
    covered = np.zeros(len(weights), np.bool_)
    gains = np.zeros(limit, np.int64)
    heap = [(np.int64(0), np.int64(-1))]
    heap.pop()
    for i in range(len(exact)):
        gain = exact[i]
        if scale:
            for a in range(ptr[i], ptr[i + 1]):
                gain += scale * weights[indices[a]]
        heap.append((-gain, np.int64(i)))
    heapify(heap)
    picked = np.empty(limit, np.int32)
    for t in range(limit):
        while True:
            neg, i = heappop(heap)
            gain = exact[i]
            if scale:
                for a in range(ptr[i], ptr[i + 1]):
                    j = indices[a]
                    if not covered[j]:
                        gain += scale * weights[j]
            if gain == -neg:
                picked[t] = i
                gains[t] = gain
                for a in range(ptr[i], ptr[i + 1]):
                    covered[indices[a]] = True
                break
            heappush(heap, (-gain, i))
    return (picked, gains)


def weights(d, p, boundary_weight):
    n = len(d["ids"])
    mass = np.full(len(d["fixed"]), np.mean(p))
    mass[n:] *= boundary_weight
    mass[:n] = p
    mass[d["fixed"]] = 0.0
    return (np.rint(100000 * p[d["pool"]]).astype(np.int64), np.rint(1000 * mass).astype(np.int64))


def ranked(d, p, cutoff, tie):
    pool = d["pool"]
    if len(pool) < 50:
        return np.arange(len(pool), dtype=int)
    high = np.rint(p * 1000000) >= cutoff
    own = high[pool]
    cap_n = d["limit"]
    exact_goal = (4 * int(own.sum()) + 4) // 5
    g = d["graph"][:, : len(p)]
    covered = d["fixed"][: len(p)].copy()
    near_goal = (9 * int((high & (covered | (g.getnnz(axis=0) > 0))).sum()) + 9) // 10
    target = high & ~covered
    active = g[:, target].astype(np.int64)
    left = active.T.tocsr()
    gain = active.getnnz(axis=1).astype(np.int64)
    covered = np.zeros(active.shape[1], bool)
    near = int(high.sum() - target.sum())
    available = np.ones(len(pool), bool)
    tie_score = np.rint(p[pool] * 1000000).astype(np.int64) if tie else np.zeros(len(pool), np.int64)
    exact = 0
    out = []
    while len(out) < cap_n and (exact < exact_goal or near < near_goal):
        allowed = available & own if exact < exact_goal else available
        score = gain * 1000001 + tie_score
        i = int(np.argmax(np.where(allowed, score, -1)))
        if not allowed[i] or (exact >= exact_goal and gain[i] == 0):
            break
        out.append(i)
        available[i] = False
        exact += int(own[i])
        near += gain[i]
        js = active.indices[active.indptr[i] : active.indptr[i + 1]]
        for j in js[~covered[js]]:
            gain[left.indices[left.indptr[j] : left.indptr[j + 1]]] -= 1
        covered[js] = True
    return np.asarray(out, dtype=int)


def select_order(d, p, rule):
    seq = ranked(d, p, rule["budget_ticks"], rule["risk_tie"])
    pool = d["pool"]
    keep = len(seq)
    remaining = d["limit"] - keep
    if remaining:
        available = np.ones(len(pool), bool)
        available[seq] = False
        idx = np.flatnonzero(available)
        tail = idx[np.argsort(-p[pool[idx]], kind="stable")[:remaining]]
        seq = np.r_[seq, tail]
    return (seq, keep)


def joint(d, p, rule, border):
    _y, pool = (d["year"], d["pool"])
    limit = d["limit"]
    if len(pool) < 50:
        return (np.arange(len(pool)), len(pool))
    high = np.rint(p * 1000000) >= rule["budget_ticks"]
    exact = high[pool]
    graph = d["graph"]
    n = len(p)
    have = d["fixed"][:n]
    active = high & ~have & (graph.getnnz(axis=0)[:n] > 0)
    need_e = (4 * int(exact.sum()) + 4) // 5
    fixed = int((high & have).sum())
    need_d = max(0, (9 * (int(active.sum()) + fixed) + 9) // 10 - fixed)
    cover = graph[:, np.flatnonzero(active)].astype(float)
    outer = graph[:, border].astype(float)
    useful = np.flatnonzero(exact | (cover.getnnz(axis=1) > 0) | (outer.getnnz(axis=1) > 0))
    u, t = (len(useful), cover.shape[1])
    selected = np.array([], dtype=int)
    if need_e or need_d or len(border):
        mat = vstack(
            [
                hstack([cover[useful].T, -eye(t)]),
                csr_matrix(np.r_[exact[useful].astype(float), np.zeros(t)]),
                csr_matrix(np.r_[np.zeros(u), np.ones(t)]),
                hstack([outer[useful].T, csr_matrix((len(border), t))]),
            ],
            format="csr",
        )
        target = np.r_[np.zeros(t), need_e, need_d, np.ones(len(border))]
        cost = np.r_[
            np.full(u, float((u + 1) * (t + 1))) + (useful + 1) / len(pool), np.full(t, -float(u + 1))
        ]
        res = milp(
            cost,
            integrality=np.r_[np.ones(u), np.zeros(t)],
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(mat, target, np.inf),
            options={"mip_rel_gap": 0.0},
        )
        assert res.success, res.message
        selected = useful[res.x[:u] > 0.5]
        assert exact[selected].sum() >= need_e
        assert (cover[selected].getnnz(axis=0) > 0).sum() >= need_d
        assert (outer[selected].getnnz(axis=0) > 0).all()
    if len(selected) > limit:
        selected = selected[
            np.lexsort(
                (selected, -p[pool[selected]], -(outer[selected].getnnz(axis=1) > 0).astype(int))
            )[:limit]
        ]
    rest = np.ones(len(pool), dtype=bool)
    rest[selected] = False
    tail = np.flatnonzero(rest)
    tail = tail[np.argsort(-p[pool[tail]], kind="stable")[: limit - len(selected)]]
    return (np.r_[selected, tail].astype(int), len(selected))


def boundary_graph(d, domain):
    ids, xyz = domain
    a = ref.centres(d["ids"][d["pool"]])
    tree = cKDTree(ref.earth_xyz(*a))
    close = ids[tree.query(xyz, distance_upper_bound=15000.001)[0] < 15000.001]
    b = ref.centres(close)
    mat = tree.sparse_distance_matrix(cKDTree(ref.earth_xyz(*b)), 15000.001, output_type="coo_matrix")
    dist = ref.geo.geodesic_distance_m(a[0][mat.row], a[1][mat.row], b[0][mat.col], b[1][mat.col])
    fixed = ref.distance_hits(close, d["neighbors"], radii=(10, 15))
    graphs = {}
    for k in (10, 15):
        use = (dist <= 1000 * k + 1e-06) & ~fixed[k][mat.col]
        graphs[k] = csr_matrix(
            (np.ones(use.sum(), dtype=np.int32), (mat.row[use], mat.col[use])), shape=mat.shape
        )
    return graphs


def feature(d, key):
    return d["X"][:, d["names"].tolist().index(key)].astype(float)


def percentile(v):
    ok = np.isfinite(v)
    out = np.full(len(v), 0.5)
    if ok.any():
        out[ok] = rankdata(v[ok]) / (ok.sum() + 1)
    return out


def boundary_order(graph, eligible, limit):
    uncovered = np.ones(graph.shape[1], dtype=np.int32)
    out = []
    for _ in range(limit):
        gain = graph @ uncovered
        gain[~eligible] = 0
        i = int(np.argmax(gain))
        if not gain[i]:
            break
        out.append(i)
        uncovered[graph.indices[graph.indptr[i] : graph.indptr[i + 1]]] = 0
    return np.array(out, dtype=np.int32)


def signals(d):
    j = d["pool"]
    result = {}
    for key in (
        "precipitation_quarter_change",
        "tmax_jun",
        "precipitation_jun",
        "awra_s0_jun",
        "kndvi_quarter_change",
    ):
        sign = 1 if key in ("tmax_jun", "kndvi_quarter_change") else -1
        result[key] = percentile(sign * feature(d, key)[j])
    return result


def masks(scores, local, floor, tests):
    return (local >= floor) & np.logical_and.reduce([scores[v] >= q for v, q in tests])


def forecast_data(d, domain):
    return (signals(d), feature(d, "local_rank")[d["pool"]], boundary_graph(d, domain))


def rank(prepared, limit, params):
    scores, local, graphs = prepared
    valid = masks(scores, local, params["local"], params["screens"])
    return boundary_order(graphs[params["km"]], valid, limit)


def estimated_hits(d, scores, order, ticks):
    pool = d["pool"]
    if len(pool) < 50:
        return len(pool)
    high = np.rint(scores * 1000000) >= ticks
    n = len(scores)
    exact = np.r_[0, high[pool[order]].cumsum()]
    necessary_exact = (4 * int(high[pool].sum()) + 4) // 5
    fixed = d["fixed"][:n]
    accessible = fixed | (d["graph"].getnnz(axis=0)[:n] > 0)
    necessary_near = (9 * int((high & accessible).sum()) + 9) // 10
    first = np.full(n, len(order) + 1)
    first[fixed] = 0
    steps, locations = d["graph"][order, :n].nonzero()
    np.minimum.at(first, locations, steps + 1)
    near = np.bincount(first[high], minlength=len(order) + 2).cumsum()[:-1]
    return min(
        len(order), int(max(exact.searchsorted(necessary_exact), near.searchsorted(necessary_near)))
    )


def count_for_rule(d, scores, order, gains, rule):
    pool = d["pool"]
    n = len(pool)
    if n < 50:
        return n
    limit = d["limit"]
    mode, ticks = rule["budget_mode"], rule["budget_ticks"]
    if mode == "estimated_hits":
        return estimated_hits(d, scores, order, ticks)
    if mode == "marginal_gain":
        return int(np.count_nonzero(gains >= ticks))
    if mode == "risk_share_500000":
        supported = int(np.count_nonzero(np.rint(1_000_000 * scores[pool]) >= 500000))
        return min(limit, (ticks * supported + 9999) // 10000)
    mass = float(scores[pool].sum())
    scale = {"pool": n, "risk_mass": mass, "risk_mass_min32": mass, "annual_cap": limit}[mode]
    return min(limit, max(32 if mode == "risk_mass_min32" else 0, math.floor(ticks * scale / 10000)))


def boundary(d, centers, cached, rule, original_count):
    """Project neighbouring risk using the same tree prefix as region 23."""
    outside = centers[len(d["ids"]) :]
    hot = []
    for j in (9, 10, 11, 21):
        m = cached[j]
        where = np.isin(m["ids"], outside)
        score = booster(9, j, "risk_2025").predict(
            m["X"][where], num_iteration=rule["border_trees"], raw_score=True, num_threads=2
        )
        hot.extend(m["ids"][where][score >= rule["border_margin"]])
    seen = d["graph"][:original_count, len(d["ids"]) :].getnnz(axis=0) > 0
    return len(d["ids"]) + np.flatnonzero(seen & ~d["fixed"][len(d["ids"]) :] & np.isin(outside, hot))


def choose(doc, year, rankings, master, pct, other, cached, *, matrix=None):
    r = doc["region"]
    rule = doc["parameters"]
    a = rankings[r]
    top = a.candidates
    n = len(top)
    if r in (17, 25):
        need(n < rule["threshold"], f"September region {r} has no policy for {n} candidates")
        return top
    if r in (5, 26, 27, 28):
        return top if n < 50 else top[:0]
    if r == 19 and pct == 100:
        return top
    if matrix is None:
        matrix = september(r, year, a, master, doc)
    pool = a.order[:n]
    np.testing.assert_array_equal(matrix["ids"], a.ids)
    np.testing.assert_array_equal(matrix["pool"], pool)
    if r in (9, 10, 11, 21):
        cached[r] = matrix
    if n < 50 and r >= 6:
        return top

    limit = n if n < 50 else n * int(Decimal(str(pct)) * 100) // 10000
    others = [b.ids for i, b in rankings.items() if i != r]
    d = dict(matrix, year=year, neighbors=other, limit=limit)
    if r == 24:
        outside = np.concatenate(others)
        domain = outside, ref.earth_xyz(*ref.centres(outside))
        ix = rank(forecast_data(d, domain), limit, rule)
        return top[ix[: rule["limit"]]]
    centers, links = ref.footprint(a.ids, others)
    d.update(graph=links[pool], fixed=ref.distance_hits(centers, other)[10])
    scores = booster(9, r, "risk_2025").predict(
        d["X"], num_iteration=rule["trees"], num_threads=4, raw_score=r >= 12
    )
    if r >= 12:
        scores = 1.0 / (1.0 + np.exp(-np.clip(scores / 2.0, -60, 60)))
    if r == 23:
        border = boundary(d, centers, cached, rule, len(a.original))
        order, count = joint(d, scores, rule, border)
    elif rule["budget_mode"] == "exact_first":
        order, count = select_order(d, scores, rule)
    else:
        exact, mass = weights(d, scores, rule.get("boundary_weight", 1))
        g = d["graph"]
        order, gains = greedy(g.indptr, g.indices, exact, mass, rule["coverage_weight"], limit)
        count = count_for_rule(d, scores, order, gains, rule)
    need(count <= limit, f"Invalid September cap in region {r}")
    return top[order[:count]]
