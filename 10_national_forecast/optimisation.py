"""National coverage graph and local improvements for the 500 m forecasts."""

from time import monotonic

import highspy
import numpy as np
from cell_geometry import GRID, STEP, _profiles, centres
from numba import njit
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


@njit(cache=True)
def _links(targets, stride, offset, dy, widths, lookup, cursor, indices):
    """Count or fill CSR edges. Visiting targets in order sorts every row."""
    height, width = lookup.shape
    for i, target in enumerate(targets):
        r, col = divmod(target, width // stride)
        x = col * stride + stride // 2
        for k, delta in enumerate(dy):
            y = r * stride + delta
            if y < 0 or y >= height:
                continue
            n = widths[r, k]
            for c in range(max(0, x - n + stride % 2), min(width, x + n)):
                row = lookup[y, c]
                if row >= 0:
                    if len(indices):
                        indices[cursor[row]] = offset + i
                    cursor[row] += 1


def coverage_graph(problem, tolerance):
    """Candidate rows, block centres followed by native centres as columns."""
    ids = problem.candidate_native_ids
    lookup = np.full(GRID, -1, dtype=np.int32)
    lookup.ravel()[ids] = np.arange(len(ids), dtype=np.int32)
    blocks, cells = problem.protected_block_ids, problem.protected_native_ids
    parts = []
    for kind, targets, offset in (("block", blocks, 0), ("native", cells, len(blocks))):
        profile = _profiles(kind, "native")
        dy = np.array([d for d, _ in profile])
        widths = np.column_stack([w[tolerance] for _, w in profile])
        parts.append((targets, STEP[kind], offset, dy, widths))
    counts = np.zeros(len(ids), dtype=np.int64)
    for part in parts:
        _links(*part, lookup, counts, np.empty(0, np.int32))
    ptr = np.empty(len(ids) + 1, np.int64)
    ptr[0] = 0
    np.cumsum(counts, out=ptr[1:])
    indices = np.empty(ptr[-1], dtype=np.int32)
    cursor = ptr[:-1].copy()
    for part in parts:
        _links(*part, lookup, cursor, indices)
    if not np.array_equal(cursor, ptr[1:]):
        raise RuntimeError("Coverage edge count changed")
    return ptr, indices, len(blocks) + len(cells)


def _ecef(ids):
    """WGS84 Earth-centred positions used for local search neighbourhoods."""
    lon, lat = centres(ids, "native")
    p, l = np.deg2rad(lat), np.deg2rad(lon)
    e2 = 6.6943799901413165e-3
    n = 6378137 / np.sqrt(1 - e2 * np.sin(p) ** 2)
    return np.column_stack(
        (n * np.cos(p) * np.cos(l), n * np.cos(p) * np.sin(l), n * (1 - e2) * np.sin(p))
    )


def solve_patch(graph, incumbent, cfg):
    """Minimise the local count and verify a proposed improvement on all targets."""
    # Keep the first occurrence of each equivalent constraint in target order.
    rows = graph.T.tocsr()
    seen = set()
    unique = []
    for i in range(rows.shape[0]):
        key = rows.indices[rows.indptr[i] : rows.indptr[i + 1]].tobytes()
        if not key:
            raise ValueError("A protected target has no candidate")
        if key not in seen:
            seen.add(key)
            unique.append(i)
    reduced = rows[unique]
    m, n = reduced.shape
    solver = highspy.Highs()
    options = {
        "output_flag": False,
        "log_to_console": False,
        "threads": 1,
        "time_limit": cfg["seconds_per_patch"],
        "random_seed": cfg["seed"],
        "mip_rel_gap": 0.0,
        "mip_abs_gap": 0.0,
        "parallel": "off",
        "presolve": "on",
        "mip_feasibility_tolerance": 1e-7,
    }
    for name, value in options.items():
        if solver.setOptionValue(name, value) != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS rejected {name}")
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_ = np.ones(n)
    lp.col_lower_, lp.col_upper_ = np.zeros(n), np.ones(n)
    lp.integrality_ = [highspy.HighsVarType.kInteger] * n
    lp.row_lower_, lp.row_upper_ = np.ones(m), np.full(m, highspy.kHighsInf)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = reduced.indptr.astype(np.int64)
    lp.a_matrix_.index_ = reduced.indices.astype(np.int32)
    lp.a_matrix_.value_ = np.ones(reduced.nnz)
    if solver.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("Invalid local coverage problem")
    warm = highspy.HighsSolution()
    warm.col_value = incumbent.astype(float)
    warm.value_valid = True
    if solver.setSolution(warm) != highspy.HighsStatus.kOk:
        raise RuntimeError("HiGHS rejected the current covering set")
    if solver.run() == highspy.HighsStatus.kError:
        raise RuntimeError("HiGHS could not solve a local coverage problem")
    solution = solver.getSolution()
    if solution.value_valid:
        values = np.asarray(solution.col_value)
        trial = values >= 0.5
        if (
            trial.sum() < incumbent.sum()
            and np.all(np.abs(values - trial.astype(float)) <= 1e-6)
            and (rows @ trial.astype(np.int32) > 0).all()
        ):
            return trial
    return incumbent


@njit(cache=True)
def _restrict(pool, ptr, indices, mapping):
    """Extract only edges to targets that depend on this neighbourhood."""
    starts = np.zeros(len(pool) + 1, dtype=np.int32)
    for i, row in enumerate(pool):
        n = 0
        for k in range(ptr[row], ptr[row + 1]):
            n += mapping[indices[k]] >= 0
        starts[i + 1] = starts[i] + n
    edges = np.empty(starts[-1], dtype=np.int32)
    j = 0
    for row in pool:
        for k in range(ptr[row], ptr[row + 1]):
            col = mapping[indices[k]]
            if col >= 0:
                edges[j] = col
                j += 1
    return edges, starts


def _patch(pool, local, critical, ptr, indices, mapping, cfg):
    mapping[critical] = np.arange(len(critical))
    edges, starts = _restrict(pool, ptr, indices, mapping)
    mapping[critical] = -1
    graph = csr_matrix(
        (np.ones(len(edges), np.uint8), edges, starts), shape=(len(pool), len(critical))
    )
    gains = np.diff(starts)
    inc = np.isin(pool, local)
    alt = np.flatnonzero((gains > 0) & ~inc)
    limit = cfg["max_variables"] - len(local)
    if len(alt) > limit:
        alt = alt[np.argsort(-gains[alt], kind="stable")[:limit]]
    use = np.sort(np.r_[np.flatnonzero(inc), alt])
    replacement = solve_patch(graph[use], inc[use], cfg)
    return pool[use[replacement]]


def improve(ids, graph, chosen, year, cfg, replay_patches=None, prune=False):
    """Refine overlapping neighbourhoods, holding all outside selections fixed."""
    ptr, edges, n_targets = graph

    def covered(i):
        return edges[ptr[i] : ptr[i + 1]]

    counts = np.zeros(n_targets, np.int32)
    p = np.flatnonzero(chosen)
    for row in p:
        counts[covered(row)] += 1
    if np.any(counts < 1):
        raise ValueError("Initial solution misses protected targets")
    mapping = np.full(n_targets, -1, np.int32)
    xyz = _ecef(ids)
    tree = cKDTree(xyz)
    rng = np.random.default_rng(cfg["seed"] + year)
    seeds = p[rng.permutation(len(p))]
    patches = 0
    improvements = 0
    limit = cfg["max_patches"] if replay_patches is None else replay_patches
    start = monotonic()
    for seed in seeds:
        if patches >= limit or (
            replay_patches is None and monotonic() - start >= cfg["local_seconds"]
        ):
            break
        near = np.asarray(
            tree.query_ball_point(xyz[seed], cfg["local_radius_m"]), dtype=np.int64
        )
        local = np.sort(near[chosen[near]])
        if len(local) < 3:
            continue
        if len(local) > cfg["max_local_selected"]:
            dist = np.linalg.norm(xyz[local] - xyz[seed], axis=1)
            local = np.sort(
                local[np.argsort(dist, kind="stable")[: cfg["max_local_selected"]]]
            )
        patches += 1
        # A target is critical exactly when its last covering point is local.
        for row in local:
            counts[covered(row)] -= 1
        touched = np.unique(np.concatenate([covered(row) for row in local]))
        critical = touched[counts[touched] == 0]
        if len(critical):
            pool = np.unique(
                np.concatenate(tree.query_ball_point(xyz[local], 10000.02))
            )
            pool = pool[~chosen[pool] | np.isin(pool, local)]
            repl = _patch(pool, local, critical, ptr, edges, mapping, cfg)
        else:
            repl = np.empty(0, np.int64)
        if len(repl) < len(local):
            chosen[local] = False
            chosen[repl] = True
            improvements += 1
        for row in repl:
            counts[covered(row)] += 1
        if np.any(counts[critical] < 1):
            raise RuntimeError("A replacement failed to cover a critical target")
    removed = 0
    if prune:
        # November deletes remaining redundancies in increasing degree and ID order.
        p = np.flatnonzero(chosen)
        for row in p[np.argsort(np.diff(ptr)[p], kind="stable")]:
            targets = covered(row)
            if np.all(counts[targets] >= 2):
                chosen[row] = False
                counts[targets] -= 1
                removed += 1
    return {"patches": patches, "improvements": improvements, "pruned": removed}
