import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack


def cap(n):
    return n if n < 50 else n * 4 // 100


def optimize_mask(exact, near, graph, limit, minimum, confidence):
    matrix = graph[:, near].tocsr()
    useful = np.flatnonzero(matrix.getnnz(axis=0) > 0)
    matrix = matrix[:, useful].tocsr()
    priority = np.flatnonzero(exact)
    order = np.argsort(-confidence, kind="stable")
    if len(priority) <= limit:
        chosen = np.zeros(len(exact), bool)
        chosen[priority] = True
        covered = matrix[priority].getnnz(axis=0) > 0
        while covered.sum() < minimum and chosen.sum() < limit:
            gain = np.asarray(matrix @ (~covered).astype(np.int32)).ravel()
            gain[chosen] = -1
            j = order[np.argmax(gain[order])]
            if gain[j] <= 0:
                break
            chosen[j] = True
            covered[matrix.indices[matrix.indptr[j] : matrix.indptr[j + 1]]] = True
        if covered.sum() >= minimum:
            chosen[order[~chosen[order]][: limit - chosen.sum()]] = True
            return (np.flatnonzero(chosen), len(priority), True)
    representatives = {}
    for i in order:
        if exact[i]:
            continue
        a, b = matrix.indptr[i : i + 2]
        if a != b:
            key = matrix.indices[a:b].tobytes()
            representatives.setdefault(key, i)
    candidates = np.array(
        sorted([*priority, *representatives.values()]), dtype=np.int32
    )
    nc, nt = (len(candidates), matrix.shape[1])
    if not nc:
        return (np.sort(order[:limit]), 0, minimum == 0)
    a = matrix[candidates].astype(float)
    constraint = vstack(
        [
            hstack([-a.T, eye(nt)]),
            csr_matrix(np.r_[np.ones(nc), np.zeros(nt)][None, :]),
            csr_matrix(np.r_[np.zeros(nc), np.ones(nt)][None, :]),
        ],
        format="csc",
    )
    result = milp(
        np.r_[-exact[candidates].astype(float), np.zeros(nt)],
        integrality=np.ones(nc + nt),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(
            constraint,
            np.r_[np.full(nt, -np.inf), -np.inf, minimum],
            np.r_[np.zeros(nt), limit, np.inf],
        ),
        options={"time_limit": 12, "mip_rel_gap": 0.0},
    )
    if result.x is None:
        return (np.sort(order[:limit]), min(limit, len(priority)), False)
    chosen = np.zeros(len(exact), bool)
    chosen[candidates[result.x[:nc] > 0.5]] = True
    assert chosen.sum() <= limit
    chosen[order[~chosen[order]][: limit - chosen.sum()]] = True
    assert (matrix[chosen].getnnz(axis=0) > 0).sum() >= minimum
    upper = min(limit, len(priority))
    if np.isfinite(result.mip_dual_bound):
        upper = min(upper, math.floor(-result.mip_dual_bound + 1e-06))
    assert exact[chosen].sum() <= upper
    return (np.flatnonzero(chosen), upper, True)


def select(exact_p, cover_p, g, rule):
    n = len(exact_p)
    limit = cap(n)
    if limit == n:
        return np.arange(n)
    if rule["filter"] == "top_exact":
        return np.sort(np.argsort(-exact_p, kind="stable")[:limit])
    estimated_exact = exact_p >= rule["threshold"]
    near = cover_p >= rule["threshold"]
    reachable = int(np.sum(near & (g.getnnz(axis=0) > 0)))
    target = (rule["cover_percent"] * reachable + 99) // 100
    return optimize_mask(estimated_exact, near, g, limit, target, exact_p)[0]
