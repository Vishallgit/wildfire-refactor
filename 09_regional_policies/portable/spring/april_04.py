"""April Region 4's accepted three-stage rule on a frozen 20x pool."""

import math

import numpy as np
from scipy.stats import rankdata


def percentile(values):
    return (rankdata(values, method="average") - 0.5) / len(values)


def neighbourhood(graph, positions, max_bin):
    edges = graph[positions].tocsr()
    edges.data = edges.data <= max_bin
    edges.eliminate_zeros()
    return edges


def remove_redundant(edges, alive, order, limit):
    support = edges[alive].getnnz(axis=0)
    count = int(alive.sum())
    for j in order:
        if count <= limit:
            break
        if not alive[j]:
            continue
        cells = edges.indices[edges.indptr[j] : edges.indptr[j + 1]]
        if np.all(support[cells] > 1):
            alive[j] = False
            support[cells] -= 1
            count -= 1


def select(ids, positions, features, graph):
    """Return original forecast-rank positions of survivors after each stage."""
    size = len(ids)
    if size < 50:
        return tuple(np.arange(size) for _ in range(3))
    cap = size // 100
    remaining = np.ones(size, dtype=bool)
    forecast = percentile(features[:, 0])
    seasonal = percentile(features[:, 2])
    edges5 = neighbourhood(graph, positions, 3)
    edges10 = neighbourhood(graph, positions, 5)

    eligible = np.flatnonzero((forecast <= 0.1) & (seasonal <= 0.5))
    order = np.lexsort((ids[eligible], (forecast + seasonal)[eligible]))
    remove_redundant(edges5, remaining, eligible[order], cap)
    first = np.flatnonzero(remaining)

    local = edges10[:, positions].tocsr()
    rarity = 1 - percentile(local.getnnz(axis=1))
    contrast = np.empty(size)
    for i in range(size):
        neighbours = local.indices[local.indptr[i] : local.indptr[i + 1]]
        scores = forecast[neighbours]
        lower = np.count_nonzero(scores < forecast[i])
        equal = np.count_nonzero(scores == forecast[i])
        contrast[i] = (lower + 0.5 * equal + 1) / (len(scores) + 2)
    priority = percentile(0.6 * rarity + 0.4 * contrast)
    remove_redundant(
        edges5, remaining, np.lexsort((ids, priority)), max(cap, math.ceil(0.8 * size))
    )
    second = np.flatnonzero(remaining)

    intrinsic = np.rint(10000 * np.exp(4 * (priority - 0.5))).astype(np.int64)
    support = edges10[remaining].getnnz(axis=0)
    for _ in range(len(second) - cap):
        costs = intrinsic + 1000 * (edges10 @ (support == 1).astype(np.int32))
        candidates = np.flatnonzero(remaining)
        tied = candidates[costs[candidates] == costs[candidates].min()]
        drop = tied[np.argmin(ids[tied])]
        neighbours = edges10.indices[edges10.indptr[drop] : edges10.indptr[drop + 1]]
        support[neighbours] -= 1
        remaining[drop] = False
    return first, second, np.flatnonzero(remaining)
