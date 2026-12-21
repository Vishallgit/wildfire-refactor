import numpy as np


def cap(n):
    return n if n < 50 else n // 200


def select(panel, rule):
    pool, weights, graph = panel
    limit = cap(len(pool))
    if len(pool) == limit or limit == 0 or rule == "frozen_rank":
        return np.arange(limit)
    if rule == "neighborhood_rank":
        return np.sort(np.argsort(-(graph @ weights), kind="stable")[:limit])
    anchors = {"marginal_coverage": 0, "rank_quarter_then_marginal": limit // 4}
    kept = np.zeros(len(pool), dtype=bool)
    kept[: anchors[rule]] = True
    remaining = weights.copy()
    remaining[graph[kept].getnnz(axis=0) > 0] = 0.0
    for _ in range(limit - anchors[rule]):
        gains = graph @ remaining
        gains[kept] = -np.inf
        candidate = int(np.argmax(gains))
        kept[candidate] = True
        start, stop = graph.indptr[candidate : candidate + 2]
        remaining[graph.indices[start:stop]] = 0.0
    return np.flatnonzero(kept)
