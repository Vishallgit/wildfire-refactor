import numpy as np

RULES = ("new_score_weighted_area_10km",)


def cap(n):
    return n if n < 50 else n // 100


def select(rule, area, pool, weights, graph):
    limit = cap(len(pool))
    if len(pool) < 50 or rule == "frozen_rank":
        return np.arange(limit)
    if rule not in RULES:
        raise ValueError(rule)
    remaining = (weights if rule == "new_score_weighted_area_10km" else area).copy()
    kept = np.zeros(len(pool), dtype=bool)
    for _ in range(limit):
        gains = graph @ remaining
        gains[kept] = -np.inf
        pos = np.argmax(gains)
        kept[pos] = True
        remaining[graph.indices[graph.indptr[pos] : graph.indptr[pos + 1]]] = 0
    return np.flatnonzero(kept)
