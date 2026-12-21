import numpy as np


def cap(n):
    return n if n < 50 else 2 * n // 100


def select(exact_p, cover_p, graphs, rule):
    n = len(exact_p)
    limit = cap(n)
    if n == limit or rule["filter"] == "frozen_rank" or limit == 0:
        return np.arange(limit)
    order = np.argsort(-exact_p, kind="stable")
    if rule["filter"] == "top_exact":
        return np.sort(order[:limit])
    if rule["filter"] != "protected_coverage":
        raise ValueError(rule["filter"])
    keep = np.zeros(n, dtype=bool)
    keep[order[: limit * rule["reserve_percent"] // 100]] = True
    likely = np.flatnonzero(cover_p >= rule["threshold"])
    mass = cover_p[likely] ** 2
    terms = []
    for radius, weight in zip((5, 8, 10, 12, 15), rule["weights"]):
        if weight:
            graph = graphs[radius][:, likely].tocsr()
            uncovered = graph[keep].getnnz(axis=0) == 0
            terms.append((graph, weight * mass * uncovered))
    while keep.sum() < limit:
        gain = sum((graph @ remaining for graph, remaining in terms))
        gain[keep] = -np.inf
        j = order[np.argmax(gain[order])]
        if gain[j] <= 0:
            break
        keep[j] = True
        for graph, remaining in terms:
            remaining[graph.indices[graph.indptr[j] : graph.indptr[j + 1]]] = 0.0
    keep[order[~keep[order]][: limit - keep.sum()]] = True
    return np.flatnonzero(keep)
