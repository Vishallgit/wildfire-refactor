import numpy as np


def cap(n, year):
    if n < 50:
        return n
    percent = 20 if year == 2024 else 4
    return n * percent // 100


def protect_exact_and_cover(exact_p, cover_p, g, limit, rule):
    """Protect the strongest exact predictions and cover additional modeled fires."""
    order = np.argsort(-exact_p, kind="stable")
    keep = np.zeros(len(exact_p), bool)
    keep[order[: limit * rule["reserve_percent"] // 100]] = True
    modeled = (cover_p >= rule["threshold"]) & (g.getnnz(axis=0) > 0)
    graph = g[:, modeled].tocsr()
    weights = cover_p[modeled] ** 2
    covered = graph[keep].getnnz(axis=0) > 0
    target = (len(weights) * rule["cover_percent"] + 99) // 100
    while keep.sum() < limit and covered.sum() < target:
        gain = np.asarray(graph @ np.where(covered, 0.0, weights)).ravel()
        gain[keep] = -1.0
        candidate = order[np.argmax(gain[order])]
        if gain[candidate] <= 0:
            break
        keep[candidate] = True
        covered[
            graph.indices[graph.indptr[candidate] : graph.indptr[candidate + 1]]
        ] = True
    keep[order[~keep[order]][: limit - keep.sum()]] = True
    return np.flatnonzero(keep)


def select(exact_p, cover_p, g, rule, year):
    n = len(exact_p)
    limit = cap(n, year)
    if limit == n:
        return np.arange(n)
    if rule["filter"] == "top_exact":
        return np.sort(np.argsort(-exact_p, kind="stable")[:limit])
    if rule["filter"] == "protected_exact_and_coverage":
        return protect_exact_and_cover(exact_p, cover_p, g, limit, rule)
    raise ValueError("Unknown filter: " + str(rule["filter"]))
