import numpy as np

KEEP_PERCENT = {2021: 100, 2022: 100, 2023: 10, 2024: 100, 2025: 20}


def cap(n, year):
    percent = KEEP_PERCENT[year]
    return n if n < 50 else n * percent // 100


def select(exact_p, cover_p, graphs, rule, year):
    n = len(exact_p)
    limit = cap(n, year)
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
    gain = np.zeros(n)
    for radius, weight in zip((5, 8, 10, 12, 15), rule["weights"]):
        if weight:
            graph = graphs[radius][:, likely].tocsr()
            uncovered = graph[keep].getnnz(axis=0) == 0
            remaining = weight * mass * uncovered
            gain += graph @ remaining
            terms.append((graph, graph.tocsc(), remaining))
    while keep.sum() < limit:
        gain[keep] = -np.inf
        j = order[np.argmax(gain[order])]
        if gain[j] <= 1e-08:
            break
        keep[j] = True
        for graph, by_block, remaining in terms:
            blocks = graph.indices[graph.indptr[j] : graph.indptr[j + 1]]
            for block in blocks[remaining[blocks] > 0]:
                covering = by_block.indices[
                    by_block.indptr[block] : by_block.indptr[block + 1]
                ]
                gain[covering] -= remaining[block]
                remaining[block] = 0.0
    keep[order[~keep[order]][: limit - keep.sum()]] = True
    return np.flatnonzero(keep)
