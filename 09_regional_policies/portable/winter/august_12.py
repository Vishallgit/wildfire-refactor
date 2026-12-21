import numpy as np

RADII = (10, 12, 15)


def cap(n):
    return n if n < 50 else n // 100


def select(panel, rule, modeled=None):
    features, pool, graphs, names = panel
    limit = cap(len(pool))
    if len(pool) == limit:
        return np.arange(len(pool))
    if limit == 0:
        return np.empty(0, dtype=int)
    kind = rule["filter"]
    if kind == "raw_rank":
        return np.arange(limit)
    if kind == "prominence":
        values = features[pool, names.index("prominence_10")]
        return np.sort(np.argsort(-values, kind="stable")[:limit])
    if kind == "spatial_coverage":
        rank = features[:, names.index("rank_fraction")]
        risk = (1.0 - rank.astype(float)) ** rule["rank_power"]
        if rule["recurrence"]:
            frequency = features[:, names.index("nearby_recurrence_all")]
            risk *= 1.0 + rule["recurrence"] * np.nan_to_num(frequency, nan=0.0)
    elif kind == "boosted_coverage":
        risk = modeled ** rule["risk_power"]
    else:
        raise ValueError(kind)
    remaining = {r: risk.copy() for r in RADII}
    chosen = np.zeros(len(pool), dtype=bool)
    for _ in range(limit):
        gain = np.zeros(len(pool))
        for r, weight in zip(RADII, rule["weights"]):
            if weight:
                gain += weight * (graphs[r] @ remaining[r])
        gain[chosen] = -np.inf
        j = np.argmax(gain)
        chosen[j] = True
        for r, graph in graphs.items():
            covered = graph.indices[graph.indptr[j] : graph.indptr[j + 1]]
            remaining[r][covered] = 0.0
    return np.flatnonzero(chosen)
