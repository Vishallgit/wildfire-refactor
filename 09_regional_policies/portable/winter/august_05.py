import numpy as np

RULES = ("exclusive_forecast_mass_plus_point",)


def select(d, g, rule):
    n = len(d["pool"])
    assert rule in RULES
    if n < 50:
        return np.arange(n)
    cap = n // 50
    if rule == "frozen_rank":
        return np.arange(cap)
    weight = d["area"] if rule == "exclusive_area" else d["mass"]
    scale = 100000000.0 / weight.max()
    fixed = np.rint(weight * scale).astype(np.int64)
    point = (
        np.rint(d["point_mass"] * scale).astype(np.int64)
        if rule.endswith("_plus_point")
        else np.zeros(n, dtype=np.int64)
    )
    degrees = np.asarray(g.sum(axis=0), dtype=np.int64).ravel()
    alive = np.ones(n, bool)
    for _ in range(n - cap):
        loss = point + np.asarray(g @ np.where(degrees == 1, fixed, 0)).ravel()
        eligible = np.flatnonzero(alive)
        rev = eligible[::-1]
        drop = rev[np.argmin(loss[rev])]
        degrees[g.indices[g.indptr[drop] : g.indptr[drop + 1]]] -= 1
        alive[drop] = False
    return np.flatnonzero(alive)
