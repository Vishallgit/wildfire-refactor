import numpy as np


def tile_score(score, ids, width, half, penalty):
    if not width:
        return score
    row, col = divmod(ids, 2250)
    offset = width // 2 if half else 0
    tile = (row + offset) // width * 2250 + (col + offset) // width
    order = np.lexsort((ids, -score, tile))
    starts = np.r_[0, np.flatnonzero(np.diff(tile[order])) + 1]
    count = np.empty(len(ids), int)
    count[order] = np.arange(len(ids)) - np.repeat(
        starts, np.diff(np.r_[starts, len(ids)])
    )
    return score / (1 + count) ** penalty


def select_band(score, k):
    if not k:
        return np.empty(0, dtype=int)
    s = np.round(score, 10)
    return np.flatnonzero(s > np.partition(s, len(s) - k - 1)[len(s) - k - 1])


def masks(d, spec):
    x = d["x"]
    a = x[:, spec["risk"]]
    score = a.copy() if spec["risk_weight"] == 1 else a ** spec["risk_weight"]
    for i, direction, power in spec["fields"]:
        f = x[:, i] if direction > 0 else 1.0 - x[:, i]
        score *= np.maximum(f, 0.001) ** power
    if spec["tile"]:
        score = tile_score(score, d["ids"], spec["tile"], False, 0.08)
    return np.round(score, 10)


def band_from_order(q, ordr, k):
    if not k:
        return ordr[:0]
    top = ordr[:k]
    return top[q[top] > q[ordr[k]]]


def rule_list(d, specs, weights):
    parts = []
    for spec, weight in zip(specs, weights):
        q = masks(d, spec)
        order = np.argsort(-q, kind="stable")
        parts.append(band_from_order(q, order, d["cap"] * weight // 100))
    return d["ids"][np.unique(np.concatenate(parts))]


def select(d, spec, near_pref):
    score = masks(d, spec)
    if near_pref == "gap":
        score = score / (1 + d["near"]) ** 0.5
    elif near_pref == "support":
        score = score * (1 + np.log1p(d["near"]))
    picked = select_band(score, d["extra"])
    return np.union1d(d["core"], picked)
