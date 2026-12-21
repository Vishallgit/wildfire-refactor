import numpy as np


def quota(cap, setting):
    kind, amount = setting
    if kind == "fixed":
        return min(cap, amount)
    assert kind == "percent"
    return cap * amount // 100


def transform(ranks, direction):
    if direction == 1:
        return ranks
    if direction == -1:
        return 1 - ranks
    assert direction in (25, 50, 75)
    return np.exp(-0.5 * ((ranks - direction / 100) / 0.15) ** 2)


def order_band(panel, terms):
    score = np.ones(len(panel["ids"]))
    for col, direction in terms:
        score *= transform(panel["x"][:, col], direction)
    score = np.round(score, 12)
    order = np.argsort(-score, kind="stable")
    return (order, score[order])


def band_length(sorted_scores, budget):
    if budget == 0:
        return 0
    return int(np.searchsorted(-sorted_scores, -sorted_scores[budget], side="left"))


def select(panel, parts):
    mask = np.zeros(len(panel["ids"]), dtype=bool)
    for part in parts:
        order, scores = order_band(panel, part["terms"])
        k = min(quota(panel["cap"], part["quota"]), panel["cap"] - int(mask.sum()))
        mask[order[: band_length(scores, k)]] = True
    ids = panel["ids"][mask]
    assert len(ids) <= panel["cap"]
    return ids
