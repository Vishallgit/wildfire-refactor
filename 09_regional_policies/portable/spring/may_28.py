"""Apply the finalized May Region 28 rule to issue-time inputs aligned by block ID."""

import math

import numpy as np
from scipy.stats import rankdata


def rank(x):
    x = np.asarray(x)
    valid = np.isfinite(x)
    out = np.full(len(x), 0.5)
    if valid.any():
        out[valid] = (rankdata(x[valid]) - 0.5) / valid.sum()
    return out


def select(
    ids, logits, activity_mean, february_awra_sd, february_kndvi, policy, geography
):
    ids = np.asarray(ids, dtype="<i8")
    logits = np.asarray(logits)
    awra = np.asarray(february_awra_sd)
    kndvi = np.asarray(february_kndvi)
    assert ids.ndim == 1 and ids.shape == logits.shape == awra.shape == kndvi.shape
    assert len(np.unique(ids)) == len(ids) and np.isfinite(logits).all()
    assert math.isfinite(activity_mean) and activity_mean >= 0
    rule = policy["selection_rule"]
    assert rule == {
        "streams": [{"terms": [["forecast", 1]], "mass": "dry_fuel", "trade": 0.3}],
        "cumulative_quarters": [4],
    }
    pool_size = min(
        len(ids), math.ceil(policy["candidate_activity_multiplier"] * activity_mean)
    )
    pool = np.lexsort((ids, -logits))[:pool_size]
    numerator, denominator = policy["alert_budget"]["default_fraction"]
    cap = pool_size * numerator // denominator
    if not cap:
        return ids[:0]
    graph = geography[pool].tocsr()
    dry_fuel = (1 - rank(awra) + rank(kndvi)) / 2
    weights = 1 + np.rint(1000 * dry_fuel**4).astype(np.int64)
    score = rank(rank(logits)[pool])
    order = np.lexsort((ids[pool], -score))
    bonus = (
        rule["streams"][0]["trade"] * np.percentile(graph @ weights, 90) * rank(score)
    )
    covered = np.zeros(len(ids), dtype=bool)
    chosen = np.zeros(len(pool), dtype=bool)
    for _ in range(cap):
        utility = graph @ (weights * ~covered) + bonus
        utility[chosen] = -np.inf
        i = order[np.argmax(utility[order])]
        chosen[i] = True
        covered[graph.indices[graph.indptr[i] : graph.indptr[i + 1]]] = True
    return ids[pool[chosen]]
