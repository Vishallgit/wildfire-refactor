"""Apply the accepted May Region 29 ranking to issue-time forecasts."""

import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata


def coordinates(ids):
    lat = np.radians(-44 + (ids // 2250 * 4 + 1.5) * 0.005)
    lon = np.radians(110 + (ids % 2250 * 4 + 1.5) * 0.005)
    e2 = 0.0066943799901413165
    n = 6378.137 / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.column_stack(
        (
            n * np.cos(lat) * np.cos(lon),
            n * np.cos(lat) * np.sin(lon),
            n * (1 - e2) * np.sin(lat),
        )
    )


def select(ids, logits, activity_mean, policy):
    ids = np.asarray(ids, dtype="<i8")
    logits = np.asarray(logits)
    assert ids.ndim == 1 and ids.shape == logits.shape
    assert len(np.unique(ids)) == len(ids) and np.isfinite(logits).all()
    assert math.isfinite(activity_mean) and activity_mean >= 0
    rule = policy["selection_rule"]
    assert rule == dict(kind="rank", priority="sparse", weight=0.5, spacing_km=0)
    size = min(
        len(ids), math.ceil(activity_mean * policy["candidate_activity_multiplier"])
    )
    budget = policy["alert_budget"]["default_fraction"]
    cap = size * budget[0] // budget[1]
    if cap == 0:
        return ids[:0]
    pool = np.lexsort((ids, -logits))[:size]
    xyz = coordinates(ids[pool])
    neighbors = cKDTree(xyz).query_ball_point(xyz, 10.0, return_length=True)
    sparsity = (rankdata(-neighbors, method="average") - 0.5) / size
    model = 1 - (np.arange(size) + 0.5) / size
    score = (1 - rule["weight"]) * model + rule["weight"] * sparsity
    take = np.lexsort((ids[pool], -score))[:cap]
    return ids[pool[np.sort(take)]]
