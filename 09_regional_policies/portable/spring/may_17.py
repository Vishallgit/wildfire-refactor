"""Replay the approved May Region 17 selection for one issue-time forecast."""

import math

import numpy as np
from scipy.stats import rankdata


def select(ids, logits, activity_mean, history_rate, policy):
    """Return retained canonical IDs in model order. History must be in the same ID order."""
    ids = np.asarray(ids, dtype="<i8")
    logits = np.asarray(logits)
    history_rate = np.asarray(history_rate)
    assert ids.ndim == 1 and logits.shape == history_rate.shape == ids.shape
    assert len(np.unique(ids)) == len(ids) and np.isfinite(logits).all()
    assert (
        np.isfinite(history_rate).all()
        and math.isfinite(activity_mean)
        and activity_mean >= 0
    )
    count = min(
        len(ids), math.ceil(policy["candidate_activity_multiplier"] * activity_mean)
    )
    order = np.lexsort((ids, -logits))[:count]
    candidates = ids[order]
    numerator, denominator = policy["alert_budget"]["default_fraction"]
    limit = count * numerator // denominator
    if limit == 0:
        return candidates[:0]

    rule = policy["selection_rule"]
    assert rule == dict(kind="rank", priority="history", weight=0.75, spacing_km=5)
    history_rank = (rankdata(history_rate[order], method="average") - 0.5) / count
    model_rank = 1 - (np.arange(count) + 0.5) / count
    combined = rule["weight"] * history_rank + (1 - rule["weight"]) * model_rank
    visit = np.lexsort((candidates, -combined))

    lat = np.radians(-44 + (candidates // 2250 * 4 + 1.5) * 0.005)
    lon = np.radians(110 + (candidates % 2250 * 4 + 1.5) * 0.005)
    eccentricity_sq = 0.0066943799901413165
    normal_radius = 6378.137 / np.sqrt(1 - eccentricity_sq * np.sin(lat) ** 2)
    xyz = np.column_stack(
        (
            normal_radius * np.cos(lat) * np.cos(lon),
            normal_radius * np.cos(lat) * np.sin(lon),
            normal_radius * (1 - eccentricity_sq) * np.sin(lat),
        )
    )
    excluded = np.zeros(count, dtype=bool)
    retained = []
    for i in visit:
        if excluded[i]:
            continue
        retained.append(i)
        if len(retained) == limit:
            break
        excluded |= ((xyz - xyz[i]) ** 2).sum(axis=1) <= rule["spacing_km"] ** 2
    return candidates[np.sort(retained)]
