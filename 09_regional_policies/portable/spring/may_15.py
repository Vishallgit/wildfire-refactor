"""Return the May Region 15 alert IDs using only the original issue-time forecast."""

import math

import numpy as np
from scipy.spatial import cKDTree


def select(ids, logits, activity_mean, policy):
    ids = np.asarray(ids, dtype="<i8")
    logits = np.asarray(logits)
    assert (
        ids.ndim == 1 and ids.shape == logits.shape and len(np.unique(ids)) == len(ids)
    )
    assert (
        np.isfinite(logits).all() and np.isfinite(activity_mean) and activity_mean >= 0
    )
    pool_size = min(
        len(ids), math.ceil(policy["candidate_activity_multiplier"] * activity_mean)
    )
    candidates = ids[np.lexsort((ids, -logits))[:pool_size]]
    numerator, denominator = policy["alert_budget"]["default_fraction"]
    cap = pool_size * numerator // denominator
    if cap == 0:
        return candidates[:0]
    rule = policy["selection_rule"]
    assert (
        rule["kind"] == "rank" and rule["priority"] == "sparse" and rule["weight"] == 1
    )
    lat = np.radians(-44 + (candidates // 2250 * 4 + 1.5) * 0.005)
    lon = np.radians(110 + (candidates % 2250 * 4 + 1.5) * 0.005)
    e2 = 0.0066943799901413165
    n = 6378.137 / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    xyz = np.column_stack(
        (
            n * np.cos(lat) * np.cos(lon),
            n * np.cos(lat) * np.sin(lon),
            n * (1 - e2) * np.sin(lat),
        )
    )
    tree = cKDTree(xyz)
    counts = tree.query_ball_point(xyz, policy["density_radius_km"], return_length=True)
    accepted = []
    for idx in np.lexsort((candidates, counts)):
        if accepted:
            delta = xyz[accepted] - xyz[idx]
            if np.any(np.sum(delta * delta, axis=1) <= rule["spacing_km"] ** 2):
                continue
        accepted.append(idx)
        if len(accepted) == cap:
            break
    return candidates[np.sort(accepted)]
