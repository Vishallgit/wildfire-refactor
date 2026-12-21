"""Replay May Region 20 from frozen forecasts and the release's static regional inputs."""

import math

import numpy as np
from scipy.stats import rankdata


def coordinates(ids):
    latitude = np.radians(-44 + (ids // 2250 * 4 + 1.5) * 0.005)
    longitude = np.radians(110 + (ids % 2250 * 4 + 1.5) * 0.005)
    eccentricity_squared = 0.0066943799901413165
    normal = 6378.137 / np.sqrt(1 - eccentricity_squared * np.sin(latitude) ** 2)
    return np.column_stack(
        (
            normal * np.cos(latitude) * np.cos(longitude),
            normal * np.cos(latitude) * np.sin(longitude),
            normal * (1 - eccentricity_squared) * np.sin(latitude),
        )
    )


def select(ids, logits, activity_mean, policy, regional_inputs):
    """Return canonical alert IDs in frozen model rank order."""
    ids = np.asarray(ids, dtype="<i8")
    logits = np.asarray(logits)
    if not np.array_equal(ids, regional_inputs["ids"]) or ids.shape != logits.shape:
        raise ValueError(
            "Regional block IDs and forecast logits must align with the release inputs"
        )
    if (
        not np.isfinite(logits).all()
        or not math.isfinite(activity_mean)
        or activity_mean < 0
    ):
        raise ValueError("Invalid forecast scores or activity mean")
    rule = policy["selection_rule"]
    assert rule["streams"] == [["historical_spread", 0, 0], ["size", 30, 0.0]]
    first_quarter, final_quarter = rule["cumulative_quarters"]
    assert (first_quarter, final_quarter) == (1, 4)
    size = min(
        len(ids), math.ceil(activity_mean * policy["candidate_activity_multiplier"])
    )
    pool = np.lexsort((ids, -logits))[:size]
    numerator, denominator = policy["alert_budget"]["default_fraction"]
    cap = size * numerator // denominator
    if cap == 0:
        return ids[:0]
    candidate_ids = ids[pool]
    xyz = coordinates(candidate_ids)
    ranks = lambda values: (rankdata(values) - 0.5) / size
    priority = 0.75 * ranks(regional_inputs["history_rate"][pool]) + 0.25 * ranks(
        logits[pool]
    )
    first = []
    gaps = np.full(size, np.inf)
    for i in range(cap * first_quarter // 4):
        score = priority.copy() if i == 0 else gaps * (0.5 + 0.5 * priority)
        score[first] = -np.inf
        ties = np.flatnonzero(score == score.max())
        chosen = ties[np.argmin(candidate_ids[ties])]
        first.append(chosen)
        gaps = np.minimum(gaps, np.linalg.norm(xyz - xyz[chosen], axis=1))

    # Space this stream independently before combining the two streams.
    area_order = np.lexsort((candidate_ids, -regional_inputs["areas"][pool]))
    radius = rule["streams"][1][1]
    blocked = np.zeros(size, dtype=bool)
    second = []
    for chosen in area_order:
        if blocked[chosen]:
            continue
        second.append(chosen)
        if len(second) == cap:
            break
        blocked |= ((xyz - xyz[chosen]) ** 2).sum(axis=1) <= radius**2
    retained = list(dict.fromkeys(first + second))[:cap]
    return candidate_ids[np.sort(retained)]
