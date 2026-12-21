"""Apply the accepted May Region 12 rule to one year's issue-time inputs."""

import math

import numpy as np
from scipy.special import logit
from scipy.stats import rankdata


def percentiles(values):
    values = np.asarray(values)
    valid = np.isfinite(values)
    result = np.full(len(values), 0.5)
    if valid.any():
        result[valid] = (rankdata(values[valid], method="average") - 0.5) / valid.sum()
    return result


def select(ids, logits, activity_mean, weather, policy):
    """Weather contains the campaign's regional block predictors through February."""
    ids = np.asarray(ids, dtype="<i8")
    assert len(ids) == len(logits) == len(np.unique(ids))
    assert all(
        len(weather[name]) == len(ids)
        for name in ("awra_sd", "tmax", "kndvi_change", "tsf")
    )
    assert (
        np.isfinite(activity_mean) and activity_mean >= 0 and np.isfinite(logits).all()
    )
    order = np.lexsort((ids, -np.asarray(logits)))
    pool = order[
        : min(
            len(ids), math.ceil(policy["candidate_activity_multiplier"] * activity_mean)
        )
    ]
    numerator, denominator = policy["alert_budget"]["default_fraction"]
    cap = len(pool) * numerator // denominator
    if cap == 0:
        return ids[pool[:0]]
    core = policy["selection_rule"]["core"]
    fill = policy["selection_rule"]["filter"]
    quota = cap * fill["eighths"] // 8
    forecast = np.empty(len(ids))
    forecast[order] = 1 - (np.arange(len(ids)) + 0.5) / len(ids)
    dry_hot = 0.5 * (1 - percentiles(weather["awra_sd"])) + 0.5 * percentiles(
        weather["tmax"]
    )
    features = {
        key: percentiles(value)
        for key, value in {
            "forecast": forecast,
            "dry_hot": dry_hot,
            "tsf": weather["tsf"],
            "kndvi_change": weather["kndvi_change"],
        }.items()
    }
    queues = []
    for branch in core["branches"]:
        assert (
            branch["lambda"] == 0
            and branch["mode"] == "forward"
            and branch["screen"] == "none"
        )
        score = np.zeros(len(ids))
        for feature, weight, side in branch["features"]:
            score += weight * (
                features[feature] if side == 1 else 1 - features[feature]
            )
        score = np.maximum(score, 0) ** branch["power"]
        ranked_positions = np.lexsort((ids[pool], -score[pool]))[:quota]
        queues.append(iter(pool[np.sort(ranked_positions)]))
    kept = set()
    while len(kept) < quota:
        size_before = len(kept)
        for queue, weight in zip(queues, core["weights"]):
            for _ in range(weight):
                candidate = next((i for i in queue if i not in kept), None)
                if candidate is not None:
                    kept.add(candidate)
                if len(kept) == quota:
                    break
            if len(kept) == quota:
                break
        assert len(kept) > size_before
    available = pool[~np.isin(pool, list(kept))]
    score = np.zeros(len(available))
    for name, weight in fill["terms"]:
        score += weight * logit(np.clip(features[name][available], 0.001, 0.999))
    fill_order = np.lexsort((ids[available], -score))
    kept.update(available[fill_order[: cap - len(kept)]])
    return ids[pool[np.isin(pool, list(kept))]]
