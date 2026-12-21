"""Apply the accepted May Region 14 filter to a single forecast's issue-time inputs."""

import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logit
from scipy.stats import rankdata


def percentile(values):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    ranks = np.full(values.shape, 0.5)
    if finite.any():
        ranks[finite] = (
            rankdata(values[finite], method="average") - 0.5
        ) / finite.sum()
    return ranks


def log_odds_rank(values):
    return logit(np.clip(percentile(values), 0.0001, 0.9999))


def block_coordinates(ids):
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


def select(ids, logits, activity_mean, predictors, graph, policy):
    """Return canonical block IDs in original model order. Predictors are regional block vectors."""
    ids = np.asarray(ids, dtype="<i8")
    logits = np.asarray(logits)
    assert ids.shape == logits.shape and np.unique(ids).size == len(ids)
    assert (
        np.isfinite(logits).all() and np.isfinite(activity_mean) and activity_mean >= 0
    )
    order = np.lexsort((ids, -logits))
    pool = order[: math.ceil(policy["candidate_activity_multiplier"] * activity_mean)]
    num, den = policy["alert_budget"]["default_fraction"]
    cap = len(pool) * num // den
    if cap == 0:
        return ids[pool[:0]]
    assert graph.shape == (len(ids), len(ids))
    assert all(np.shape(v) == ids.shape for v in predictors.values())
    degree = np.asarray(graph.sum(axis=1)).ravel().astype(float)
    assert np.all(degree > 0)
    smooth = lambda v: (graph @ v) / degree
    values = {name: percentile(v) for name, v in predictors.items()}
    values["forecast"] = percentile(logits)
    values["dry_hot"] = (1 - values["awra_sd"] + values["tmax"]) / 2
    values["dry_vegetated"] = (1 - values["precipitation"] + values["kndvi"]) / 2
    for name in list(values):
        average = smooth(values[name])
        values["near_" + name] = average
        values["contrast_" + name] = values[name] - average
    values["hotspots_0.8"] = smooth((values["forecast"] >= 0.8).astype(float))
    scores = {}

    def weighted_score(terms):
        total = np.zeros(len(pool))
        for name, weight in terms:
            if name not in scores:
                scores[name] = log_odds_rank(values[name][pool])
            total += weight * scores[name]
        return total

    block_ids = ids[pool]
    xyz = block_coordinates(block_ids)
    rule = policy["selection_rule"]
    assert rule["spacing_km"] == [0, 0] and rule["cumulative_sixteenths"] == [14, 16]
    used = np.zeros(len(pool), bool)
    for stream, cumulative in zip(rule["streams"], rule["cumulative_sixteenths"]):
        quota = cap * cumulative // 16 - int(used.sum())
        if not quota:
            continue
        seed_count = min(
            len(pool), max(1, (len(pool) * stream["seed_bp"] + 9999) // 10000)
        )
        seeds = np.lexsort((block_ids, -weighted_score(stream["seed"])))[:seed_count]
        distances = cKDTree(xyz[seeds]).query(
            xyz, k=list(range(1, min(8, seed_count) + 1))
        )[0]
        affinity = np.exp(-0.5 * np.square(distances / stream["width"])).sum(axis=1)
        score = weighted_score(stream["rank"]) + stream["weight"] * log_odds_rank(
            affinity
        )
        rank = np.lexsort((block_ids, -score))
        used[rank[~used[rank]][:quota]] = True
    return block_ids[used]
