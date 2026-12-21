"""Apply the finalized May Region 13 rule to one year's issue-time inputs."""

import json
import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logit
from scipy.stats import rankdata


def percentile(values):
    valid = np.isfinite(values)
    out = np.full(len(values), 0.5)
    if valid.any():
        out[valid] = (rankdata(values[valid], method="average") - 0.5) / valid.sum()
    return out


def point_coordinates(ids):
    latitude = np.radians(-44 + (ids // 2250 * 4 + 1.5) * 0.005)
    longitude = np.radians(110 + (ids % 2250 * 4 + 1.5) * 0.005)
    e2 = 0.0066943799901413165
    n = 6378.137 / np.sqrt(1 - e2 * np.sin(latitude) ** 2)
    return np.column_stack(
        (
            n * np.cos(latitude) * np.cos(longitude),
            n * np.cos(latitude) * np.sin(longitude),
            n * (1 - e2) * np.sin(latitude),
        )
    )


def select(ids, logits, activity_mean, weather, graph10, policy):
    """Return canonical block IDs in original model rank order, using February-cutoff predictors."""
    ids = np.asarray(ids, dtype="<i8")
    logits = np.asarray(logits)
    assert ids.shape == logits.shape and len(np.unique(ids)) == len(ids)
    assert (
        np.isfinite(logits).all() and np.isfinite(activity_mean) and activity_mean >= 0
    )
    assert graph10.shape == (len(ids), len(ids))
    pool = np.lexsort((ids, -logits))[
        : math.ceil(activity_mean * policy["candidate_activity_multiplier"])
    ]
    numerator, denominator = policy["alert_budget"]["default_fraction"]
    cap = len(pool) * numerator // denominator
    if not cap:
        return ids[pool[:0]]
    rule = policy["selection_rule"]
    core = rule["core"]
    assert core["primary_eighths"] == 8 and core["secondary_patch"] is None
    patch = core["primary_patch"]
    degree = np.asarray(graph10.sum(axis=1)).ravel().astype(float)
    assert np.all(degree > 0)
    fields = (
        "precipitation",
        "precipitation_change",
        "awra_sd",
        "kndvi",
        "kndvi_change",
        "awra_etot",
        "tmax",
    )
    ranks = {key: percentile(np.asarray(weather[key])) for key in fields}
    ranks["dry_hot"] = (1 - ranks["awra_sd"] + ranks["tmax"]) / 2
    ranks["forecast"] = percentile(logits)
    for key in fields:
        near = (graph10 @ ranks[key]) / degree
        ranks["near_" + key] = near
        ranks["contrast_" + key] = ranks[key] - near

    def score(terms):
        total = np.zeros(len(pool))
        for name, weight in terms:
            total += weight * logit(
                np.clip(percentile(ranks[name][pool]), 0.0001, 0.9999)
            )
        return total

    block_ids = ids[pool]

    def ranked(values):
        return np.lexsort((block_ids, -values))

    xyz = point_coordinates(block_ids)
    seed_count = min(len(pool), max(1, (len(pool) * patch["seed_bp"] + 9999) // 10000))
    seeds = ranked(score(patch["seed"]))[:seed_count]
    distances = cKDTree(xyz[seeds]).query(
        xyz, k=list(range(1, min(8, seed_count) + 1))
    )[0]
    affinity = np.exp(-0.5 * np.square(distances / patch["width"])).sum(axis=1)
    patch_scores = score(patch["rank"]) + patch["weight"] * logit(
        np.clip(percentile(affinity), 0.0001, 0.9999)
    )
    core_candidates = ranked(patch_scores)[:cap]
    prune = score(json.loads(rule["prune"]))
    trim_order = np.lexsort((block_ids[core_candidates], -prune[core_candidates]))
    reserve = (cap * rule["reserve_pct"] + 99) // 100
    kept = list(core_candidates[trim_order[: cap - reserve]])
    radius = rule["spacing_km"]
    blocked = (
        cKDTree(xyz[kept]).query(xyz)[0] <= radius
        if kept
        else np.zeros(len(pool), bool)
    )
    for i in ranked(score(rule["terms"])):
        if blocked[i]:
            continue
        kept.append(i)
        if len(kept) == cap:
            break
        blocked |= np.sum((xyz - xyz[i]) ** 2, axis=1) <= radius**2
    return block_ids[np.sort(kept)]
