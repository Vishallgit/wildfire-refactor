"""Forecast-only cumulative filters for April Region 13."""

import numpy as np
from scipy.stats import rankdata

STEPS = (5, 10, 15)


def annual_limit(n):
    return n if n < 50 else n // 100


def stages(ordered_ids, distance, footprints, area, forecast_weight):
    n = len(ordered_ids)
    limit = annual_limit(n)
    live = np.arange(n)
    if n <= limit:
        return
    if limit == 0:
        yield "zero annual allowance", live[:0]
        return
    for radius in STEPS:
        local = distance[np.ix_(live, live)] <= radius * 1000 + 1e-6
        # Ascending original ranks put stronger neighbours in earlier columns.
        live = live[~np.tril(local, k=-1).any(axis=1)]
        yield f"stronger surviving alert within {radius} km", live.copy()
        if len(live) <= limit:
            return
    while len(live) > limit:
        rank_score = rankdata(-live) / len(live)
        if forecast_weight < 1:
            degree = np.zeros(len(area), dtype=int)
            for pos in live:
                degree[footprints[pos]] += 1
            shares = [
                np.sum(area[footprints[pos]] / degree[footprints[pos]]) for pos in live
            ]
            area_score = rankdata(shares) / len(live)
            score = forecast_weight * rank_score + (1 - forecast_weight) * area_score
        else:
            score = rank_score
        # Resolve equal composite scores by original forecast rank. Remove below the
        # current median, independently of how far the pool is above its allowance.
        order = np.lexsort((live, -score))
        ranks = np.empty(len(live), dtype=int)
        ranks[order] = np.arange(len(live))
        live = live[ranks <= np.median(ranks)]
        yield "current-survivor median", live.copy()


def select_alerts(ordered_ids, distances_m):
    """Return block IDs in original forecast order. Distances are WGS84 centre distances."""
    ids = np.asarray(ordered_ids)
    distance = np.asarray(distances_m)
    if (
        ids.ndim != 1
        or len(np.unique(ids)) != len(ids)
        or distance.shape != (len(ids), len(ids))
    ):
        raise ValueError(
            "Expected unique ordered block IDs and their square distance matrix"
        )
    positions = np.arange(len(ids))
    for _, positions in stages(ids, distance, None, None, forecast_weight=1.0):
        pass
    return ids[positions]
