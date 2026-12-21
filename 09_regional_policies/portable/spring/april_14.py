"""Shared forecast-only cumulative filters for April Regions 14 and 17."""

from math import ceil

import numpy as np
from scipy.sparse import tril
from scipy.stats import rankdata


def annual_limit(n):
    return n if n < 50 else n // 100


def stages(ix, graph, area, recipe):
    """Yield original pool positions after each removal. Graph rows correspond to ix."""
    n = len(ix)
    limit = annual_limit(n)
    live = np.arange(n)
    if n <= limit:
        return
    if limit == 0:
        yield "zero allowance", live[:0]
        return
    local = graph[:, ix]
    for radius in recipe["radii_km"]:
        near = local[live][:, live].copy()
        near.data = (near.data <= radius).astype(np.uint8)
        near.eliminate_zeros()
        live = live[tril(near, k=-1, format="csr").getnnz(axis=1) == 0]
        yield f"weaker alert with a stronger neighbour within {radius} km", live.copy()
        if len(live) <= limit:
            return
    footprint = graph.copy()
    footprint.data = np.ones(footprint.nnz, dtype=np.int32)
    weight = recipe["forecast_weight"]
    while len(live) > limit:
        rank_score = np.arange(len(live), 0, -1, dtype=float)
        if weight < 1:
            edges = footprint[live]
            degree = edges.getnnz(axis=0)
            weights = np.divide(area, degree, out=np.zeros_like(area), where=degree > 0)
            shared_area = np.round(edges @ weights, 8)
            rank_score = weight * rank_score + (1 - weight) * rankdata(shared_area)
        # Ties follow the original frozen spatial rank. This threshold depends
        # only on the current group size and the shared stage settings.
        keep = min(len(live) - 1, ceil(recipe["survivor_percent"] * len(live) / 100))
        strongest = np.lexsort((live, -rank_score))[:keep]
        live = live[np.sort(strongest)]
        yield "current forecast and shared-area score", live.copy()


def select_alerts(regional_ids, ordered_positions, graph, area_km2, weight):
    """Use the sparse WGS84 graph: pool rows, region columns, edges up to 15 km."""
    ids = np.asarray(regional_ids)
    ix = np.asarray(ordered_positions, dtype=np.intp)
    area = np.asarray(area_km2, dtype=np.float64)
    if (
        ids.ndim != 1
        or ix.ndim != 1
        or area.shape != ids.shape
        or graph.shape != (len(ix), len(ids))
    ):
        raise ValueError(
            "Inconsistent regional IDs, ordered pool, area or graph dimensions"
        )
    if np.any(ix < 0) or np.any(ix >= len(ids)) or np.unique(ix).size != len(ix):
        raise ValueError("Expected unique regional positions in frozen forecast order")
    recipe = dict(radii_km=[10], forecast_weight=weight, survivor_percent=75)
    live = np.arange(len(ix))
    for _, live in stages(ix, graph, area, recipe):
        pass
    return ids[ix[live]]
