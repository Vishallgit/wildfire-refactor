"""April Region 3's accepted three-stage rule on a frozen 20x pool."""

import math

import numpy as np
from scipy.stats import rankdata


def percentile(values):
    return (rankdata(values, method="average") - 0.5) / len(values)


def neighbourhood(graph, positions, max_bin):
    edges = graph[positions].tocsr()
    edges.data = edges.data <= max_bin
    edges.eliminate_zeros()
    return edges


def remove_redundant(edges, alive, order, limit):
    support = edges[alive].getnnz(axis=0)
    count = int(alive.sum())
    for j in order:
        if count <= limit:
            break
        if not alive[j]:
            continue
        cells = edges.indices[edges.indptr[j] : edges.indptr[j + 1]]
        if np.all(support[cells] > 1):
            alive[j] = False
            support[cells] -= 1
            count -= 1


def select(ids, positions, features, graph, climate, activity_mean):
    """Return original forecast-rank positions of survivors after each stage."""
    size = len(ids)
    if size < 50:
        return tuple(np.arange(size) for _ in range(3))
    forecast, seasonal = features[:, 0], features[:, 2]
    cap = size // 50
    all_positions = np.arange(size)
    alive = np.ones(size, bool)
    edges10 = neighbourhood(graph, positions, 5)
    eligible = np.flatnonzero(
        (all_positions >= math.ceil(4 * activity_mean))
        & (seasonal <= np.median(seasonal))
    )
    score = 0.5 * forecast + 0.5 * seasonal
    first_order = eligible[np.lexsort((ids[eligible], score[eligible]))]
    remove_redundant(edges10, alive, first_order, cap)
    stage_one = np.flatnonzero(alive)

    if "archived_cost" in climate:
        # Historical comparisons use precomputed weather risk costs for both stages.
        # For new issues, compute the full precision ranking from January conditions.
        priority = risk_cost = climate["archived_cost"]
    else:
        vegetation, vegetation_anomaly = climate["kndvi"]
        rain_anomaly = climate["precipitation"][1]
        moisture_anomaly = climate["awra_sd"][1]
        dryness = (2 - rain_anomaly[positions] - moisture_anomaly[positions]) / 2
        fuel = (vegetation[positions] + vegetation_anomaly[positions]) / 2
        priority = percentile(0.4 * percentile(seasonal) + 0.3 * dryness + 0.3 * fuel)
        risk_cost = np.rint(10000 * np.exp(3 * (priority - 0.5))).astype(np.int64)
    remove_redundant(
        edges10, alive, np.lexsort((ids, priority)), max(cap, round(0.55 * size))
    )
    stage_two = np.flatnonzero(alive)

    edges8 = neighbourhood(graph, positions, 4)
    support = edges8[alive].getnnz(axis=0)

    count = len(stage_two)
    while count > cap:
        cost = risk_cost + 500 * (edges8 @ (support == 1).astype(np.int32))
        survivors = np.flatnonzero(alive)
        lowest = survivors[cost[survivors] == cost[survivors].min()]
        j = lowest[np.argmin(ids[lowest])]
        cells = edges8.indices[edges8.indptr[j] : edges8.indptr[j + 1]]
        support[cells] -= 1
        alive[j] = False
        count -= 1
    return stage_one, stage_two, np.flatnonzero(alive)
