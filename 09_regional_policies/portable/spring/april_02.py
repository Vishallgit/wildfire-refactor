"""Replay the accepted Region 2 selection using forecast-time data only."""

import numpy as np


def select(pool_ids, positions, features, graph):
    """Return original rank positions surviving each filter, in forecast order."""
    size = len(pool_ids)
    if size < 50:
        all_positions = np.arange(size)
        return all_positions, all_positions.copy()
    forecast, history, seasonal = np.asarray(features)[:, :3].T
    if len(forecast) != size or not np.isfinite([forecast, history, seasonal]).all():
        raise ValueError("Expected three finite, aligned forecast-time scores")
    if len(np.unique(pool_ids)) != size or len(np.unique(positions)) != size:
        raise ValueError("Expected distinct original alerts")
    eligible = (
        (forecast <= np.quantile(forecast, 0.35))
        & (seasonal <= np.quantile(seasonal, 0.45))
        & (history <= np.quantile(history, 0.65))
    )
    original = np.zeros(graph.shape[1], bool)
    original[positions] = True
    stages = (
        (5, eligible, 0.5 * forecast + 0.5 * seasonal, np.ones(graph.shape[1], bool)),
        (4, np.ones(size, bool), 0.7 * forecast + (1 - 0.7) * seasonal, original),
    )
    alive = np.ones(size, bool)
    cap = size // 4
    count = size
    selections = []
    for distance_bin, gate, priority, protected in stages:
        neighbours = graph[positions].tocsr()
        neighbours.data = neighbours.data <= distance_bin
        neighbours.eliminate_zeros()
        support = neighbours[alive].getnnz(axis=0)
        candidates = np.flatnonzero(alive & gate)
        for j in candidates[np.lexsort((pool_ids[candidates], priority[candidates]))]:
            if count <= cap:
                break
            cells = neighbours.indices[neighbours.indptr[j] : neighbours.indptr[j + 1]]
            if np.any(protected[cells] & (support[cells] == 1)):
                continue
            alive[j] = False
            support[cells] -= 1
            count -= 1
        selections.append(np.flatnonzero(alive))
    return tuple(selections)
