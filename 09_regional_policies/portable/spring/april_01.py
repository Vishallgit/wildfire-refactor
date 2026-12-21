"""Apply the accepted April Region 1 policy to an ordered original 10x forecast pool.

Inputs are forecast-time feature vectors on the same ranked IDs, canonical row
positions, and the frozen inclusive WGS84 distance-bin graph on the region.
Returns stage-one and final positions in original forecast rank order.
"""

import numpy as np


def select(ids, canonical_positions, columns, regional_graph):
    ids = np.asarray(ids)
    original = np.arange(len(ids))
    if len(ids) < 50:
        return original, original.copy()
    if len(np.unique(ids)) != len(ids) or len(canonical_positions) != len(ids):
        raise ValueError("Expected distinct aligned regional fragments")
    cap = len(ids) * 6 // 100
    forecast = np.asarray(columns["forecast"])
    history = np.asarray(columns["history"])
    if not np.isfinite(forecast).all() or not np.isfinite(history).all():
        raise ValueError("Expected the frozen finite forecast and history scores")
    priority = (
        0.30 * forecast
        + (1 - 0.30) * history
        - 0.25 * (np.asarray(columns["recurrence"]) - np.asarray(columns["smooth5"]))
    )
    graph = regional_graph[canonical_positions].tocsr()
    protected = np.zeros(graph.shape[1], dtype=bool)
    high = (forecast >= np.quantile(forecast, 0.55)) | (
        history >= np.quantile(history, 0.55)
    )
    protected[canonical_positions[high]] = True
    entry_gate = (forecast <= np.median(forecast)) & (history <= np.median(history))
    if np.ptp(forecast) == 0 or np.ptp(history) == 0:
        entry_gate[:] = False
    alive = np.ones(len(ids), dtype=bool)
    count = len(ids)
    stages = []
    for max_bin, eligible, score, protect in [
        (5, entry_gate, forecast, np.ones(graph.shape[1], dtype=bool)),
        (4, np.ones(len(ids), dtype=bool), priority, protected),
    ]:
        neighbours = graph.copy()
        neighbours.data = (neighbours.data <= max_bin).astype(np.uint8)
        neighbours.eliminate_zeros()
        support = np.asarray(neighbours[alive].getnnz(axis=0))
        visit = np.flatnonzero(alive & eligible & np.isfinite(score))
        for j in visit[np.lexsort((ids[visit], score[visit]))]:
            if count <= cap:
                break
            cells = neighbours.indices[neighbours.indptr[j] : neighbours.indptr[j + 1]]
            if np.any(protect[cells] & (support[cells] == 1)):
                continue
            alive[j] = False
            support[cells] -= 1
            count -= 1
        stages.append(np.flatnonzero(alive))
    return tuple(stages)
