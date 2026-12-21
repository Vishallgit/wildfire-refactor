"""Region 2 uses environment scores and marginal reach."""

from heapq import heapify, heappop, heappush

import numpy as np
from numba import njit
from scipy.stats import rankdata

from .common import booster
from .oct_shared import col


def rank(x):
    ok = np.isfinite(x)
    result = np.full(len(x), 0.5, dtype="f4")
    if ok.any():
        result[ok] = (rankdata(x[ok]) - 0.5) / ok.sum()
    return result


FUSIONS = {
    "spatial": (100, 0, 0),
    "spatial80": (80, 20, 0),
    "balanced": (50, 30, 20),
    "environment": (20, 20, 60),
    "learned90": (10, 90, 0),
}


def scores(d):
    y = d["y"]
    p = d["pool"]
    env = col(d, "environmental_risk")
    sp = col(d, "spatial_logit")[p]
    if y == 2021:
        exact = env[p]
        owners = env[p]
        domain = env
    else:
        receipt = d["auxiliary"][f"models_{y}"]
        assert receipt["fit_years"] == list(range(2021, y))
        fields = [d["names"].index(n) for n in receipt["fields"]]
        x = d["X"][p][:, fields]

        def pred(role):
            path = f"{role}_{y}"

            return booster(10, d["region"], path).predict(x, num_threads=2)

        exact = pred("own")
        owners = pred("owners")
        cf = d["auxiliary"][f"model_{y}"]
        cfpath = f"model_{y}"
        assert cf["years"] == list(range(2021, y))
        xx = d["X"][:, [d["names"].index(n) for n in cf["features"]]]
        domain = booster(10, d["region"], cfpath).predict(xx, num_threads=2)

    def integer_rank(v):
        return np.rint(rank(v) * 1000000.0).astype("i8")

    own = {
        name: w[0] * integer_rank(sp) + w[1] * integer_rank(exact) + w[2] * integer_rank(env[p])
        for name, w in FUSIONS.items()
    }
    risk = np.maximum(1, np.rint(1000000.0 * (0.7 * domain + 0.3 * env)).astype("i8"))
    assert np.isfinite(env).all() and np.isfinite(domain).all()
    return (own, integer_rank(owners), risk)


@njit
def greedy(indptr, indices, fixed, risk, owner_score, ids, exact_order, quota, k):
    n = len(ids)
    covered = fixed.copy()
    taken = np.zeros(n, np.bool_)
    seq = np.empty(k, np.int32)
    quality = np.empty(n, np.int64)
    for i, idx in enumerate(exact_order):
        quality[idx] = n - i
    for step in range(quota):
        i = exact_order[step]
        seq[step] = i
        taken[i] = True
        for j in indices[indptr[i] : indptr[i + 1]]:
            covered[j] = True
    heap = [(np.int64(0), np.int64(0), np.int64(0), np.int64(0), np.int64(0)) for _ in range(0)]
    for i in range(n):
        if taken[i]:
            continue
        gain = np.int64(0)
        for j in indices[indptr[i] : indptr[i + 1]]:
            if not covered[j]:
                gain += risk[j]
        heap.append(
            (-gain, -owner_score[i] if gain > 0 else np.int64(0), -quality[i], ids[i], np.int64(i))
        )
    heapify(heap)
    for step in range(quota, k):
        while True:
            old, _, __, gid, i = heappop(heap)
            gain = np.int64(0)
            for j in indices[indptr[i] : indptr[i + 1]]:
                if not covered[j]:
                    gain += risk[j]
            if -old == gain:
                break
            heappush(heap, (-gain, -owner_score[i] if gain > 0 else np.int64(0), -quality[i], gid, i))
        seq[step] = i
        taken[i] = True
        for j in indices[indptr[i] : indptr[i + 1]]:
            covered[j] = True
    return seq


def apply(d, signals, fusion, core):
    own, owners, risk = signals
    p = d["pool"]
    k = d["limit"]
    ids = d["ids"][p]
    order = np.lexsort((ids, -own[fusion]))
    quota = k * core // 100
    if quota == k:
        return order[:k].copy()
    g = d["g"]
    seq = greedy(g.indptr, g.indices, d["fixed"], risk, owners, ids, order, quota, k)
    assert len(np.unique(seq)) == k and np.array_equal(seq[:quota], order[:quota])
    return seq
