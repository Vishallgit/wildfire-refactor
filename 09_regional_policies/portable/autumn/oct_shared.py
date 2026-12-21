"""Midranks and the integer heap used by the October selectors."""

from heapq import heapify, heappop, heappush

import numpy as np
from numba import njit
from scipy.stats import rankdata


def rank(v):
    ok = np.isfinite(v)
    out = np.full(len(v), 0.5)
    if ok.any():
        out[ok] = (rankdata(v[ok]) - 0.5) / ok.sum()
    return out


def col(d, n):
    return d["X"][:, d["names"].index(n)]


@njit
def peel(ptr, ix, ncolumns, exact, cover, scale):
    n = len(exact)
    counts = np.zeros(ncolumns, np.int32)
    owners = np.zeros(ncolumns, np.int32)
    for i in range(n):
        for k in range(ptr[i], ptr[i + 1]):
            j = ix[k]
            counts[j] += 1
            owners[j] ^= i
    cost = exact.copy()
    for j in range(ncolumns):
        if counts[j] == 1:
            cost[owners[j]] += scale * cover[j]
    heap = [(cost[i], -i) for i in range(n)]
    heapify(heap)
    result = np.empty(n, np.int32)
    for k in range(n):
        while True:
            value, neg = heappop(heap)
            i = -neg
            if value == cost[i]:
                break
            heappush(heap, (cost[i], neg))
        result[n - 1 - k] = i
        for e in range(ptr[i], ptr[i + 1]):
            j = ix[e]
            counts[j] -= 1
            owners[j] ^= i
            if counts[j] == 1:
                cost[owners[j]] += scale * cover[j]
    return result
