"""Deterministic national greedy set cover and two-for-one improvements."""

from time import perf_counter

import numpy as np
from numba import njit

_MAX_ID = 2**31 - 1


@njit(cache=True)
def _sift_down(heap, root, length):
    item = heap[root]
    child = 2 * root + 1
    while child < length:
        if child + 1 < length and heap[child + 1] > heap[child]:
            child += 1
        if heap[child] <= item:
            break
        heap[root] = heap[child]
        root = child
        child = 2 * root + 1
    heap[root] = item


@njit(cache=True)
def _update(ptr, ix, degree, owners, private, row, delta):
    # XOR tracks all owners of a target. When only one remains it gives that
    # row directly, so swaps need no full rebuild of target ownership.
    for k in range(ptr[row], ptr[row + 1]):
        t = ix[k]
        if degree[t] == 1:
            private[owners[t]] -= 1
        owners[t] ^= row
        degree[t] += delta
        if degree[t] == 1:
            private[owners[t]] += 1


@njit(cache=True)
def _prune(ptr, ix, degree, owners, private, chosen, order, stats):
    for j in range(stats[1] + stats[3] - 1, -1, -1):
        row = order[j]
        if chosen[row] and private[row] == 0:
            chosen[row] = False
            stats[2] += 1
            _update(ptr, ix, degree, owners, private, row, -1)


@njit(cache=True)
def _greedy(ptr, ix, degree, owners, private, chosen, order, stats):
    # Packed keys rank more uncovered targets first, then lower row indices.
    heap = np.empty(len(chosen), dtype=np.int64)
    length = 0
    for row in range(len(chosen)):
        start, stop = ptr[row], ptr[row + 1]
        previous = -1
        for k in range(start, stop):
            t = ix[k]
            if t <= previous or t >= len(degree):
                raise ValueError("Expected unique ascending in-range targets per row")
            previous = t
        if start < stop:
            heap[length] = ((stop - start) << 32) + (_MAX_ID - row)
            length += 1
    for i in range(length // 2 - 1, -1, -1):
        _sift_down(heap, i, length)

    missing = len(degree)
    while missing and length:
        key = heap[0]
        row = _MAX_ID - (key & _MAX_ID)
        gain = 0
        for k in range(ptr[row], ptr[row + 1]):
            gain += degree[ix[k]] == 0
        stats[4] += 1
        if gain and gain != key >> 32:
            # Scores only decrease. Replace the top in place, then sift down.
            heap[0] = (gain << 32) + (_MAX_ID - row)
        else:
            length -= 1
            heap[0] = heap[length]
            if gain:
                chosen[row] = True
                order[stats[1]] = row
                stats[1] += 1
                missing -= gain
                _update(ptr, ix, degree, owners, private, row, 1)
        if length:
            _sift_down(heap, 0, length)
    if missing:
        raise ValueError("Candidate pool cannot cover every target")
    _prune(ptr, ix, degree, owners, private, chosen, order, stats)


@njit(cache=True)
def _replaceable(ptr, ix, degree, owners, private, hits, touched, eligible, row):
    # Count how many private targets of each incumbent this row could cover.
    nt = 0
    for k in range(ptr[row], ptr[row + 1]):
        t = ix[k]
        if degree[t] == 1:
            r = owners[t]
            if hits[r] == 0:
                touched[nt] = r
                nt += 1
            hits[r] += 1

    # Keep the first 16 by row ID regardless of target order.
    size = 0
    for i in range(nt):
        r = touched[i]
        if hits[r] == private[r] and (size < 16 or r < eligible[15]):
            j = min(size, 15)
            while j and eligible[j - 1] > r:
                eligible[j] = eligible[j - 1]
                j -= 1
            eligible[j] = r
            size = min(size + 1, 16)
        hits[r] = 0
    return size


@njit(cache=True)
def _pair_ok(ptr, ix, degree, owners, a, b, c):
    # Both rows' private targets are already covered by c. Only targets
    # covered by exactly a and b could be lost when both rows are removed.
    for k in range(ptr[a], ptr[a + 1]):
        t = ix[k]
        if degree[t] == 2 and owners[t] == (a ^ b):
            lo, hi = ptr[c], ptr[c + 1]
            while lo < hi:
                mid = (lo + hi) // 2
                if ix[mid] < t:
                    lo = mid + 1
                else:
                    hi = mid
            if lo == ptr[c + 1] or ix[lo] != t:
                return False
    return True


@njit(cache=True)
def _batch(
    ptr, ix, degree, owners, private, chosen, order, stats, hits, touched, start, stop
):
    eligible = np.empty(16, dtype=np.int32)
    for c in range(start, stop):
        if chosen[c] or ptr[c] == ptr[c + 1]:
            continue
        stats[5] += 1
        size = _replaceable(
            ptr, ix, degree, owners, private, hits, touched, eligible, c
        )
        swapped = False
        for i in range(size - 1):
            for j in range(i + 1, size):
                a, b = eligible[i], eligible[j]
                if not _pair_ok(ptr, ix, degree, owners, a, b, c):
                    continue
                chosen[c] = True
                chosen[a] = chosen[b] = False
                order[stats[1] + stats[3]] = c
                stats[3] += 1
                _update(ptr, ix, degree, owners, private, c, 1)
                _update(ptr, ix, degree, owners, private, a, -1)
                _update(ptr, ix, degree, owners, private, b, -1)
                _prune(ptr, ix, degree, owners, private, chosen, order, stats)
                swapped = True
                break
            if swapped:
                break


@njit(cache=True)
def _check(ptr, ix, chosen, degree):
    degree.fill(0)
    for row in range(len(chosen)):
        if chosen[row]:
            for k in range(ptr[row], ptr[row + 1]):
                degree[ix[k]] += 1
    for count in degree:
        if count == 0:
            raise ValueError("Selected cells lost coverage")


def initial_cover(indptr, indices, n_targets, seconds=90.0):
    """Select candidate rows of a CSR graph. None runs swaps until convergence."""
    ptr = np.asarray(indptr)
    ix = np.asarray(indices)
    n = len(ptr) - 1 if ptr.ndim == 1 else -1
    if (
        not isinstance(n_targets, (int, np.integer))
        or not 0 <= n_targets <= _MAX_ID
        or not 0 <= n <= _MAX_ID
        or ptr.dtype.kind not in "iu"
        or ptr[0] != 0
        or ix.ndim != 1
        or ptr[-1] != ix.size
        or np.any(ptr[1:] < ptr[:-1])
        or (ix.size and ix.dtype.kind not in "iu")
    ):
        raise ValueError("Invalid set cover CSR graph")
    if seconds is not None and (not np.isfinite(seconds) or seconds < 0):
        raise ValueError("Invalid improvement time limit")
    if ix.dtype != np.int32 and ix.size and (ix.min() < 0 or ix.max() >= n_targets):
        raise ValueError("Invalid set cover target ID")
    ptr = ptr.astype(np.int64, copy=False)
    ix = ix.astype(np.int32, copy=False)
    chosen = np.zeros(n, dtype=bool)
    degree = np.zeros(n_targets, dtype=np.int32)
    owners = np.zeros(n_targets, dtype=np.int32)
    private = np.zeros(n, dtype=np.int32)
    # Each swap appends one entry and reduces the selection by at least one.
    order = np.empty(2 * n, dtype=np.int32)
    stats = np.zeros(6, dtype=np.int64)
    args = (ptr, ix, degree, owners, private, chosen, order, stats)
    _greedy(*args)
    timed_out = False
    if n > 2 and n_targets and seconds != 0:
        hits = np.zeros(n, dtype=np.int32)
        touched = np.empty(n, dtype=np.int32)
        _batch(*args, hits, touched, 0, 0)  # Compile outside the improvement budget.
        deadline = perf_counter() + seconds if seconds is not None else np.inf
        while True:
            previous = stats[3]
            for start in range(0, n, 2048):
                if perf_counter() >= deadline:
                    timed_out = True
                    break
                _batch(*args, hits, touched, start, min(start + 2048, n))
            if timed_out or stats[3] == previous:
                break
    _check(ptr, ix, chosen, degree)
    return chosen, {
        "selected": int(chosen.sum()),
        "greedy": int(stats[1]),
        "redundant_deletions": int(stats[2]),
        "swaps": int(stats[3]),
        "heap_recalculations": int(stats[4]),
        "candidates_tested": int(stats[5]),
        "timed_out": timed_out,
    }
