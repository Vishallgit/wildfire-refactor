"""National block-group selection for January–November. Input X is a percentile panel."""

import numpy as np


def _rank(ids, x, mask, weights, *, row_sum=False):
    idx = np.flatnonzero(mask)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (8,) or not np.isfinite(weights).all():
        raise ValueError("Expected eight national ranking weights")
    # September through November used NumPy's row reduction. Changing the
    # summation order can alter the winner when two scores differ by one ULP.
    score = np.sum(x[idx] * weights, axis=1) if row_sum else x[idx] @ weights
    return idx[np.lexsort((ids[idx], -score))]


def _groups(ids, policy, x, split, *, row_sum=False):
    yield "original_only", ~policy
    if split is None:
        yield "policy", policy
        return
    if split in ("tile3", "tile5"):
        # A tile is anchored at the national grid origin, unlike density windows.
        width = int(split[-1])
        ranked = _rank(ids, x, policy, [0, 2, 0, 0, 0, 3, -1, 1], row_sum=row_sum)
        row, col = np.divmod(ids[ranked], 2250)
        key = (row // width) * 2250 + col // width
        first = np.unique(key, return_index=True)[1]
        a = np.zeros(len(ids), dtype=bool)
        a[ranked[first]] = True
    elif split == "agreement":
        a = x[:, 7] > 0
    elif split == "activity":
        a = x[:, 1] >= 0.5
    elif split == "rain":
        a = x[:, 3] >= 0.5
    else:
        raise ValueError(f"Unknown national grouping {split}")
    yield "policy_a", policy & a
    yield "policy_b", policy & ~a


def select(month, ids, policy_bool, X, recipe):
    """Return unique, sorted global IDs and a checkable account of every quota."""
    ids = np.asarray(ids)
    policy = np.asarray(policy_bool)
    x = np.asarray(X, dtype=np.float64)
    if month not in range(1, 12) or recipe["month"] != month:
        raise ValueError("Wrong national recipe for this month")
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or np.any(ids[1:] <= ids[:-1])
        or np.any(ids < 0)
        or np.any(ids >= 1700 * 2250)
        or policy.shape != ids.shape
        or policy.dtype.kind != "b"
        or x.shape != (len(ids), 8)
        or not np.isfinite(x).all()
        or np.any((x < 0) | (x > 1))
        or np.any((x[:, 7] != 0) & (x[:, 7] != 1))
        or np.any((x[:, 7] == 1) & ~policy)
    ):
        raise ValueError("Invalid or unordered national ranking panel")
    ids = ids.astype(np.int64, copy=False)
    references = {
        "union": len(ids),
        "policy": int(policy.sum()),
        "original": int((~policy).sum() + x[:, 7].sum()),
    }
    trace = {}
    keep = []
    row_sum = month >= 9
    for key, mask in _groups(ids, policy, x, recipe.get("split"), row_sum=row_sum):
        rule = recipe[key]
        order = _rank(ids, x, mask, rule["weights"], row_sum=row_sum)
        basis = rule["budget_reference"]
        reference = len(order) if basis == "own" else references[basis]
        bp = rule["keep_bp"]
        if type(bp) is not int or not 0 <= bp <= 10000:
            raise ValueError("Invalid retention limit in basis points")
        budget = reference * bp // 10000
        chosen = ids[order[:budget]]
        keep.append(chosen)
        trace[key] = dict(
            available=len(order),
            basis=basis,
            reference=reference,
            basis_points=bp,
            budget=budget,
            kept=len(chosen),
        )
    return np.sort(np.concatenate(keep)), dict(references=references, groups=trace)
