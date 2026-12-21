"""Predict with the fixed numeric histogram-boosting trees from May."""

from pathlib import Path

import numpy as np
from scipy.special import expit

from selection import check_file

MODEL_SHA = "ccb446fc05289d91fc75d8efc9771ce8d436b92120e50a813027e0d665ee5c3c"


def probabilities(region, number, x):
    key = f"R{region:02}_{number}"
    path = check_file(Path(__file__).with_name("may_trees.npz"), MODEL_SHA)
    with np.load(path, allow_pickle=False) as data:
        trees = data[key]
        scores = np.full(len(x), data[key + "_bias"].item(), dtype=np.float64)
    # Each split follows <= or, for missing values, its learned default direction.
    rows = np.arange(len(x))
    for tree in trees:
        idx = np.zeros(len(x), np.int32)
        left, right = tree[:, 4].astype(np.int32), tree[:, 5].astype(np.int32)
        column = tree[:, 1].astype(np.int32)
        for _ in range(len(tree)):
            branch = tree[idx, 6] == 0
            if not branch.any():
                break
            at = rows[branch]
            node = idx[at]
            value = x[at, column[node]].astype(np.float64)
            go_left = np.where(
                np.isnan(value), tree[node, 3] != 0, value <= tree[node, 2]
            )
            idx[at] = np.where(go_left, left[node], right[node])
        else:
            raise ValueError("Invalid fitted May tree")
        scores += tree[idx, 0]
    return expit(scores)
