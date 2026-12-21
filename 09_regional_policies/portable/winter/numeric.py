"""Evaluate numeric histogram trees using fixed split thresholds and leaf values."""

from pathlib import Path

import numpy as np
from scipy.special import expit


class FrozenTrees:
    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as z:
            self.base = float(z["base"])
            self.feature_count = int(z["columns"])
            self.trees = z["nodes"]
            self.offsets = z["offsets"]

    def predict(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.feature_count:
            raise ValueError("Wrong policy model column count")
        score = np.full(len(X), self.base, dtype=np.float64)
        rows = np.arange(len(X))
        for start, end in zip(self.offsets, self.offsets[1:]):
            tree = self.trees[start:end]
            node = np.zeros(len(X), dtype=np.int32)
            active = rows
            while len(active):
                current = tree[node[active]]
                leaf = current["is_leaf"].astype(bool)
                active = active[~leaf]
                if not len(active):
                    break
                q = current[~leaf]
                value = X[active, q["feature_idx"]].astype(np.float64)
                left = np.where(
                    np.isnan(value),
                    q["missing_go_to_left"],
                    value <= q["num_threshold"],
                )
                node[active] = np.where(left, q["left"], q["right"])
            score += tree["value"][node]
        return score

    def predict_proba(self, X):
        p = expit(self.predict(X))
        return np.column_stack((1 - p, p))
