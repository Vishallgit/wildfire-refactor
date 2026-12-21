import numpy as np
from scipy.stats import rankdata

from . import june_branches as branches


def features(t, ds):

    positions = {int(block): i for i, block in enumerate(t.dom)}
    for d in ds.values():
        indices = np.array([positions[int(block)] for block in d["ids"]])
        mask = np.zeros(len(t.dom), dtype=bool)
        mask[indices] = True
        columns = [d["x"]]
        for sigma in (2, 6):
            smooth, contrast = ([], [])
            for raw in d["x"].T:
                full = np.zeros(len(t.dom))
                full[indices] = raw
                local = t.smooth(full, sigma, mask)[indices]
                smooth.append(rankdata(local) / len(raw))
                contrast.append(rankdata(raw - local) / len(raw))
            columns.extend([np.column_stack(smooth), np.column_stack(contrast)])
        quantiles = np.column_stack(columns).T
        d["log"] = np.log(np.maximum(quantiles, 0.001))
        d["reverse_log"] = np.log(np.maximum(1 - quantiles, 0.001))
    return ds


def score(d, rule):
    values = np.zeros(len(d["ids"]))
    for field, weight in rule:
        source = d["log"] if weight > 0 else d["reverse_log"]
        values += abs(weight) * source[field]
    return np.round(values, 10)


def select(d, parts):
    subsets = []
    for p in parts:
        values = score(d, p["fields"])
        order = np.argsort(-values, kind="stable")
        subsets.append(
            branches.band_from_order(values, order, d["cap"] * p["share"] // 100)
        )
    return d["ids"][np.unique(np.concatenate(subsets))]
