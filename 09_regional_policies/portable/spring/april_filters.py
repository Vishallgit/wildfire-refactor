"""Apply the accepted April regional filters using only forecast-time inputs."""

import math

import numpy as np
from scipy.sparse import tril
from scipy.stats import rankdata


def within(g, level):
    m = g.copy()
    m.data = m.data <= level
    m.eliminate_zeros()
    return m.tocsr()


def rank(x):
    ok = np.isfinite(x)
    r = np.full(len(x), np.nan)
    if ok.any():
        r[ok] = (rankdata(x[ok]) - 0.5) / ok.sum()
    return r


class Panel:
    def __init__(self, year, order, features, names, graph, percent):
        self.year = year
        self.ix = order["ix" + str(year)]
        self.ids = order["pool" + str(year)]
        self.cap = (
            len(self.ids) if len(self.ids) < 50 else percent * len(self.ids) // 100
        )
        self.v = dict(zip(names, features[str(year)].T, strict=True))
        self.g = within(graph[self.ix], 5)
        self.neighbours = self.g[:, self.ix]
        self.stronger = tril(within(graph[self.ix][:, self.ix], 3), k=-1, format="csr")

    def fields(self, pos):
        v = {k: val[pos] for k, val in self.v.items()}
        edges = self.g[pos]
        degree = edges.getnnz(axis=0)
        v["exclusive10"] = edges @ (degree == 1).astype(np.int32)
        v["shared10"] = edges @ np.divide(
            1.0, degree, out=np.zeros(len(degree)), where=degree > 0
        )
        v["shared_sites10"] = edges.getnnz(axis=1) - v["exclusive10"]
        v["exclusive_fraction"] = v["exclusive10"] / edges.getnnz(axis=1)
        a = np.zeros(len(self.ids), np.int32)
        a[pos] = 1
        v["nearby"] = (self.stronger @ a)[pos]
        local = self.neighbours[pos][:, pos]
        v["density10"] = local.getnnz(axis=1) - 1
        f = rank(v["forecast"])
        rank(v["seasonal"])
        p = rank(v["donor_propensity"])
        v["model_donor"] = 0.4 * f + 0.6 * p
        v["analog_mix"] = (
            0.35 * f
            + 0.35 * rank(v["climate_analog"])
            + 0.30 * rank(v["analog_footprint"])
        )
        v["edge_mix"] = 0.4 * f + 0.25 * p + 0.35 * rank(v["shared10"])
        v["relief"] = v["forecast"] - v["smoothed"]
        contrast = rank(f - (local @ f) / (v["density10"] + 1))
        v["local_peak"] = 0.6 * f + 0.4 * contrast
        return v


def predicates(values, terms):
    groups = {}
    for name, side, amount in terms:
        groups.setdefault(name, []).append((side, amount))
    out = {}
    for name, conditions in groups.items():
        x = values[name]
        finite = np.isfinite(x)
        percentiles = sorted(
            {
                q if side == "low" else 1 - q
                for side, q in conditions
                if side != "atleast"
            }
        )
        varied = finite.any() and np.ptp(x[finite]) > 0
        thresholds = (
            dict(zip(percentiles, np.quantile(x[finite], percentiles, method="linear")))
            if varied and percentiles
            else {}
        )
        for side, q in conditions:
            if side == "atleast":
                m = finite & (x >= q)
            elif not varied:
                m = np.zeros(len(x), bool)
            else:
                m = finite & (
                    (x <= thresholds[q]) if side == "low" else (x >= thresholds[1 - q])
                )
            out[name, side, q] = m
    return out


def apply(pos, table, rule, cap):
    conditions, guard = rule
    drop = np.logical_and.reduce([table[tuple(t)] for t in conditions])
    if guard is True and drop.sum() > math.ceil(0.3 * len(pos)):
        return pos
    if isinstance(guard, str) and guard.startswith("budget"):
        pct = int(guard[6:])
        if (len(pos) - int(drop.sum())) * 100 < pct * cap:
            return pos
    return pos[~drop]


def replay(panel, sequence):
    pos = np.arange(len(panel.ids), dtype=np.int32)
    for rule in sequence:
        if len(pos) > panel.cap:
            staged = predicates(panel.fields(pos), [tuple(t) for t in rule[0]])
            pos = apply(pos, staged, rule, panel.cap)
        yield pos


def select(
    year,
    ordered_ids,
    regional_positions,
    features,
    feature_names,
    graph,
    steps,
    percent,
):
    """Yield original candidate rank positions after each published stage."""
    ids = np.asarray(ordered_ids)
    positions = np.asarray(regional_positions)
    if ids.ndim != 1 or positions.shape != ids.shape or len(np.unique(ids)) != len(ids):
        raise ValueError("Expected a single ordered pool with unique block IDs")
    if features.shape != (len(ids), len(feature_names)):
        raise ValueError(
            "Features must follow the original pool and published column order"
        )
    order = {"pool" + str(year): ids, "ix" + str(year): positions}
    panel = Panel(year, order, {str(year): features}, feature_names, graph, percent)
    yield from replay(panel, steps)
