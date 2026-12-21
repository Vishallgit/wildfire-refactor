"""Apply the final May region 18 portfolio."""

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata

from .portfolio import Portfolio


def annual_cap(size):
    return (3 * size) // 100


class Selector:
    def __init__(self, issue):
        self.model = Portfolio(issue)
        self.ids = self.model.ids
        self.pool = self.model.pool
        self.analogs = issue["analogue_scores.npz"]
        self.analognames = self.analogs["names"].tolist()
        self.columns = {}
        self.neighborhoods = {}
        self.weights = {}
        self.prior_orders = {}
        for y in issue["years"]:
            self.model.matrix(y)

    def column(self, y, name):
        if name in self.model.names:
            return self.model.matrix(y)[:, self.model.names.index(name)]
        if (y, name) not in self.columns:
            v = self.analogs[f"{name}_{y}"]
            self.columns[y, name] = logit(
                np.clip((rankdata(v) - 0.5) / len(v), 0.0001, 0.9999)
            )
        return self.columns[y, name]

    def order(self, y, spec, count, replay=False):
        model, pool = self.model, self.pool[y]
        if spec["kind"] == "extend_prior":
            key = (y, replay)
            if key not in self.prior_orders:
                previous = spec["previous"]
                old_budget = len(pool) // 100
                active = Selector.choose(
                    self, y, previous["portfolio"], replay, budget=old_budget
                )
                for swap in previous["exchanges"]:
                    removed = drop_order(self, y, active, swap["drop"])
                    offered = self.order(y, swap["offer"], old_budget, replay)
                    active = replace(pool, active, removed, offered, swap["sixteenths"])
                self.prior_orders[key] = np.r_[active, pool[~np.isin(pool, active)]]
            return self.prior_orders[key][:count]
        if spec["kind"] == "incumbent":
            selected = model.choose(y, spec["rule"], replay=replay)
            if count <= len(selected):
                return selected[:count]
            expanded = model.choose(
                y, spec["rule"], replay=replay, budget=annual_cap(len(pool))
            )
            ranked = np.r_[selected, expanded[~np.isin(expanded, selected)]]
            return np.r_[ranked, pool[~np.isin(pool, ranked)]][:count]
        if spec["kind"] == "old_stream":
            from json import dumps

            order = model.stream(y, dumps(spec["stream"], sort_keys=True), replay)
            return pool[order[:count]]
        score = sum(w * self.column(y, name) for name, w in spec["terms"])
        if spec["kind"] == "rank":
            return pool[model.top(y, score, count, replay)]

        if y not in self.neighborhoods:
            self.neighborhoods[y] = model.graph[pool].tocsr()
        neighbors = self.neighborhoods[y]
        base = expit(score)
        source = spec["hazard"]
        if (y, source) not in self.weights:
            if source == "forecast":
                v = model.data[f"scores_{y}"]
            elif source == "history":
                v = model.data["local_history"]
            else:
                v = model.propensity[f"model{source}_{y}"]
            rank = (rankdata(v) - 0.5) / len(v)
            self.weights[y, source] = np.exp(9 * (rank - 1))
        hazard = self.weights[y, source].copy()
        initial_gain = neighbors @ hazard
        gain_scale = max(float(initial_gain.max()), 1.0e-10)
        gain = initial_gain.copy()
        exact_reward = base**4

        selected = []
        used = np.zeros(len(pool), bool)
        reverse = neighbors.tocsc()
        mix = spec["coverage_weight"]
        canonical = self.ids[pool]
        for i in range(count):
            utility = (1 - mix) * exact_reward + mix * gain / gain_scale
            utility[used] = -np.inf
            tied = np.flatnonzero(utility == utility.max())
            best = tied[np.argmin(canonical[tied])]
            selected.append(pool[best])
            used[best] = True
            cells = neighbors.indices[
                neighbors.indptr[best] : neighbors.indptr[best + 1]
            ]
            for cell in cells[hazard[cells] > 0]:
                affected = reverse.indices[
                    reverse.indptr[cell] : reverse.indptr[cell + 1]
                ]
                gain[affected] -= hazard[cell]
            hazard[cells] = 0.0
        return np.asarray(selected, dtype=int)

    def choose(self, y, rule, replay=False, budget=None):
        pool = self.pool[y]
        cap = annual_cap(len(pool)) if budget is None else budget
        keep = np.zeros(len(self.ids), bool)
        for spec, units in rule["allocations"]:
            keep[self.order(y, spec, cap * units // 16, replay)] = True
        retained = int(keep.sum())
        for idx in self.order(y, rule["fill"], cap, replay):
            if retained == cap:
                break
            if not keep[idx]:
                keep[idx] = True
                retained += 1
        return pool[keep[pool]]


def specifications(selector, previous):
    yield dict(kind="incumbent", rule=previous)
    for stream in previous["streams"]:
        yield dict(kind="old_stream", stream=stream)
    for name in selector.analognames + selector.model.names:
        yield dict(kind="rank", terms=[[name, 1]])
        if name.startswith(("anomaly_", "contrast_")) or name in selector.model.names:
            yield dict(kind="rank", terms=[[name, -1]])
    for name in selector.analognames:
        for companion in (
            "forecast",
            "propensity0",
            "contrast_forecast",
            "tsf",
            "local_history",
        ):
            for weight in (0.35, 1.5):
                yield dict(kind="rank", terms=[[name, 1], [companion, weight]])
    for name in (
        "forecast",
        "history",
        "propensity0",
        "propensity1",
        "tsf",
        "near_tsf_change",
        "kernel_water_1_50_3",
        "kernel_vegetation_0_50_16",
        "kernel_levels_1_180_48",
    ):
        for hazard in ("forecast", "history", 0):
            for weight in (0.25, 0.75, 0.95):
                yield dict(
                    kind="coverage",
                    terms=[[name, 1]],
                    hazard=hazard,
                    coverage_weight=weight,
                )


def drop_order(selector, y, active, spec):
    """Greedy removals updating how many modeled centres would lose their last alert."""
    model = selector.model
    ids = model.ids[active]
    graph = model.graph[active].tocsr()
    counts = np.asarray(graph.sum(axis=0)).ravel()
    inverse = graph.tocsc()
    field = spec["protect"]
    pool = selector.pool[y]
    index = np.empty(len(model.ids), int)
    index[pool] = np.arange(len(pool))
    forecast = selector.column(y, field)[index[active]]
    quality = (rankdata(forecast) - 0.5) / len(active)
    weights = (
        1.0 + (rankdata(model.propensity[f"model0_{y}"]) / len(model.ids)) ** 6 * 8
    )
    loss = graph @ (weights * (counts == 1))
    scale = max(1.0, max(graph @ weights))
    removed = np.zeros(len(active), bool)
    priority = []
    for _ in range(len(active) // 2):
        cost = quality + spec["redundancy"] * loss / scale
        cost[removed] = np.inf
        tied = np.flatnonzero(cost == cost.min())
        chosen = tied[np.argmin(ids[tied])]
        priority.append(active[chosen])
        removed[chosen] = True
        cells = graph.indices[graph.indptr[chosen] : graph.indptr[chosen + 1]]
        for cell in cells[counts[cells] == 2]:
            neighbors = inverse.indices[inverse.indptr[cell] : inverse.indptr[cell + 1]]
            loss[neighbors] += weights[cell]
        counts[cells] -= 1
    return np.array(priority, dtype=int)


def replace(pool, active, removed, offered, units):
    adds = offered[~np.isin(offered, active)]
    count = min(len(active) * units // 16, len(adds), len(removed))
    members = set(active) - set(removed[:count])
    members.update(adds[:count])
    assert len(members) == len(active)
    return pool[np.isin(pool, list(members))]


class ExchangeSelector(Selector):
    def choose(self, y, rule, replay=False):
        active = super().choose(y, rule["portfolio"], replay)
        for swap in rule["exchanges"]:
            remove = drop_order(self, y, active, swap["drop"])
            offer = self.order(y, swap["offer"], len(active), replay)
            active = replace(self.pool[y], active, remove, offer, swap["sixteenths"])
        return active


def apply(issue, policy):
    model = ExchangeSelector(issue)

    (year,) = issue["years"]
    selected = model.choose(year, policy["selection_rule"], replay=True)
    return model.ids[selected].astype("<i8")
