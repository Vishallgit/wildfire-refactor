"""Apply the final May region 27 portfolio."""

import json
from contextlib import nullcontext

import numpy as np
from scipy.special import logit

from .portfolio import Forecast, Portfolio, percentile


class AnalogForecast(Portfolio):
    def __init__(self, issue):
        super().__init__(issue)
        for y in issue["years"]:
            Forecast.matrix(self, y)
        with nullcontext(issue["ANALOG_SCORES.npz"]) as archive:
            raw_names = [
                n
                for n in archive["names"].tolist()
                if n.startswith("climatology_")
                or n.endswith(("_0.5_1.0", "_2.0_1.0", "_3", "_8"))
            ]
            for y in issue["years"]:
                addition = {}
                for n in raw_names:
                    value = percentile(archive[f"{n}_{y}"])
                    smoothed = self.smooth(value)
                    for label, column in [
                        (n, value),
                        ("near_" + n, smoothed),
                        ("contrast_" + n, value - smoothed),
                    ]:
                        addition[label] = logit(
                            np.clip(percentile(column[self.pool[y]]), 0.0001, 0.9999)
                        )
                self.matrices[y] = np.asfortranarray(
                    np.column_stack([self.matrices[y], *addition.values()])
                )
        self.names.extend(addition)


def signature(stream):
    return json.dumps(stream, sort_keys=True, separators=(",", ":"))


class RegionalForecast(AnalogForecast):
    def __init__(self, issue):
        super().__init__(issue)
        base_names = list(self.names)
        for y in issue["years"]:
            pool = self.pool[y]
            graph = self.graph[pool][:, pool].tocsr()
            graph.sort_indices()
            n = len(pool)
            fields = [
                ("forecast", self.data[f"scores_{y}"]),
                ("recent", self.data["recent_0.8"]),
                ("history", self.data["history_rate"]),
                ("propensity", self.propensity[f"model0_{y}"]),
            ]
            extra = {}
            for name, full in fields:
                x = full[pool]
                local = np.empty(n)
                for i in range(n):
                    nearby = x[graph.indices[graph.indptr[i] : graph.indptr[i + 1]]]
                    local[i] = (
                        (nearby < x[i]).sum() + 0.5 * (nearby == x[i]).sum()
                    ) / len(nearby)
                extra["local_rank_" + name] = local
            extra["activity_density"] = np.diff(graph.indptr) / self.degree[pool]
            for name, field in [
                ("recent_fast", "recent_0.5"),
                ("recent_slow", "recent_0.95"),
                ("history_known", "history_known"),
                ("last_fire", "last_fire"),
            ]:
                extra[name] = self.data[field][pool]
            new_names = list(extra)
            self.matrices[y] = np.asfortranarray(
                np.column_stack(
                    [self.matrices[y]]
                    + [
                        logit(np.clip(percentile(v), 0.0001, 0.9999))
                        for v in extra.values()
                    ]
                )
            )
        self.names = base_names + new_names

    def order(self, y, stream, replay=False):
        pool = self.pool[y]
        score = self.scores(y, stream["terms"])
        if stream.get("gate"):
            name, pct = stream["gate"]
            keep = self.top(
                y, self.scores(y, [(name, 1)]), (len(pool) * pct + 99) // 100, replay
            )
            eligible = np.zeros(len(pool), dtype=bool)
            eligible[keep] = True
            # Gate matches have priority; the remaining candidates retain the same ordering.
            score = score + eligible * (2 * np.max(np.abs(score)) + 1)
        cap = len(pool) * 2 // 25
        return self.top(y, score, min(len(pool), 2 * cap), replay).astype(np.int32)

    def core_order(self, y, selected, stream):
        score = self.scores(y, stream["terms"])
        return selected[
            np.lexsort((self.ids[self.pool[y][selected]], -score[selected]))
        ]

    def spread(self, y, active, rule):
        pool = self.pool[y]
        ranked = self.core_order(y, np.flatnonzero(active), rule["protect"])
        n = len(ranked) * rule["share"] // 100
        if not n:
            return active
        active = np.zeros(len(pool), bool)
        active[ranked[: len(ranked) - n]] = True
        graph, rev = self.neighborhood_graph(y)
        touched = np.bincount(graph[active].indices, minlength=len(self.ids)) > 0
        weights = self.coverage_weights(y, rule["weights"])
        gain = graph @ (weights * ~touched)
        priority = self.scores(y, rule["protect"]["terms"])
        ids = self.ids[pool]
        for _ in range(n):
            gain[active] = -1
            tied = np.flatnonzero(gain == gain.max())
            i = tied[np.lexsort((ids[tied], -priority[tied]))[0]]
            new = graph.indices[graph.indptr[i] : graph.indptr[i + 1]]
            new = new[~touched[new]]
            active[i] = True
            if len(new):
                edges = rev[new]
                gain -= np.bincount(
                    edges.indices,
                    weights=np.repeat(weights[new], np.diff(edges.indptr)),
                    minlength=len(pool),
                ).astype(np.int64)
                touched[new] = True
        return active

    def neighborhood_graph(self, y):
        g = self.graph[self.pool[y]].tocsr()
        return g, g.T.tocsr()

    def coverage_weights(self, y, mode):
        if mode == "uniform":
            return np.ones(len(self.ids), np.int64)
        risk = percentile(self.data[f"scores_{y}"])
        if mode == "blended":
            risk = (risk + percentile(self.propensity[f"model0_{y}"])) / 2
        return 1 + np.rint(400 * risk**4).astype(np.int64)

    def choose(self, y, rule, replay=False, budget=None):
        pool = self.pool[y]
        cap = len(pool) * 2 // 25
        if cap == 0:
            return pool[:0]
        active = np.zeros(len(pool), bool)
        active[self.order(y, rule["initial"], replay)[:cap]] = True
        for stage in rule["steps"]:
            n = cap * stage["share"] // 100
            if not n:
                continue
            stream = self.order(y, stage["offer"], replay)
            add = stream[~active[stream]][:n]
            core = self.core_order(y, np.flatnonzero(active), stage["protect"])
            active[core[-len(add) :]] = False
            active[add] = True
        if rule.get("coverage"):
            active = self.spread(y, active, rule["coverage"])
        return pool[active]


class JointForecast(RegionalForecast):
    def weight_profile(self, y, mode, power):
        risk = percentile(self.data[f"scores_{y}"])
        if mode == "propensity":
            risk = percentile(self.propensity[f"model0_{y}"])
        elif mode == "history":
            risk = percentile(self.data["recent_0.8"])
        elif mode == "mix":
            risk = percentile(
                0.5 * risk + 0.5 * percentile(self.propensity[f"model0_{y}"])
            )
        elif mode == "uniform":
            return np.ones(len(risk), np.int64)
        return 1 + np.rint(10000 * risk**power).astype(np.int64)

    def prefix(self, y, terms_json, mode, power, trade, limit):
        import json

        pool = self.pool[y]
        n = len(pool)
        score = self.scores(y, json.loads(terms_json))
        np.lexsort((self.ids[pool], -score))
        reward = np.maximum(0, percentile(score)) ** 3
        weights = self.weight_profile(y, mode, power)
        g, reverse = self.neighborhood_graph(y)
        gain = g @ weights
        scale = max(1.0, float(np.percentile(gain, 90)))
        bonus = reward * scale * trade
        used = np.zeros(n, bool)
        covered = np.zeros(len(weights), bool)
        chosen = []
        for _ in range(limit):
            marginal = gain + bonus
            marginal[used] = -np.inf
            tied = np.flatnonzero(marginal == np.max(marginal))
            i = tied[np.lexsort((self.ids[pool[tied]], -score[tied]))[0]]
            used[i] = True
            chosen.append(i)
            cells = g.indices[g.indptr[i] : g.indptr[i + 1]]
            new = cells[~covered[cells]]
            if len(new):
                touched = reverse[new]
                gain -= np.bincount(
                    touched.indices,
                    weights=np.repeat(weights[new], np.diff(touched.indptr)),
                    minlength=n,
                ).astype(np.int64)
                covered[new] = True
        return np.array(chosen, dtype=int)

    def base(self, y, rule, replay=False):
        pool = self.pool[y]
        cap = len(pool) * 2 // 25
        if "prior" in rule:
            return np.isin(pool, super().choose(y, rule["prior"], replay))
        share = rule["coverage_share"]
        n = cap * share // 100
        picks = self.prefix(
            y,
            signature(rule["offer"]["terms"]),
            rule["mode"],
            rule["power"],
            rule["trade"],
            cap * 75 // 100,
        )[:n]
        rest = self.order(y, rule["offer"], replay)
        keep = np.zeros(len(pool), bool)
        keep[picks] = True
        keep[rest[~keep[rest]][: cap - n]] = True
        return keep

    def removal(self, y, active, terms, mode, power, strength, limit):
        pool = self.pool[y]
        selected = np.flatnonzero(active)
        graph = self.graph[pool[selected]].tocsr()
        reverse = graph.T.tocsr()
        count = np.bincount(graph.indices, minlength=len(self.ids))
        weights = self.weight_profile(y, mode, power)
        exclusive = graph @ (weights * (count == 1))
        scale = max(1.0, float(np.percentile(graph @ weights, 90)))
        risk = percentile(self.scores(y, terms)[selected])
        ids = self.ids[pool[selected]]
        removed = []
        for _ in range(limit):
            cost = risk + strength * exclusive / scale
            tied = np.flatnonzero(cost == cost.min())
            i = tied[np.argmin(ids[tied])]
            risk[i] = np.inf
            cells = graph.indices[graph.indptr[i] : graph.indptr[i + 1]]
            critical = cells[count[cells] == 2]
            if len(critical):
                edges = reverse[critical]
                exclusive += np.bincount(
                    edges.indices,
                    weights=np.repeat(weights[critical], np.diff(edges.indptr)),
                    minlength=len(selected),
                ).astype(np.int64)
            count[cells] -= 1
            removed.append(selected[i])
        return np.array(removed, dtype=int)

    def choose(self, y, rule, replay=False, budget=None):
        pool = self.pool[y]
        cap = len(pool) * 2 // 25
        if not cap:
            return pool[:0]
        active = self.base(y, rule, replay)
        for step in rule.get("refinements", []):
            n = cap * step["share"] // 100
            drop = self.removal(
                y,
                active,
                step["protect"],
                step["mode"],
                step["power"],
                step["strength"],
                n,
            )
            candidates = self.order(y, step["offer"], replay)
            add = candidates[~active[candidates]][:n]
            active[drop] = False
            active[add] = True
        return pool[active]


def apply(issue, policy):
    model = JointForecast(issue)

    (year,) = issue["years"]
    selected = model.choose(year, policy["selection_rule"], replay=True)
    return model.ids[selected].astype("<i8")
