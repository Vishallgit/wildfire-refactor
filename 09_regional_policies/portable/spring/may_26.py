"""Apply the final May region 26 portfolio."""

import json
from contextlib import nullcontext

import numpy as np
from scipy.special import logit
from scipy.stats import rankdata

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


def quota(count, portion):
    kind, size = portion
    return min(count, size) if kind == "count" else count * size // 64


class BlendForecast(AnalogForecast):
    def ranked(self, year, stream, replay=False):
        pool = self.pool[year]
        cap = len(pool) // 100
        score = self.scores(year, stream["terms"])
        eligible = np.arange(len(pool))
        if "gate" in stream:
            gate, percent = stream["gate"]
            gate_score = self.scores(year, [(gate, 1)])
            eligible = self.top(
                year, gate_score, (len(pool) * percent + 99) // 100, replay
            )
        if replay:
            selected = sorted(
                eligible, key=lambda i: (-float(score[i]), int(self.ids[pool[i]]))
            )
            return np.array(selected[:cap], dtype=int)
        order = np.lexsort((self.ids[pool[eligible]], -score[eligible]))
        return eligible[order[:cap]]

    def choose(self, year, rule, replay=False, budget=None):
        pool = self.pool[year]
        cap = len(pool) // 100
        selected = np.zeros(len(pool), dtype=bool)
        for item in rule["components"]:
            order = self.ranked(year, item["stream"], replay)
            selected[order[: quota(cap, item["quota"])]] = True
        # Some applications to future smaller pools may round the fixed quotas up
        # relative to their fractional budgets. Preserve original rank at the cap.
        if selected.sum() > cap:
            return pool[np.flatnonzero(selected)[:cap]]
        fill = self.ranked(year, rule["fill"], replay)
        fill = fill[~selected[fill]]
        selected[fill[: cap - selected.sum()]] = True
        return pool[selected]


class SpatialForecast(BlendForecast):
    def zone(self, y, gate, percent, scale):
        pool = self.pool[y]
        if not gate:
            return np.arange(len(pool))
        if scale:
            signal = self.affinity(y, ((gate, 1),), 50, scale, False)
        else:
            signal = self.scores(y, [(gate, 1)])
        return self.top(y, signal, (len(pool) * percent + 99) // 100)

    def offered(self, y, spec, active, replay=False):
        pool = self.pool[y]
        field, sign, gate, percent, scale = spec
        eligible = self.zone(y, gate, percent, scale)
        options = eligible[~active[eligible]]
        value = self.matrix(y)[:, self.names.index(field)] * sign
        if replay:
            return np.array(
                sorted(
                    options, key=lambda j: (-float(value[j]), int(self.ids[pool[j]]))
                ),
                dtype=int,
            )
        return options[np.lexsort((self.ids[pool[options]], -value[options]))]

    def discarded(self, y, keep, protect):
        field, strength = protect
        pool = self.pool[y]
        indices = np.flatnonzero(keep)
        if not len(indices):
            return indices
        regional = self.matrix(y)[:, self.names.index(field)]
        risk = (rankdata(regional[indices]) - 0.5) / len(indices)
        neighborhood = self.graph[pool[indices]].tocsr()
        reverse = neighborhood.tocsc()
        counts = np.asarray(neighborhood.sum(axis=0)).ravel()
        weights = 1 + 9 * (rankdata(self.data[f"scores_{y}"]) / len(self.ids)) ** 4
        exclusive = neighborhood @ ((counts == 1) * weights)
        normalizer = max(1.0, float((neighborhood @ weights).max()))
        sequence = []
        for _ in indices:
            costs = risk + strength * exclusive / normalizer
            equal = np.flatnonzero(costs == costs.min())
            i = equal[np.argmin(self.ids[pool[indices[equal]]])]
            risk[i] = np.inf
            sequence.append(indices[i])
            cells = neighborhood.indices[
                neighborhood.indptr[i] : neighborhood.indptr[i + 1]
            ]
            for cell in cells[counts[cells] == 2]:
                others = reverse.indices[
                    reverse.indptr[cell] : reverse.indptr[cell + 1]
                ]
                exclusive[others] += weights[cell]
            counts[cells] -= 1
        return np.array(sequence, dtype=int)

    def init(self, y, rule, replay=False):
        return super().choose(y, rule, replay)

    def choose(self, y, rule, replay=False, budget=None):
        pool = self.pool[y]
        active = np.isin(pool, self.init(y, rule["initial"], replay))
        for step in rule["steps"]:
            add = self.offered(y, step["offer"], active, replay)
            drop = self.discarded(y, active, step["protect"])
            n = min(quota(len(pool) // 100, step["quota"]), len(add), len(drop))
            active[drop[:n]] = False
            active[add[:n]] = True
        return pool[active]


class CoverageForecast(SpatialForecast):
    def neighborhood(self, year):
        graph = self.graph[self.pool[year]].tocsr()
        return graph, graph.T.tocsr()

    def center_weights(self, year, profile):
        forecast = percentile(self.data[f"scores_{year}"])
        propensity = percentile(self.propensity[f"model0_{year}"])
        if profile == "uniform":
            return np.ones(len(self.ids), dtype=np.int64)
        if profile == "forecast":
            risk = forecast
        elif profile == "historical":
            risk = propensity
        else:
            risk = (forecast + propensity) / 2
        return 1 + np.rint(300 * risk**4).astype(np.int64)

    def protected_order(self, year, parent_json, feature, replay):
        pool = self.pool[year]
        active = super().choose(year, json.loads(parent_json), replay)
        included = np.flatnonzero(np.isin(pool, active))
        if feature == "geographic":
            return self.discarded(year, np.isin(pool, active), ("recent", 3))[::-1]
        terms = {
            "recent": [("recent", 1)],
            "forecast": [("forecast", 1)],
            "blended": [("propensity0", 1), ("recent", 1), ("forecast", 1)],
        }
        scores = self.scores(year, terms[feature])
        if replay:
            return np.array(
                sorted(included, key=lambda i: (-scores[i], int(self.ids[pool[i]]))),
                dtype=int,
            )
        return included[np.lexsort((self.ids[pool[included]], -scores[included]))]

    def choose(self, year, rule, replay=False, budget=None):
        pool = self.pool[year]
        cap = len(pool) // 100 if budget is None else budget
        core = self.protected_order(
            year, json.dumps(rule["initial"], sort_keys=True), rule["protect"], replay
        )
        size = cap * rule["core_sixtyfourths"] // 64
        retained = np.zeros(len(pool), dtype=bool)
        retained[core[:size]] = True
        graph, reverse = self.neighborhood(year)
        covered = np.bincount(graph[core[:size]].indices, minlength=len(self.ids)) > 0
        weights = self.center_weights(year, rule["weights"])
        gain = graph @ (weights * ~covered)
        # Within a geographic tie, favor a protected alert, then its risk rank,
        # then its canonical ID. Candidate ties outside the core use frozen scores.
        pref = self.scores(year, [("propensity0", 1), ("forecast", 1)])
        priority = np.lexsort((self.ids[pool], -pref))
        secondary = np.empty(len(pool), dtype=int)
        secondary[priority] = len(core) + np.arange(len(pool))
        secondary[core] = np.arange(len(core))
        gain[retained] = -1
        for _ in range(cap - size):
            tied = np.flatnonzero(gain == gain.max())
            i = tied[np.argmin(secondary[tied])]
            cells = graph.indices[graph.indptr[i] : graph.indptr[i + 1]]
            new = cells[~covered[cells]]
            if len(new):
                affected = reverse[new]
                loss = np.repeat(weights[new], np.diff(affected.indptr))
                gain -= np.bincount(
                    affected.indices, weights=loss, minlength=len(pool)
                ).astype(np.int64)
                covered[new] = True
            retained[i] = True
            gain[retained] = -1
        return pool[retained]


def apply(issue, policy):
    # The issued rule always protects the same 62/64 fraction.
    model = CoverageForecast(issue)
    (year,) = issue["years"]
    pool = model.pool[year]
    rule = policy["selection_rule"]
    selected = (
        model.choose(year, dict(rule, core_sixtyfourths=rule["fixed"]), replay=True)
        if len(pool) >= 100
        else pool[:0]
    )
    return model.ids[selected].astype("<i8")
