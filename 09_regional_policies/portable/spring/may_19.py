"""Apply the final May region 19 portfolio."""

import json

import numpy as np
from scipy.stats import rankdata

from .portfolio import Portfolio


class ExchangeForecast(Portfolio):
    def offers(self, y, terms, spacing):
        pool = self.pool[y]
        score = self.scores(y, terms)
        order = np.lexsort((self.ids[pool], -score))
        cap = len(pool) // 10
        if not spacing:
            return pool[order[: 2 * cap]]
        tree = self.tree(y)
        taken = []
        blocked = np.zeros(len(pool), dtype=bool)
        for i in order:
            if not blocked[i]:
                taken.append(i)
                if len(taken) == 2 * cap:
                    break
                blocked[tree.query_ball_point(self.xyz[pool[i]], spacing)] = True
        return pool[taken]

    def removals(self, y, active, feature, weight):
        pool = self.pool[y]
        where = np.searchsorted(np.sort(pool), active)
        index = np.argsort(pool)[where]
        risk = (rankdata(self.scores(y, ((feature, 1),))[index]) - 0.5) / len(active)
        graph = self.graph[active].tocsr()
        counts = np.asarray(graph.sum(axis=0)).ravel()
        burden = 1 + 8 * (rankdata(self.propensity[f"model0_{y}"]) / len(self.ids)) ** 5
        loss = graph @ (burden * (counts == 1))
        scale = max(1.0, (graph @ burden).max())
        reverse = graph.tocsc()
        removed = []
        for _ in range(len(active) // 2):
            cost = risk + weight * loss / scale
            tied = np.flatnonzero(cost == cost.min())
            i = tied[np.argmin(self.ids[active[tied]])]
            removed.append(active[i])
            risk[i] = np.inf
            cells = graph.indices[graph.indptr[i] : graph.indptr[i + 1]]
            for c in cells[counts[cells] == 2]:
                remaining = reverse.indices[reverse.indptr[c] : reverse.indptr[c + 1]]
                loss[remaining] += burden[c]
            counts[cells] -= 1
        return np.asarray(removed)

    def choose(self, y, rule, replay=False, budget=None):
        pool = self.pool[y]
        active = super().choose(y, rule["base"], replay, budget)
        cap = len(pool) // 10
        active = np.r_[active, pool[~np.isin(pool, active)][: cap - len(active)]]
        active = pool[np.isin(pool, active)]
        for step in rule["exchanges"]:
            terms = tuple((n, w) for n, w in step["terms"])
            offer = self.offers(y, terms, step["spacing"])
            add = offer[~np.isin(offer, active)]
            drop = self.removals(y, active, step["protect"], step["weight"])
            k = min(len(drop), len(add), cap * step["units"] // 16)
            chosen = np.r_[active[~np.isin(active, drop[:k])], add[:k]]
            active = pool[np.isin(pool, chosen)]
        return active


class ExpandedForecast(ExchangeForecast):
    def swap(self, y, active, step, budget):
        pool = self.pool[y]
        terms = tuple(tuple(item) for item in step["terms"])
        # Prefix length is part of the original 5% rule as well as the new rule.
        offers = self.offers(y, terms, step["spacing"])[: 2 * budget]
        adds = offers[~np.isin(offers, active)]
        drops = self.removals(y, active, step["protect"], step["weight"])
        k = min(len(adds), len(drops), budget * step["units"] // 16)
        extended = np.r_[active[~np.isin(active, drops[:k])], adds[:k]]
        return pool[np.isin(pool, extended)]

    def seed(self, y, encoded, budget, replay):
        rule = json.loads(encoded)
        pool = self.pool[y]
        active = Portfolio.choose(self, y, rule["base"], replay, budget)
        ranked_fill = pool[~np.isin(pool, active)][: budget - len(active)]
        active = pool[np.isin(pool, np.r_[active, ranked_fill])]
        for step in rule["exchanges"]:
            active = self.swap(y, active, step, budget)
        return active

    def choose(self, y, rule, replay=False, budget=None):
        pool = self.pool[y]
        cap = len(pool) // 10
        initial = rule["initial"]
        n = len(pool) // 20 if initial["grow"] else cap
        active = self.seed(y, json.dumps(initial["seed"], sort_keys=True), n, replay)
        for stage in initial.get("additions", []):
            terms = tuple(tuple(t) for t in stage["terms"])
            order = self.offers(y, terms, stage["spacing"])
            add = order[~np.isin(order, active)]
            target = n + (cap - n) * stage["sixteenths"] // 16
            active = np.r_[active, add[: max(0, target - len(active))]]
        if len(active) < cap:
            active = np.r_[active, pool[~np.isin(pool, active)][: cap - len(active)]]
        active = pool[np.isin(pool, active)]
        for step in rule["exchanges"]:
            active = self.swap(y, active, step, cap)
        return active


class ReleaseForecast(ExpandedForecast):
    def swap(self, y, active, step, budget):
        if not len(active) or budget * step["units"] // 16 == 0:
            return active
        return super().swap(y, active, step, budget)


def apply(issue, policy):
    model = ReleaseForecast(issue)

    (year,) = issue["years"]
    pool = model.pool[year]
    selected = (
        model.choose(year, policy["selection_rule"], replay=True)
        if len(pool) >= 10
        else pool[:0]
    )
    return model.ids[selected].astype("<i8")
