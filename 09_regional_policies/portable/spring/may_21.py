"""Apply the final May region 21 portfolio."""

import numpy as np
from scipy.stats import rankdata

from .portfolio import Portfolio


class ExchangeForecast(Portfolio):
    def offers(self, y, terms, spacing):
        pool = self.pool[y]
        score = self.scores(y, terms)
        order = np.lexsort((self.ids[pool], -score))
        cap = len(pool) // 100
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
        cap = len(pool) // 100
        if cap == 0:
            return pool[:0]
        active = np.r_[active, pool[~np.isin(pool, active)][: cap - len(active)]]
        active = pool[np.isin(pool, active)]
        for step in rule["exchanges"]:
            if cap * step["units"] // 16 == 0:
                continue
            terms = tuple((n, w) for n, w in step["terms"])
            offer = self.offers(y, terms, step["spacing"])
            add = offer[~np.isin(offer, active)]
            drop = self.removals(y, active, step["protect"], step["weight"])
            k = min(len(drop), len(add), cap * step["units"] // 16)
            chosen = np.r_[active[~np.isin(active, drop[:k])], add[:k]]
            active = pool[np.isin(pool, chosen)]
        return active


def apply(issue, policy):
    model = ExchangeForecast(issue)

    (year,) = issue["years"]
    selected = model.choose(year, policy["selection_rule"], replay=True)
    return model.ids[selected].astype("<i8")
