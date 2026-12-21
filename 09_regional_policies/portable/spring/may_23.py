"""Apply the final May region 23 portfolio."""

import json

import numpy as np
from scipy.stats import rankdata

from .portfolio import Portfolio, percentile

CORE = (
    64,
    62,
    60,
    58,
    56,
    54,
    52,
    50,
    48,
    46,
    44,
    42,
    40,
    38,
    36,
    34,
    32,
    28,
    24,
    16,
    0,
)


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


class ScreenedForecast(ExchangeForecast):
    def snapshot(self, year, active):
        pool = self.pool[year]
        kept = np.isin(pool, active)
        neighborhood = self.graph[active].tocsr()
        counts = np.asarray(neighborhood.sum(axis=0)).ravel()
        # Weight a last-covered block by its frozen forecast rank.
        risk = rankdata(self.data[f"scores_{year}"]) / len(self.ids)
        exclusive = neighborhood @ ((counts == 1) * risk)
        ranks = {
            name: self.matrix(year)[:, self.names.index(name)] for name in self.names
        }
        ranks["crowded"] = counts[pool]
        ranks["uncovered"] = -counts[pool]
        ranks["exclusive"] = np.zeros(len(pool))
        ranks["exclusive"][kept] = exclusive
        return ranks, kept

    def order(self, year, indices, values, descending, replay):
        ids = self.ids[self.pool[year]]
        signed = -values if descending else values
        if replay:
            return np.array(
                sorted(indices, key=lambda i: (signed[i], ids[i])), dtype=int
            )
        return indices[np.lexsort((ids[indices], signed[indices]))]

    def eligibility(self, year, state, gate, fraction, replay=False):
        scores, kept = state
        available = np.flatnonzero(~kept)
        order = self.order(year, available, scores[gate], True, replay)
        return order[: (len(order) * fraction + 99) // 100]

    def additions(self, year, state, eligible, feature, replay=False):
        return self.order(year, eligible, state[0][feature], True, replay)

    def drops(self, year, state, feature, weight, replay=False):
        scores, kept = state
        active = np.flatnonzero(kept)
        values = np.zeros(len(kept))
        values[active] = rankdata(scores[feature][active]) + weight * rankdata(
            scores["exclusive"][active]
        )
        return self.order(year, active, values, False, replay)

    def choose(self, year, rule, replay=False, budget=None):
        active = super().choose(year, rule["initial"], replay, budget)
        pool = self.pool[year]
        for step in rule["screens"]:
            state = self.snapshot(year, active)
            eligible = self.eligibility(
                year, state, step["gate"], step["percent"], replay
            )
            offered = self.additions(year, state, eligible, step["rank"], replay)
            dropped = self.drops(
                year, state, step["protect"], step["exclusive_weight"], replay
            )
            count = min(
                len(offered), len(dropped), (len(pool) // 10) * step["units"] // 16
            )
            retained = state[1].copy()
            retained[dropped[:count]] = False
            retained[offered[:count]] = True
            active = pool[retained]
        return active


class CoverageForecast(ScreenedForecast):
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
        terms = {
            "recent": [("recent", 1)],
            "forecast": [("forecast", 1)],
            "blended": [("propensity0", 1), ("recent", 1), ("forecast", 1)],
        }
        scores = self.scores(year, terms[feature])
        return self.order(year, included, scores, True, replay)

    def choose(self, year, rule, replay=False, budget=None):
        pool = self.pool[year]
        cap = len(pool) // 10 if budget is None else budget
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


class AdaptiveCoverage(CoverageForecast):
    def frontier(self, year, parent_json, protect, weights, replay):
        reference = json.loads(parent_json)
        pool = self.pool[year]
        possible = np.unique(self.graph[pool].indices)
        mass = self.center_weights(year, weights)
        footprint = (len(possible), int(mass[possible].sum()))
        options = []
        for core in CORE:
            rule = dict(
                initial=reference,
                protect=protect,
                weights=weights,
                core_sixtyfourths=core,
            )
            kept = super().choose(year, rule, replay)
            cells = np.unique(self.graph[kept].indices)
            options.append((kept, (len(cells), int(mass[cells].sum()))))
        return footprint, options

    def index(self, frontier, rule):
        footprint, options = frontier
        if "fixed" in rule:
            return CORE.index(rule["fixed"])
        field = int(rule["weighted"])
        total = (
            footprint[field]
            if rule["reference"] == "baseline"
            else max(o[1][field] for o in options)
        )
        for i, (_, amount) in enumerate(options):
            if amount[field] * 100 >= total * rule["percent"]:
                return i
        return max(range(len(options)), key=lambda i: options[i][1][field])

    def choose(self, year, rule, replay=False, budget=None):
        options = self.frontier(
            year,
            json.dumps(rule["initial"], sort_keys=True),
            rule["protect"],
            rule["weights"],
            replay,
        )
        return options[1][self.index(options, rule)][0]


def apply(issue, policy):
    model = AdaptiveCoverage(issue)

    (year,) = issue["years"]
    pool = model.pool[year]
    selected = (
        model.choose(year, policy["selection_rule"], replay=True)
        if len(pool) >= 10
        else pool[:0]
    )
    return model.ids[selected].astype("<i8")
