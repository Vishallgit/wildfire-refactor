"""Scoring, spatial patches and portfolio assembly for the May policies."""

import json

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logit
from scipy.stats import rankdata


def percentile(x):
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)
    out = np.full(x.shape, 0.5)
    if valid.any():
        out[valid] = (rankdata(x[valid]) - 0.5) / valid.sum()
    return out


class Forecast:
    def __init__(self, issue):
        self.data = issue["forecast_inputs.npz"]
        self.fraction = issue["base_fraction"]
        self.ids = self.data["ids"]
        self.graph = issue["geography10.npz"].tocsr()
        self.degree = np.asarray(self.graph.sum(axis=1)).ravel().astype(float)
        self.weather = issue["weather_inputs.npz"]
        self.propensity = issue["PROPENSITY_SCORES.npz"]
        self.pool = {y: self.data[f"pool_{y}"] for y in issue["years"]}
        self.matrices = {}
        self.names = None

    def smooth(self, v):
        return (self.graph @ v) / self.degree

    def matrix(self, y):
        if y in self.matrices:
            return self.matrices[y]
        pool = self.pool[y]
        w = dict(zip(self.weather["names"].tolist(), self.weather[str(y)].T))
        full = {name: percentile(x) for name, x in w.items()}
        logits = self.data[f"scores_{y}"]
        full.update(
            forecast=percentile(logits),
            history=percentile(self.data["history_rate"]),
            recent=percentile(self.data["recent_0.8"]),
            local_history=percentile(self.data["local_history"]),
        )
        for k in range(3):
            full["propensity" + str(k)] = percentile(self.propensity[f"model{k}_{y}"])
        full["dry_hot"] = (1 - full["awra_sd"] + full["tmax"]) / 2
        full["dry_vegetated"] = (1 - full["precipitation"] + full["kndvi"]) / 2
        original = list(full)
        for name in original:
            v = full[name]
            smooth = self.smooth(v)
            full["near_" + name] = smooth
            full["contrast_" + name] = v - smooth
        for quantile in (0.8, 0.95, 0.99):
            hotspot = self.smooth((full["forecast"] >= quantile).astype(float))
            full["hotspots_" + str(quantile)] = hotspot
        columns = {}
        for name, v in full.items():
            columns[name] = logit(np.clip(percentile(v[pool]), 0.0001, 0.9999))
        names = list(columns)
        if self.names is None:
            self.names = names
        assert names == self.names
        self.matrices[y] = np.column_stack(list(columns.values()))
        return self.matrices[y]

    def scores(self, y, terms):
        matrix = self.matrix(y)
        score = np.zeros(len(matrix))
        for name, weight in terms:
            score += weight * matrix[:, self.names.index(name)]
        return score

    def top(self, y, score, count, replay=False):
        ids = self.ids[self.pool[y]]
        if count <= 0:
            return np.empty(0, int)
        if replay:
            return np.array(
                sorted(range(len(ids)), key=lambda i: (-float(score[i]), int(ids[i])))[
                    :count
                ]
            )
        threshold = np.partition(score, len(score) - count)[len(score) - count]
        above, tied = (
            np.flatnonzero(score > threshold),
            np.flatnonzero(score == threshold),
        )
        positions = np.r_[
            above, tied[np.argsort(ids[tied], kind="stable")[: count - len(above)]]
        ]
        return positions[np.lexsort((ids[positions], -score[positions]))]

    def choose(self, y, rule, replay=False, budget=None):
        pool = self.pool[y]
        cap = (
            len(pool) * self.fraction[0] // self.fraction[1]
            if budget is None
            else budget
        )
        if cap == 0:
            return pool[:0]
        first = self.scores(y, rule["primary"])
        reserve = cap * rule["primary_eighths"] // 8
        core = self.top(y, first, reserve, replay)
        second = (
            self.scores(y, rule["secondary"]) if rule["secondary"] else first.copy()
        )
        second[core] = -np.inf
        extra = cap - len(core)
        if extra and rule.get("nearby_penalty", 0):
            # Recompute local surviving-alert counts after each addition.
            chosen = list(core)
            graph = self.graph[pool][:, pool].tocsr()
            counts = (
                np.bincount(graph[core].indices, minlength=len(pool))
                if len(core)
                else np.zeros(len(pool), int)
            )
            for _ in range(extra):
                score = second - rule["nearby_penalty"] * np.log1p(counts)
                i = self.top(y, score, 1, replay)[0]
                chosen.append(i)
                counts[graph.indices[graph.indptr[i] : graph.indptr[i + 1]]] += 1
                second[i] = -np.inf
        else:
            chosen = np.r_[core, self.top(y, second, extra, replay)]
        return pool[np.sort(chosen)]


class PatchForecast(Forecast):
    def __init__(self, issue):
        super().__init__(issue)
        lat = np.radians(-44 + (self.ids // 2250 * 4 + 1.5) * 0.005)
        lon = np.radians(110 + (self.ids % 2250 * 4 + 1.5) * 0.005)
        e2 = 0.0066943799901413165
        n = 6378.137 / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        self.xyz = np.column_stack(
            (
                n * np.cos(lat) * np.cos(lon),
                n * np.cos(lat) * np.sin(lon),
                n * (1 - e2) * np.sin(lat),
            )
        )

    def base(self, y, terms):
        return self.scores(y, terms)

    def distances(self, y, terms, basis_points, replay):
        pool = self.pool[y]
        count = min(len(pool), max(1, (len(pool) * basis_points + 9999) // 10000))
        seed = self.top(y, self.base(y, terms), count, replay)
        k = min(8, count)
        distance = cKDTree(self.xyz[pool[seed]]).query(
            self.xyz[pool], k=list(range(1, k + 1))
        )[0]
        return distance

    def affinity(self, y, terms, basis_points, bandwidth, replay):
        distance = self.distances(y, terms, basis_points, replay)
        # Kernel on the eight closest seeds, measured in kilometres on the WGS84 ellipsoid chord.
        v = np.exp(-0.5 * np.square(distance / bandwidth)).sum(axis=1)
        return logit(np.clip(percentile(v), 0.0001, 0.9999))

    def stream_scores(self, y, cfg, replay):
        terms = lambda key: tuple((n, w) for n, w in cfg[key])
        seed = terms("seed")
        rank = terms("rank")
        return self.base(y, rank) + cfg["weight"] * self.affinity(
            y, seed, cfg["seed_bp"], cfg["width"], replay
        )

    def choose(self, y, rule, replay=False, budget=None):
        if "primary_patch" not in rule:
            return super().choose(y, rule, replay, budget)
        pool = self.pool[y]
        cap = (
            len(pool) * self.fraction[0] // self.fraction[1]
            if budget is None
            else budget
        )
        if not cap:
            return pool[:0]
        quota = cap * rule["primary_eighths"] // 8
        a = self.top(
            y, self.stream_scores(y, rule["primary_patch"], replay), quota, replay
        )
        if quota == cap:
            return pool[np.sort(a)]
        scores = self.stream_scores(y, rule["secondary_patch"], replay)
        scores[a] = -np.inf
        b = self.top(y, scores, cap - len(a), replay)
        return pool[np.sort(np.r_[a, b])]


class Portfolio(PatchForecast):
    def stream(self, y, encoded, replay):
        spec = json.loads(encoded)
        if "seed" in spec:
            values = self.stream_scores(y, spec, replay)
        else:
            values = self.base(y, tuple((n, w) for n, w in spec["rank"]))
        return self.top(y, values, len(values), replay)

    def choose(self, y, rule, replay=False, budget=None):
        if "streams" not in rule:
            return super().choose(y, rule, replay, budget)
        pool = self.pool[y]
        cap = (
            len(pool) * self.fraction[0] // self.fraction[1]
            if budget is None
            else budget
        )
        if cap == 0:
            return pool[:0]
        kept = []
        used = np.zeros(len(pool), bool)
        xyz = self.xyz[pool]
        for stage, weight, spacing in zip(
            rule["streams"], rule["cumulative_sixteenths"], rule["spacing_km"]
        ):
            target = cap * weight // 16
            if target <= len(kept):
                continue
            order = self.stream(y, json.dumps(stage, sort_keys=True), replay)
            if spacing == 0:
                add = order[~used[order]][: target - len(kept)]
                kept.extend(add)
                used[add] = True
                continue
            blocked = (
                cKDTree(xyz[kept]).query(xyz)[0] <= spacing
                if kept
                else np.zeros(len(pool), bool)
            )
            for i in order:
                if blocked[i] or used[i]:
                    continue
                kept.append(i)
                used[i] = True
                if len(kept) >= target:
                    break
                if replay:
                    blocked |= np.sum((xyz - xyz[i]) ** 2, axis=1) <= spacing**2
                else:
                    # Exclude nearby survivors as soon as each additional alert is accepted.
                    blocked[self.tree(y).query_ball_point(xyz[i], spacing)] = True
        return pool[np.sort(kept)] if kept else pool[:0]

    def tree(self, y):
        return cKDTree(self.xyz[self.pool[y]])
