"""May regions 3, 4 and 6â€“11. Greedy coverage and weighted interleaving."""

import heapq
import json

import numpy as np
from scipy.stats import rankdata


def _sum(values):
    # Preserve sequential double accumulation on Python versions with compensated sum.
    total = 0.0
    for value in values:
        total += value
    return total


def percentile(x):
    return (rankdata(x, method="average") - 0.5) / len(x)


class Selector:
    def __init__(self, issue):
        self.d = issue["forecast_inputs.npz"]
        self.ids = self.d["ids"]
        self.g = issue["geography10.npz"]
        self.n = len(self.ids)
        self.pools = {y: self.d[f"pool_{y}"] for y in issue["years"]}
        self.caps = {y: int(self.d[f"cap_{y}"]) for y in issue["years"]}
        self.gs = {y: self.g[self.pools[y]].tocsr() for y in issue["years"]}
        self.near = {
            y: self.g[self.pools[y]][:, self.pools[y]].tocsr() for y in issue["years"]
        }
        self.hist = {
            n: self.d[n]
            for n in [
                "history_rate",
                "recent_0.5",
                "recent_0.8",
                "recent_0.95",
                "local_history",
            ]
        }
        self.hist["mixed_history"] = 0.5 * percentile(
            self.d["history_rate"]
        ) + 0.5 * percentile(self.d["recent_0.8"])
        self.hrank = {
            (y, n): percentile(v[self.pools[y]])
            for y in issue["years"]
            for n, v in self.hist.items()
        }
        self.f = {
            y: 1 - (np.arange(len(p)) + 0.5) / len(p) for y, p in self.pools.items()
        }

    def eligibility(self, y, screen):
        pool = self.pools[y]
        keep = np.ones(len(pool), np.uint8)
        if screen == "support":
            keep *= self.d["support"][pool]
        elif screen.startswith("history"):
            keep *= self.d["history_count"][pool] >= int(screen[7:])
        elif screen.startswith("support_history"):
            keep *= self.d["support"][pool] & (
                self.d["history_count"][pool] >= int(screen[15:])
            )
        return keep

    def select(self, y, cfg, budget=None):
        pool = self.pools[y]
        g = self.gs[y]
        cap = self.caps[y] if budget is None else int(budget)
        if cap <= 0:
            return np.empty(0, dtype=np.int32)
        risk, weight = self.scores(y, cfg)
        eligible = self.eligibility(y, cfg["screen"])
        keep = np.zeros(len(pool), np.uint8)
        ids = np.ascontiguousarray(self.ids[pool], np.int64)
        active = np.flatnonzero(eligible)
        covered = np.zeros(self.n, bool)

        def gain(i):
            return risk[i] + cfg["lambda"] * _sum(
                float(weight[j])
                for j in g.indices[g.indptr[i] : g.indptr[i + 1]]
                if not covered[j]
            )

        if cfg["mode"] == "forward":
            heap = [(-gain(i), int(ids[i]), int(i)) for i in active]
            heapq.heapify(heap)
            count = 0
            while count < cap and heap:
                old = heapq.heappop(heap)
                i = old[2]
                now = (-gain(i), int(ids[i]), i)
                if heap and now > heap[0]:
                    heapq.heappush(heap, now)
                    continue
                keep[i] = 1
                count += 1
                covered[g.indices[g.indptr[i] : g.indptr[i + 1]]] = True
        else:
            keep = eligible.copy()
            degree = np.asarray(g.T @ keep.astype(np.int32)).ravel()
            count = int(keep.sum())

            def cost(i):
                ns = g.indices[g.indptr[i] : g.indptr[i + 1]]
                v = (
                    _sum(float(weight[j]) if degree[j] == 1 else 0.0 for j in ns)
                    if cfg["mode"] == "backward"
                    else _sum(float(weight[j]) / int(degree[j]) for j in ns)
                )
                return (risk[i] + cfg["lambda"] * v, int(ids[i]), int(i))

            heap = [cost(i) for i in active]
            heapq.heapify(heap)
            while count > cap and heap:
                old = heapq.heappop(heap)
                i = old[2]
                now = cost(i)
                if heap and now > heap[0]:
                    heapq.heappush(heap, now)
                    continue
                keep[i] = 0
                count -= 1
                degree[g.indices[g.indptr[i] : g.indptr[i + 1]]] -= 1
        return pool[keep.astype(bool)]


class SelectorV2(Selector):
    def __init__(self, issue):
        super().__init__(issue)
        weather = issue["weather_inputs.npz"]
        self.features = {}
        self.values = {}
        self.feature_names = (
            weather["names"].tolist()
            + list(self.hist)
            + [
                "forecast",
                "dry_vegetated",
                "dry_hot",
                "recent_fire_gap",
                "hist_inverse",
            ]
        )
        for y in issue["years"]:
            cols = {
                n: weather[str(y)][:, i]
                for i, n in enumerate(weather["names"].tolist())
            }
            fullrank = np.empty(self.n)
            order = np.lexsort((self.ids, -self.d[f"scores_{y}"]))
            fullrank[order] = 1 - (np.arange(self.n) + 0.5) / self.n
            cols.update(self.hist)
            cols["forecast"] = fullrank
            cols["recent_fire_gap"] = np.where(
                self.d["last_fire"] >= 0, y - self.d["last_fire"], 25
            )
            cols["hist_inverse"] = -self.hist["history_rate"]

            def pctr(x):
                z = np.full(len(x), 0.5)
                ok = np.isfinite(x)
                if ok.any():
                    z[ok] = percentile(x[ok])
                return z

            cols["dry_vegetated"] = 0.5 * (
                1 - pctr(cols["precipitation"])
            ) + 0.5 * pctr(cols["kndvi"])
            cols["dry_hot"] = 0.5 * (1 - pctr(cols["awra_sd"])) + 0.5 * pctr(
                cols["tmax"]
            )
            self.values[y] = cols
            self.features[y] = {n: pctr(v) for n, v in cols.items()}

    def scores(self, y, cfg):
        # Coefficients and orientation are common across all years.
        feats = self.features[y]
        v = np.zeros(self.n)
        for name, weight, side in cfg["features"]:
            v += weight * (feats[name] if side == 1 else 1 - feats[name])
        v = np.maximum(v, 0) ** cfg["power"]
        pool = self.pools[y]
        if cfg["weight"] == "uniform":
            weight = np.ones(self.n)
        elif cfg["weight"] == "pool":
            weight = np.full(self.n, 0.001)
            weight[pool] = 1
        elif cfg["weight"] == "history":
            weight = 0.001 + self.hist["history_rate"] / self.hist["history_rate"].max()
        else:
            weight = 0.001 + v
        return np.ascontiguousarray(v[pool], np.float64), np.ascontiguousarray(
            weight, np.float64
        )


class SelectorV3(SelectorV2):
    def __init__(self, issue):
        super().__init__(issue)
        self.branch_cache = {}

    def stream(self, y, branch, order, budget):
        key = (y, json.dumps(branch, sort_keys=True), order, budget)
        if key not in self.branch_cache:
            a = super().select(y, branch, budget=budget)
            if order == "risk":
                risk, _ = self.scores(y, branch)
                inv = np.full(self.n, -1, int)
                inv[self.pools[y]] = np.arange(len(self.pools[y]))
                v = risk[inv[a]]
                a = a[np.lexsort((self.ids[a], -v))]
            self.branch_cache[key] = a
        return self.branch_cache[key]

    def select(self, y, cfg, budget=None):
        if cfg.get("kind") != "combination":
            return super().select(y, cfg, budget)
        cap = self.caps[y] if budget is None else int(budget)
        if cap <= 0:
            return np.empty(0, np.int32)
        streams = [self.stream(y, b, cfg["order"], cap) for b in cfg["branches"]]
        schedule = [i for i, w in enumerate(cfg["weights"]) for _ in range(w)]
        kept = set()
        positions = [0] * len(streams)
        while len(kept) < cap:
            changed = False
            for i in schedule:
                a = streams[i]
                while positions[i] < len(a) and int(a[positions[i]]) in kept:
                    positions[i] += 1
                if positions[i] < len(a):
                    kept.add(int(a[positions[i]]))
                    positions[i] += 1
                    changed = True
                    if len(kept) >= cap:
                        break
            if not changed:
                break
        return self.pools[y][np.isin(self.pools[y], list(kept))]
