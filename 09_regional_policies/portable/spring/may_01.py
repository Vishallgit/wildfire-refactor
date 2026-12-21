"""Apply the 42 fixed May region 1 stages in their published order."""

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.sparse import tril
from scipy.stats import rankdata


def condition_mask(
    condition: Mapping[str, Any], values: Sequence[float]
) -> tuple[np.ndarray, float | None]:
    """Inclusive removal predicate over finite current-stage values.

    Missing and infinite values are retained. All-missing and finite-constant
    conditions abstain, including categorical equality.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("A feature must be a one-dimensional current-stage vector")
    quantile = condition.get("quantile")
    operator = condition.get("operator")
    if quantile is not None:
        if quantile not in {0.25, 0.5, 0.75} or operator not in {"<=", ">="}:
            raise ValueError("Unsupported quantile predicate")
    else:
        category = condition.get("category_value")
        if (
            operator != "=="
            or not isinstance(category, (int, float))
            or not math.isfinite(category)
        ):
            raise ValueError(
                "Only explicit finite categorical equality is supported without a quantile"
            )
    finite = np.isfinite(x)
    samples = x[finite]
    if len(samples) == 0 or np.unique(samples).size < 2:
        return np.zeros(len(x), dtype=bool), None
    cutoff = (
        float(np.quantile(samples, quantile, method="linear"))
        if quantile is not None
        else float(category)
    )
    predicate = (
        x <= cutoff
        if operator == "<="
        else x >= cutoff
        if operator == ">="
        else x == cutoff
    )
    return finite & predicate, cutoff


def percentile(v):
    out = np.full(len(v), np.nan)
    ok = np.isfinite(v)
    if ok.any():
        out[ok] = (rankdata(v[ok], method="average") - 0.5) / ok.sum()
    return out


class Engine:
    def __init__(self, issue):
        d = issue["forecast_inputs.npz"]
        self.ids = d["ids"]
        self.n = len(self.ids)
        self.area = d["areas"]
        self.names = d["names"].tolist()
        self.geo = issue["geography10.npz"].tocsr()
        self.geo.sort_indices()
        self.pools = [d[f"pool_{y}"] for y in issue["years"]]
        self.X = [d[f"feature_{y}"] for y in issue["years"]]
        self.caps = [len(p) * 45 // 100 for p in self.pools]
        self.ranks = []
        self.prop = []
        self.env = []
        self.neighbors = []
        self.coverage = []
        self.stronger_graph = []
        self.degree = np.asarray(self.geo.sum(axis=0)).ravel()
        for pool, x in zip(self.pools, self.X):
            rank = np.full(self.n, -1, np.int32)
            rank[pool] = np.arange(len(pool))
            self.ranks.append(rank)
            hist = x[:, self.names.index("May2004_2020__positive_count")]
            known = x[:, self.names.index("May2004_2020__observed_count")]
            may = np.divide(
                hist + 0.5, known + 1, out=np.full(self.n, np.nan), where=known > 0
            )
            hr = percentile(may[pool])
            mr = percentile(
                x[pool, self.names.index("model_C__full_G_percentile_rank")]
            )
            # May propensity variants are explicit fixed forecast-only hypotheses, not target-year fits.
            variants = [
                hr,
                0.75 * hr + 0.25 * mr,
                0.5 * hr + 0.5 * mr,
                0.25 * hr + 0.75 * mr,
            ]
            self.prop.append(np.stack(variants))
            env = {}
            for name, direction in [
                ("tsf__lag00", 1),
                ("kndvi__recent3_mean", 1),
                ("kndvi__recent3_minus_prior3", 1),
            ]:
                if name in self.names:
                    env[name] = direction * x[pool, self.names.index(name)]
            self.env.append(env)
            gp = self.geo[:, pool].tocsr()
            self.coverage.append(gp)
            sub = self.geo[pool][:, pool].tocsr()
            sub.sort_indices()
            self.neighbors.append(sub)
            self.stronger_graph.append(tril(sub, k=-1, format="csr"))

    def dynamic(self, i, mask):
        gp = self.coverage[i]
        mult = np.asarray(gp @ mask.astype(np.int16)).ravel()
        exclusive = np.asarray(gp.T @ (mult == 1).astype(np.int16)).ravel()
        backup = self.degree[self.pools[i]] - exclusive
        local = np.asarray(self.neighbors[i] @ mask.astype(np.int16)).ravel()
        stronger = np.asarray(self.stronger_graph[i] @ mask.astype(np.int16)).ravel()
        local_rank = np.divide(stronger, np.maximum(1, local - 1))
        return dict(
            mult=mult,
            exclusive=exclusive,
            backup=backup,
            local=local,
            stronger=stronger,
            local_rank=local_rank,
            regional_centres_remaining_if_removed=int(np.count_nonzero(mult))
            - exclusive,
        )

    def proposal(self, i, mask, rule, batch, cache=None):
        if mask.sum() <= self.caps[i]:
            return mask.copy(), dict(removed=0)
        dyn = self.dynamic(i, mask) if cache is None else cache
        propensity = self.prop[i][rule["propensity"]]
        finite = propensity[mask & np.isfinite(propensity)]
        if len(finite) < 2 or np.ptp(finite) == 0:
            return mask.copy(), dict(removed=0)
        cutoff = float(np.quantile(finite, rule["weak_quantile"], method="linear"))
        qual = (
            mask
            & np.isfinite(propensity)
            & (propensity <= cutoff)
            & (dyn["exclusive"] <= rule["exclusive_max"])
        )
        if rule.get("environment"):
            v = self.env[i][rule["environment"]]
            valid = v[mask & np.isfinite(v)]
            if len(valid) < 2 or np.ptp(valid) == 0:
                return mask.copy(), dict(removed=0)
            qual &= np.isfinite(v) & (v <= np.quantile(valid, 0.5, method="linear"))
        # Model regional rank and local rank are additional predicates, never recall proxies.
        if rule.get("regional_weak", False):
            qual &= np.arange(len(mask)) >= np.quantile(np.flatnonzero(mask), 0.25)
        candidates = np.flatnonzero(qual)
        # Weakest propensity first, weaker frozen model rank next, canonical ID breaks ties.
        candidates = candidates[
            np.lexsort(
                (
                    self.ids[self.pools[i][candidates]],
                    self.X[i][
                        self.pools[i][candidates],
                        self.names.index("model_C__full_G_percentile_rank"),
                    ],
                    propensity[candidates],
                )
            )
        ]
        out = mask.copy()
        mult = dyn["mult"].copy()
        removed = []
        events = []
        pool = self.pools[i]
        geo = self.geo
        localgraph = self.neighbors[i]
        limit = min(int(batch), int(mask.sum()) - self.caps[i])
        for a in candidates:
            p = pool[a]
            centres = geo.indices[geo.indptr[p] : geo.indptr[p + 1]]
            exclusive = int(np.count_nonzero(mult[centres] == 1))
            if exclusive > rule["exclusive_max"]:
                continue
            near = localgraph.indices[localgraph.indptr[a] : localgraph.indptr[a + 1]]
            active = near[out[near]]
            stronger = int(np.count_nonzero(active < a))
            if not stronger:
                continue
            localweak = stronger / max(1, len(active) - 1)
            if localweak < rule["local_weak_min"]:
                continue
            # Serial update prevents a later removal relying on an alert already removed in this batch.
            out[a] = False
            mult[centres] -= 1
            removed.append(int(a))
            if len(events) < 3:
                events.append(
                    dict(
                        position=int(a),
                        exclusive=exclusive,
                        backup=int(len(centres) - exclusive),
                        stronger=stronger,
                        local_weak=localweak,
                    )
                )
            if len(removed) >= limit:
                break
        assert np.all(mult >= 0)
        return out, dict(
            removed=len(removed),
            removal_order=removed,
            weak_cutoff=cutoff,
            examples=events,
        )

    def apply(self, steps):
        # The approved static stages contain only unguarded single conditions joined by AND.
        mask = np.ones(len(self.pools[0]), bool)
        for step in steps:
            if mask.sum() <= self.caps[0]:
                break
            if step["kind"] == "static":
                positions = np.flatnonzero(mask)
                rows = self.pools[0][positions]
                masks = []
                for rule in step["stage"]["rules"]:
                    (condition,) = rule["conditions"]
                    values = self.X[0][rows, self.names.index(condition["feature"])]
                    masks.append(condition_mask(condition, values)[0])
                mask[positions[np.logical_and.reduce(masks)]] = False
            else:
                mask = self.proposal(0, mask, step["rule"], step["batch"])[0]
        return self.ids[self.pools[0][mask]]
