"""Apply serial geographic thinning to the ordered May region 2 candidates."""

import numpy as np
from scipy.sparse import tril
from scipy.stats import rankdata


def rank(x):
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if ok.any():
        out[ok] = (rankdata(x[ok], method="average") - 0.5) / ok.sum()
    return out


class Panel:
    def __init__(self, y, d, g):
        self.year = y
        self.ix = d[f"pool_{y}"]
        self.ids = d["ids"][self.ix]
        self.cap = int(d[f"cap_{y}"])
        names = d["names"].tolist()
        xx = d[f"feature_{y}"][self.ix]
        mapping = {
            "forecast": "model_C__full_G_percentile_rank",
            "seasonal": "May_donor_blend",
            "donor7": "May_donor_boost7",
            "donor23": "May_donor_boost23",
            "recurrence": "May_prior_rate",
            "recent": "May_recent_rate",
            "history": "May_local_rate",
            "analog": "May_climate_analog",
            "footprint": "May_analog_footprint",
            "gap": "May_years_since",
            "rain": "precipitation__lag00",
            "rain_change": "precipitation__recent3_minus_prior3",
            "soil": "awra_sd__lag00",
            "soil_change": "awra_sd__recent3_minus_prior3",
            "veg": "kndvi__lag00",
            "veg_change": "kndvi__recent3_minus_prior3",
            "temp": "tmax__lag00",
            "temp_change": "tmax__recent3_minus_prior3",
            "et": "awra_etot__lag00",
            "tsf": "tsf__lag00",
        }
        self.v = {k: xx[:, names.index(v)] for k, v in mapping.items()}
        self.g = g[self.ix].tocsr()
        self.near = g[self.ix][:, self.ix].tocsr()
        self.strong = tril(self.near, k=-1, format="csr")
        self.domain = g.shape[0]

    def fields(self, pos):
        v = {k: a[pos] for k, a in self.v.items()}
        edges = self.g[pos]
        degree = edges.getnnz(axis=0)
        v["exclusive"] = edges @ (degree == 1).astype(np.int32)
        v["shared"] = edges @ np.divide(
            1.0, degree, out=np.zeros(len(degree)), where=degree > 0
        )
        sites = edges.getnnz(axis=1)
        v["exclusive_fraction"] = v["exclusive"] / sites
        mask = np.zeros(len(self.ids), np.int32)
        mask[pos] = 1
        v["nearby"] = (self.strong @ mask)[pos]
        local = self.near[pos][:, pos]
        v["density"] = local.getnnz(axis=1) - 1
        f = rank(v["forecast"])
        s = rank(v["seasonal"])
        v["model_donor"] = 0.4 * f + 0.6 * s
        v["analog_mix"] = 0.3 * f + 0.3 * s + 0.4 * rank(v["analog"])
        v["edge_mix"] = 0.4 * f + 0.3 * s + 0.3 * rank(v["shared"])
        v["local_peak"] = 0.6 * f + 0.4 * rank(f - (local @ f) / (v["density"] + 1))
        return v


def predicates(values, terms):
    groups = {}
    out = {}
    for name, side, q in terms:
        groups.setdefault(name, []).append((side, q))
    for name, conditions in groups.items():
        x = values[name]
        finite = np.isfinite(x)
        qs = sorted(
            {
                q if side == "low" else 1 - q
                for side, q in conditions
                if side != "atleast"
            }
        )
        varied = finite.any() and np.ptp(x[finite]) > 0
        thresholds = (
            dict(zip(qs, np.quantile(x[finite], qs, method="linear")))
            if varied and qs
            else {}
        )
        for side, q in conditions:
            out[(name, side, q)] = (
                (finite & (x >= q))
                if side == "atleast"
                else np.zeros(len(x), bool)
                if not varied
                else finite
                & ((x <= thresholds[q]) if side == "low" else x >= thresholds[1 - q])
            )
    return out


def serial(
    p, start, risk_weights, protected, radius, loss, graphs, cap=None, gate=None
):
    """Deterministic weakest-first deletion, multiplicities updated after each removal."""
    cap = p.cap if cap is None else cap
    g = graphs[radius][p.ix].tocsr()
    g.sort_indices()
    f, s, a = [rank(p.v[k]) for k in ("forecast", "seasonal", "analog")]
    risk = risk_weights[0] * f + risk_weights[1] * s + risk_weights[2] * a
    keep = np.zeros(len(p.ids), np.uint8)
    keep[start] = 1
    if protected == "all":
        protect = np.ones(p.domain, np.uint8)
    else:
        protect = np.zeros(p.domain, np.uint8)
        chosen = (
            np.arange(len(p.ids))
            if protected == "pool"
            else np.flatnonzero((s >= float(protected)) | (f >= float(protected)))
        )
        protect[p.ix[chosen]] = 1
    eligible = start
    if gate:
        table = predicates(p.fields(start), [tuple(t) for t in gate])
        eligible = start[np.logical_and.reduce([table[tuple(t)] for t in gate])]
    order = eligible[np.lexsort((p.ids[eligible], risk[eligible]))].astype(np.int32)

    # Protect centres still reached by only one survivor. Refresh after each removal.
    live = int(keep.sum())
    degree = np.asarray(g.T @ keep.astype(np.int32)).ravel()
    for i in order:
        if live <= cap:
            break
        neighbours = g.indices[g.indptr[i] : g.indptr[i + 1]]
        if np.count_nonzero(protect[neighbours] & (degree[neighbours] == 1)) > loss:
            continue
        keep[i] = 0
        live -= 1
        degree[neighbours] -= 1
    return np.flatnonzero(keep).astype(np.int32)
