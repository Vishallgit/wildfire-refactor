"""Region 10 applies a fixed sequence of conditional removals."""

import numpy as np
from scipy.special import expit

from .oct_shared import col

FEATURES = {
    "score": "Frozen spatial logit",
    "local": "Spatial midrank within 10 km",
    "contrast": "Spatial logit minus nearest 16 mean",
    "climate": "Environmental score trained on 2011-2020 only",
    "balanced": "Balanced rank model fitted to 2011-2020 only",
    "peak": "Environmental score minus nearest 16 mean",
    "history": "Prior October positive rate shrunk toward 16-centre mean with 4 pseudo-observations",
    "known": "Number of known earlier Octobers",
    "last": "Previous August-December fire rate",
    "recent": "January-July known fire rate",
    "age": "July time since fire",
    "green": "July kNDVI",
    "moist": "July surface soil moisture",
    "delta_green": "Change in kNDVI from February-April to May-July",
    "delta_water": "Change in surface soil moisture from February-April to May-July",
    "pulse": "Change in pulse magnitude from February-April to May-July",
    "deep": "July deep soil moisture",
    "rain": "Change in precipitation from February-April to May-July",
    "heat": "May-July mean maximum temperature",
    "share": "Sum of spatial probabilities divided by live owner counts within 10 km",
    "unique": "Sum of spatial probabilities with one live owner within 10 km",
    "load": "Sum of live owner counts within 10 km",
    "value": "Balanced environmental risk divided among live owners and summed within 10 km",
    "cluster": "Total reachable spatial probability within 10 km",
}


def build(d):
    p = d["pool"]
    n = len(p)
    b = d["balanced"]

    def c(key):
        return col(d, key).astype(float)

    a = c("oct_known")
    hist = (np.nan_to_num(c("oct_history")) * a + 4 * c("near_oct_history")) / (a + 4)
    values = dict(
        score=c("spatial_logit"),
        local=c("local_rank10"),
        contrast=c("local_relative_score"),
        climate=c("environmental_risk"),
        balanced=b,
        peak=c("local_risk_peak"),
        history=hist,
        known=a,
        last=c("last_season"),
        recent=c("recent_fire"),
        age=c("tsf_jul"),
        green=c("kndvi_jul"),
        moist=c("awra_s0_jul"),
        delta_green=c("kndvi_quarter_change"),
        delta_water=c("awra_s0_quarter_change"),
        pulse=c("pulse_magnitude_quarter_change"),
        deep=c("awra_ss_jul"),
        rain=c("precipitation_quarter_change"),
        heat=c("tmax_may_jul"),
    )
    reachable = ~d["fixed"] & (d["g"].getnnz(axis=0) > 0)
    g = d["g"][:, reachable].tocsr()
    w = expit(values["score"][reachable])
    return dict(
        X={k: v[p] for k, v in values.items()},
        G=g,
        w=w,
        b=b[reachable],
        n=n,
        k=d["limit"],
        ids=d["ids"][p],
    )


def current(dom, ix):
    v = {k: x[ix] for k, x in dom["X"].items()}
    g = dom["G"][ix]
    counts = np.bincount(g.indices, minlength=g.shape[1])
    m = np.maximum(counts, 1)
    s = dom["w"]
    v.update(
        share=g @ (s / m),
        unique=g @ (s * (counts == 1)),
        load=g @ counts,
        value=g @ (dom["b"] / m),
        cluster=g @ s,
    )
    assert set(v) == set(FEATURES)
    return v


def condition_mask(x, op, q):
    valid = np.isfinite(x)
    f = x[valid]
    if len(f) == 0 or f.min() == f.max():
        return np.zeros(len(x), bool)
    cut = np.quantile(f, q, method="linear")
    assert op in ("<=", ">=")
    return valid & (x <= cut if op == "<=" else x >= cut)


def wrapped_mask(masks, guard):
    n = len(masks[0])
    threshold = (3 * n + 9) // 10
    m = np.logical_and.reduce(masks)
    if (
        guard == "joint30"
        and m.sum() > threshold
        or (guard == "each30" and any(v.sum() > threshold for v in masks))
    ):
        m[:] = False
    return m


def execute(dom, plan):
    ix = np.arange(dom["n"])
    trace = [ix]
    for step in plan:
        if len(ix) > dom["k"] and dom["n"] >= 50:
            v = current(dom, ix)
            removed = wrapped_mask(
                [condition_mask(v[k], op, q) for k, op, q in step["remove_if_all"]], step["guard"]
            )
            ix = ix[~removed]
        trace.append(ix)
    return trace
