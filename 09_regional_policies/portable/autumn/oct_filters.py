"""Region 5 uses climate ranks and region 6 uses fixed neighbour filters."""

import numpy as np
from scipy.special import expit


def mid(x):
    valid = np.isfinite(x)
    a = np.sort(x[valid])
    out = np.full(len(x), 0.5)
    if len(a):
        out[valid] = (np.searchsorted(a, x[valid], "left") + np.searchsorted(a, x[valid], "right")) / (
            2 * len(a)
        )
    return out


def direct(d, rule):
    p = d["pool"]
    n = len(p)
    remain = list(range(n))
    states = [np.array(remain, dtype=int)]
    if n < 50:
        return states

    def r(key):
        return mid(d["X"][p, d["names"].index(key)])

    hot = (r("tmax_may_jul") + r("tmax_quarter_change")) * (1 - r("awra_s0_jul"))
    stress = (
        2 - r("awra_s0_quarter_change") - r("kndvi_quarter_change") + r("kndvi_may_jul") + r("tsf_jul")
    ) / 4
    dry = (
        3 - r("awra_s0_may_jul") - r("awra_ss_jul") - r("cape_dmax_may_jul") + r("tmax_quarter_change")
    ) / 4
    z = {
        "hot": mid(hot),
        "stress": mid(stress),
        "dry": mid(dry),
        "high_tmax_jul": r("tmax_jul"),
        "low_kndvi_jul": 1 - r("kndvi_jul"),
    }
    for tick, key in rule:
        remain.sort(key=lambda j: (-z[key][j], j))
        del remain[n * tick // 100 :]
        states.append(np.array(sorted(remain), dtype=int))
    return states


def limit(n):
    return n if n < 50 else n // 100


def fields(d, ix):
    g = d["G"][ix]
    m = np.bincount(g.indices, minlength=g.shape[1])
    return dict(
        score=d["logit"][ix],
        local=d["local"][ix],
        share=g @ (d["w"] / np.maximum(1, m)),
        unique=g @ (d["w"] * (m == 1)),
        pressure=g @ m,
        cluster=g @ d["w"],
    )


def condition_mask(values, op, q):
    x = np.asarray(values, dtype=float)
    ok = np.isfinite(x)
    f = x[ok]
    if not len(f) or np.min(f) == np.max(f):
        return (np.zeros(len(x), bool), None)
    cut = float(np.quantile(f, q, method="linear"))
    assert op in ("<=", ">=")
    return (ok & (x <= cut if op == "<=" else x >= cut), cut)


def wrapped_mask(parts, guard):
    joint = np.logical_and.reduce(parts)
    n = len(joint)
    bound = (3 * n + 9) // 10
    if guard == "each30" and any(x.sum() > bound for x in parts):
        joint[:] = False
    elif guard == "joint30" and joint.sum() > bound:
        joint[:] = False
    return joint


def step(values, rule, cache=None):
    if cache is None:
        cache = {}
    parts = []
    cuts = []
    for name, op, q in rule["remove_if_all"]:
        k = (name, op, q)
        if k not in cache:
            cache[k] = condition_mask(values[name], op, q)
        part, cut = cache[k]
        parts.append(part)
        cuts.append(cut)
    return (wrapped_mask(parts, rule["guard"]), cuts)


def execute(d, sequence):
    n = len(d["ids"])
    ix = np.arange(n)
    steps = [ix]
    if n < 50:
        return steps
    for rule in sequence:
        if len(ix) <= limit(n):
            break
        mask, _ = step(fields(d, ix), rule)
        ix = ix[~mask]
        steps.append(ix)
    return steps


def region6(ids, score, p, fixed, G, rule):
    v = score.astype(float)
    prob = expit(v)
    ii = np.repeat(np.arange(len(p)), np.diff(G.indptr))
    neighborhood = v[G.indices]
    center = v[p[ii]]
    local = np.bincount(
        ii, weights=(neighborhood < center) + 0.5 * (neighborhood == center), minlength=len(p)
    ) / np.diff(G.indptr)
    dynamic = (G.getnnz(axis=0) > 0) & ~fixed
    G = G[:, dynamic]
    d = dict(ids=ids[p], p=prob[p], logit=v[p], local=local, G=G, w=prob[dynamic], pool=p)
    return d["ids"][execute(d, rule)[-1]]
