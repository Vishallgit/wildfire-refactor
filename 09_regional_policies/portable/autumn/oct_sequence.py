"""Regions 11 to 28 apply the frozen steps and marginal coverage order."""

import numpy as np
from numba import njit

from .common import booster
from .oct_shared import col, peel, rank


def signals(d):
    y = d["y"]
    p = d["pool"]
    a = d["g"]
    deg = np.diff(a.indptr)

    def raw(k):
        return np.asarray(col(d, k), float)

    def R(k):
        return rank(raw(k)[p])

    def near(v):
        return a @ np.asarray(v, dtype=float) / deg

    def L(k):
        return rank(near(rank(raw(k))))

    B = d["balanced"]
    E = raw("environmental_risk")
    S = raw("spatial_logit")
    O = E[p]
    D = E
    W = B[p]
    if y > 2021:
        m = d["auxiliary"][f"models_{y}"]
        assert m["years"] == list(range(2021, y))
        X = d["X"][:, [d["names"].index(k) for k in m["fields"]]]

        def predict(role, x):
            path = f"{role}_{y}"

            model = booster(10, d["region"], path)
            assert model.feature_name() == m["fields"]
            return model.predict(x, num_threads=2)

        O = predict("own", X[p])
        D = predict("domain", X)
        W = predict("owner", X[p])
    known = raw("oct_known")
    count = np.nan_to_num(raw("oct_history")) * known
    base = count.sum() / max(1, known.sum())
    (count + 4 * base) / (known + 4)
    local = (a @ count + 12 * base) / (a @ known + 12)
    empirical = (count[p] + 6 * local) / (known[p] + 6)
    e, b, s, o, dn, w, h, h10, l = map(
        rank, (E[p], B[p], S[p], O, D[p], W, empirical, local, raw("local_rank10")[p])
    )
    cluster = rank(near(rank(E) + rank(B) + rank(D)))
    pact = rank(e + b + o + dn)
    age = R("tsf_jul")
    green = R("kndvi_may_jul")
    gap = 1 - R("recent_fire")
    dry = rank(2 - R("awra_s0_jul") - R("precipitation_may_jul") + R("tmax_jul") - R("vp3pm_jul"))
    cure = rank(
        3 - R("awra_ss_quarter_change") - R("awra_s0_quarter_change") - R("kndvi_quarter_change")
    )
    season = rank((0.3 + age) * (0.3 + green) * (0.3 + gap))
    moisture = rank(R("precipitation_jul") + R("awra_s0_quarter_change") + R("vp3pm_jul"))
    stress = rank(dry + cure + green)
    past = rank(h + h10 + R("oct_7") + L("oct_7"))
    annual = rank(h + R("oct_3") + R("previous_dry_season") + L("last_season"))
    gap10 = rank(2 - L("recent_fire") - L("previous_dry_season"))
    density = rank(a.getnnz(axis=0)[p])
    loc = rank(l + R("local_relative_score") + R("local_risk_peak"))
    dev = rank(pact - 0.6 * cluster)
    q = dict(
        spatial=s,
        env=e,
        balanced=b,
        own=o,
        domain=dn,
        owner=w,
        models=pact,
        cluster=cluster,
        recur=h,
        regional=h10,
        past=past,
        annual=annual,
        season=season,
        green=green,
        age=age,
        gap=gap,
        local=loc,
        contrast=dev,
        local_sp=l,
        stress=stress,
        moist=moisture,
        dry=dry,
        cure=cure,
        sparse=1 - density,
        isolated=1 - s,
        gap10=gap10,
        temperature=R("tmax_may_jul"),
        prior=R("oct_previous"),
        held_water=R("awra_ss_jul"),
        pulse=R("pulse_magnitude_quarter_change"),
        near_green=L("kndvi_jul"),
        ignition=R("ignitions_may_jul"),
        fire_gap=1 - R("last_season"),
        consensus=rank(e + b),
        forest=rank(green + age + h),
        recent=R("current_dry_season"),
        background=rank(cluster + h10 + L("tsf_jul")),
        fuel=rank(cure + season + dry),
        potential=rank(past + e + b + season),
        edge=rank(loc - density),
        robust=rank(np.minimum(e, b) + 0.5 * cluster),
        memory=rank(past + season + gap10),
        rebound=rank(moisture + green + gap10),
    )
    q.update(
        heat=R("tmax_jul"),
        water=R("awra_s0_jul"),
        rain=R("precipitation_may_jul"),
        delta_water=R("awra_s0_quarter_change"),
        delta_deep=R("awra_ss_quarter_change"),
        delta_rain=R("precipitation_quarter_change"),
        delta_green=R("kndvi_quarter_change"),
        delta_heat=R("tmax_quarter_change"),
        vapor=R("vp3pm_jul"),
        tsf_delta=R("tsf_quarter_change"),
        vigor=R("kndvi_jul"),
        last=R("last_season"),
        summer=R("previous_dry_season"),
        october3=R("oct_3"),
        october7=R("oct_7"),
        known=R("oct_known"),
        edge_water=rank(R("awra_s0_jul") - L("awra_s0_jul")),
        drying=rank(R("kndvi_may_jul") - R("kndvi_quarter_change") - R("awra_s0_jul")),
        inverse_local=1 - l,
        density=density,
        regrowth=rank(green + gap + R("precipitation_quarter_change")),
        model_excess=rank(pact - s),
        residual=rank(cluster - s),
        overdue=rank(age + past - gap10),
        logit_mid=rank(-abs(s - 0.45)),
    )
    for key in (
        "awra_s0",
        "awra_ss",
        "kndvi",
        "precipitation",
        "tmax",
        "tsf",
        "pulse_magnitude",
        "vp3pm",
        "cape_dmax",
        "ignitions",
    ):
        for suff in ("_jul", "_may_jul", "_quarter_change"):
            q[key + suff] = R(key + suff)
    for key in d["names"]:
        if key.startswith("numeric_static"):
            q[key] = R(key)
    for name, x in list(q.items()):
        q[name] = rank(x)
    return q


def fields(d, q):
    g = d["g"]
    n = np.diff(g.indptr)

    def smooth(x):
        return rank(g @ rank(x) / n)

    def raw(k):
        return col(d, k).astype("f8")

    for name, k in [
        ("vegetation", "kndvi_jul"),
        ("moisture", "awra_s0_jul"),
        ("deep", "awra_ss_jul"),
        ("time", "tsf_jul"),
        ("temp", "tmax_jul"),
        ("rain", "precipitation_jul"),
        ("greening", "kndvi_quarter_change"),
        ("wetting", "awra_s0_quarter_change"),
        ("prior", "last_season"),
        ("fire", "recent_fire"),
        ("seasonal", "oct_7"),
        ("rainchange", "precipitation_quarter_change"),
        ("env", "environmental_risk"),
    ]:
        q["near_" + name] = smooth(raw(k))
    for key in list(q):
        q[key] = np.rint(1000000.0 * q[key]).astype("i8")
    return q


def condition_mask(x, op, frac):
    valid = np.isfinite(x)
    good = x[valid]
    if not good.size or np.min(good) == np.max(good):
        return np.zeros(len(x), bool)
    cut = np.quantile(good, frac, method="linear")
    assert op in ("<=", ">=")
    return valid & (x <= cut if op == "<=" else x >= cut)


def wrapped_mask(terms, guard):
    result = np.logical_and.reduce(terms)
    bound = (3 * len(result) + 9) // 10
    if guard == "each30" and any(t.sum() > bound for t in terms):
        result[:] = False
    elif guard == "joint30" and result.sum() > bound:
        result[:] = False
    return result


@njit
def filter_batch(ptr, cols, fixed, degree, proposal, radius_loss):
    count = degree.copy()
    dropped = np.zeros(len(proposal), np.bool_)
    for h, i in enumerate(proposal):
        lost = 0
        for t in range(ptr[i], ptr[i + 1]):
            j = cols[t]
            if not fixed[j] and count[j] == 1:
                lost += 1
                if lost > radius_loss:
                    break
        if lost <= radius_loss:
            dropped[h] = True
            for t in range(ptr[i], ptr[i + 1]):
                count[cols[t]] -= 1
    return dropped


def apply_mask(d, ix, degree, mask, rule):
    count = int(mask.sum())
    if not count or len(ix) - count < d["limit"]:
        return ix
    proposed = ix[mask][::-1].copy()
    a = d["g"]
    lim = rule["exclusive_limit"]
    drop = proposed[filter_batch(a.indptr, a.indices, d["fixed"], degree, proposed, lim)]
    keep = np.ones(len(d["pool"]), bool)
    keep[drop] = False
    return ix[keep[ix]]


def action(d, q, ix, rule):
    n = len(d["pool"])
    k = d["limit"]
    if n < 50 or len(ix) <= k:
        return ix
    m = wrapped_mask(
        [condition_mask(q[h][ix], op, a) for h, op, a in rule["remove_if_all"]], rule["guard"]
    )
    return apply_mask(d, ix, d["g"][ix].getnnz(axis=0), m, rule)


def marginal(d, q, ix, spec):
    a = d["g"][ix]
    x = np.rint(1000000.0 * rank(sum((w * q[h][ix] for h, w in spec["scores"])))).astype("i8")
    seq = peel(a.indptr, a.indices, a.shape[1], x, (~d["fixed"]).astype("i8"), spec["price"])
    return ix[seq]


def execute(d, q, rule):
    n = len(d["pool"])
    k = d["limit"]
    ix = np.arange(n)
    states = [ix]
    for step in rule["sequence"]:
        ix = action(d, q, ix, step)
        states.append(ix)
    if rule.get("marginal") and len(ix) > k:
        order = (area_order if d["small"] else marginal)(d, q, ix, rule["marginal"])
        for i in sorted(
            {len(ix) - (len(ix) - k) * j // 10 for j in range(1, 11)} - {len(ix)}, reverse=True
        ):
            states.append(np.sort(order[:i]))
    return states


def smooth(d, q, g):
    p = d["pool"]
    den = np.diff(g.indptr)
    for key in [
        "spatial_logit",
        "kndvi_may_jul",
        "kndvi_quarter_change",
        "awra_s0_quarter_change",
        "awra_ss_may_jul",
        "precipitation_may_jul",
        "precipitation_quarter_change",
        "tsf_jul",
        "recent_fire",
        "oct_history",
        "ignitions_may_jul",
        "cape_dmax_jul",
        "tmax_quarter_change",
        "vp3pm_jul",
        "environmental_risk",
    ]:
        x = rank(col(d, key))
        for j in range(1, 4):
            x = g @ x / den
            if j == 3 or (
                j == 1
                and key in ("spatial_logit", "ignitions_may_jul", "kndvi_may_jul", "cape_dmax_jul")
            ):
                q["avg" + str(j) + "_" + key] = np.rint(1000000.0 * rank(x[p])).astype("i8")
    return (d, q)


def active(n, k):
    return n - k > max(1, k // 80)


def smooth_action(d, q, ix, rule):
    k = d["limit"]
    if not active(len(ix), k):
        return ix
    mask = wrapped_mask(
        [condition_mask(q[h][ix], op, a) for h, op, a in rule["remove_if_all"]], rule["guard"]
    )
    if len(ix) - int(mask.sum()) < k:
        return ix
    if rule["exclusive_limit"] == 1000:
        return ix[~mask]
    return apply_mask(d, ix, d["g"][ix].getnnz(axis=0), mask, rule)


def smooth_execute(d, q, rule):
    n = len(d["pool"])
    k = d["limit"]
    ix = np.arange(n)
    states = [ix]
    for step in rule["sequence"]:
        ix = smooth_action(d, q, ix, step)
        states.append(ix)
    if rule.get("marginal") and len(ix) > k:
        order = (area_order if d["small"] else marginal)(d, q, ix, rule["marginal"])
        for i in sorted(
            {len(ix) - (len(ix) - k) * j // 10 for j in range(1, 11)} - {len(ix)}, reverse=True
        ):
            states.append(np.sort(order[:i]))
    return states


def small(d, g):
    p = d["pool"]

    def f(key):
        return col(d, key).astype(float)

    known = f("oct_known")
    recur = np.nan_to_num(f("oct_history")) * known
    rate = recur.sum() / max(known.sum(), 1.0)
    freq = (recur + 4 * rate) / (known + 4)
    den = np.diff(d["g"].indptr)

    def local(x):
        return d["g"] @ x / den

    def raw(key):
        return f(key)[p]

    def R(key):
        return rank(raw(key))

    q = dict(
        spatial=raw("spatial_logit"),
        local_sp=raw("local_rank10"),
        recurrence=freq[p],
        known=known[p],
        local_history=local(freq),
        age=raw("tsf_jul"),
        fuel=raw("kndvi_may_jul"),
        moisture=raw("awra_ss_may_jul"),
        recent=raw("recent_fire"),
        rain=raw("precipitation_may_jul"),
        wetting=raw("awra_s0_quarter_change"),
        greening=raw("kndvi_quarter_change"),
        heat=raw("tmax_may_jul"),
        density=local(d["g"].getnnz(axis=0).astype(float)),
        drying=2 - R("awra_s0_quarter_change") - R("kndvi_quarter_change"),
        dry=2 - R("awra_ss_may_jul") - R("precipitation_may_jul") + R("tmax_may_jul"),
    )
    for k, x in list(q.items()):
        if k in ("known", "density", "dry", "drying"):
            continue
        q["rank_" + k] = np.rint(1000000.0 * rank(x)).astype("i8")
    q["rank_dry"] = np.rint(1000000.0 * rank(q["dry"])).astype("i8")
    return (d, q)


def area_order(d, q, ix, spec):
    a = d["g"][ix]
    x = np.rint(1000000.0 * rank(sum((w * q[h][ix] for h, w in spec["scores"])))).astype("i8")
    seq = peel(
        a.indptr,
        a.indices,
        a.shape[1],
        x,
        np.rint(1000 * d["area"] * ~d["fixed"]).astype("i8"),
        spec["price"],
    )
    return ix[seq]


def apply(d, g, recipe):
    r = d["region"]
    d["small"] = r == 18 or r >= 21
    if d["small"]:
        _, q = small(d, g)
    else:
        q = fields(d, signals(d))
        if r >= 16:
            _, q = smooth(d, q, g)
            return smooth_execute(d, q, recipe)[-1]
    return execute(d, q, recipe)[-1]
