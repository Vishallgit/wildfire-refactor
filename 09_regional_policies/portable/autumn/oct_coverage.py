"""Regions 8 and 9 use gated neighbour coverage."""

from heapq import heapify, heappop, heappush

import numpy as np
from numba import njit

from .common import booster
from .oct_shared import col, peel, rank


def signals(d):
    y = d["y"]
    p = d["pool"]
    n = len(p)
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
    freq = (count + 4 * base) / (known + 4)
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
    for k in [
        "spatial",
        "env",
        "balanced",
        "own",
        "models",
        "potential",
        "cluster",
        "past",
        "season",
        "robust",
        "regional",
    ]:
        for j in [
            "spatial",
            "env",
            "balanced",
            "stress",
            "moist",
            "dry",
            "season",
            "green",
            "local",
            "gap10",
            "past",
            "age",
            "sparse",
            "isolated",
            "owner",
            "cure",
            "cluster",
            "annual",
        ]:
            if j != k:
                q[k + "*" + j] = rank((q[k] + 0.2) * (0.5 + q[j]))
    from scipy.special import ndtri

    def z(v):
        return ndtri(np.clip(rank(v), 0.005, 0.995))

    M = np.stack([z(v) for v in (e, b, dn, o)])
    ctr = np.median(M, axis=0)
    mad = np.median(abs(M - ctr), axis=0)
    prior = z(z(h10) + 0.5 * z(h))

    def diffuse(x):
        return z(near(a.T @ x / np.maximum(1, a.getnnz(axis=0))))

    sm = diffuse(ctr)
    terms = dict(
        stable=ctr - mad,
        history=prior,
        model=ctr,
        area=sm,
        exposure=z(z(e) + prior),
        lower=z(np.min(M, axis=0)),
        local=z(z(cluster) + 0.5 * prior),
        spatial=z(s),
        weather=z(dry + stress),
        support=z(z(b) + 0.5 * z(w)),
        growth=z(green + gap10 + age),
        joint=z(ctr + prior + z(s)),
    )
    modifiers = dict(
        local=z(l),
        fuel=z(season),
        age=z(age),
        dry=z(dry),
        wet=z(moisture),
        spatial=z(s),
        owner=z(w),
        green=z(green),
        env=z(e),
        prior=prior,
        temperature=z(R("tmax_jul")),
        edge=ctr - sm,
        spread=z(1 - density),
    )
    for key, v in terms.items():
        q["z_" + key] = rank(v)
        for name, x in modifiers.items():
            q["z_" + key + "_" + name] = rank(v + 0.6 * x)
    context = rank(rank(E) + rank(D) + rank(B) + rank(freq))
    c = dict(
        uniform=np.ones(len(B)),
        history=0.12 + rank(freq) ** 2,
        models=0.08 + context**3,
        balanced=0.15 + rank(B) ** 2,
        soft=0.4 + 0.6 * context,
        spatial=0.15 + rank(S) ** 2,
    )
    multiplicity = a.getnnz(axis=0)
    needs = (multiplicity > 0) & ~d["fixed"]
    budget = d["limit"]
    redundancy = multiplicity[needs].sum() / max(1, needs.sum()) * budget / n
    concentrate = 1.0 / (1.0 + redundancy**3)
    green_all = rank(raw("kndvi_may_jul"))
    dry_all = rank(
        rank(raw("tmax_jul"))
        - rank(raw("precipitation_may_jul"))
        - rank(raw("awra_s0_jul"))
        - rank(raw("vp3pm_jul"))
    )
    f_all = rank(rank(raw("tsf_jul")) + green_all - rank(raw("recent_fire")))
    for key, value in dict(
        climate=dry_all,
        fuel=f_all,
        env=rank(E),
        forest=green_all,
        history=rank(freq),
        spatial=rank(S),
        owner=rank(D),
        joint=context,
        moist=rank(raw("awra_ss_jul")),
        recovery=rank(f_all + rank(raw("precipitation_quarter_change"))),
        contrast=rank(context - rank(S)),
        thin=1 - rank(multiplicity),
        season=rank(B),
    ).items():
        c["focus_" + key] = (1 - concentrate) * (0.45 + 0.55 * context) + concentrate * (
            0.005 + value**5
        )
    return (
        {k: np.rint(rank(v) * 1000000).astype("i8") for k, v in q.items()},
        {k: np.where(d["fixed"], 0, np.rint(v * 1000)).astype("i8") for k, v in c.items()},
    )


GATES = {
    "none": [],
    "score": [[("spatial", 0.25)]],
    "joint": [[("env", 0.5), ("past", 0.5)], [("models", 0.5), ("season", 0.5), ("dry", 0.75)]],
    "reverse": [[("models", 0.5), ("season", 0.5), ("dry", 0.75)], [("env", 0.5), ("past", 0.5)]],
    "water": [[("cure", 0.5), ("dry", 0.5)], [("green", 0.5), ("gap10", 0.5), ("models", 0.75)]],
    "consensus": [[("balanced", 0.25)], [("env", 0.5), ("local", 0.5)]],
    "rank": [[("local_sp", 0.5), ("past", 0.5), ("green", 0.5)], [("models", 0.5), ("cluster", 0.5)]],
    "overlap": [[("sparse", 0.25), ("owner", 0.5)], [("recur", 0.5), ("age", 0.5), ("balanced", 0.5)]],
    "age": [[("age", 0.25)], [("season", 0.5), ("env", 0.5)]],
    "dry": [[("stress", 0.25)], [("recur", 0.5), ("green", 0.5)]],
    "history": [[("past", 0.25)], [("annual", 0.5), ("season", 0.5)]],
    "habitat": [[("forest", 0.5), ("background", 0.5)], [("gap", 0.5), ("age", 0.5), ("season", 0.5)]],
    "climate": [[("env", 0.5), ("moist", 0.5)], [("temperature", 0.5), ("cure", 0.5), ("past", 0.5)]],
}


@njit
def safe(ptr, edges, fixed, alive, proposal):
    n = np.zeros(len(fixed), np.int32)
    for i in alive:
        for t in range(ptr[i], ptr[i + 1]):
            n[edges[t]] += 1
    ok = np.zeros(len(proposal), np.bool_)
    for r, i in enumerate(proposal):
        allowed = True
        for t in range(ptr[i], ptr[i + 1]):
            z = edges[t]
            if not fixed[z] and n[z] == 1:
                allowed = False
                break
        if allowed:
            ok[r] = True
            for t in range(ptr[i], ptr[i + 1]):
                n[edges[t]] -= 1
    return ok


def gate(d, q, name):
    a = d["g"]
    n = a.shape[0]
    keep = np.arange(n)
    dropped = []
    cuts = []
    for cond in GATES[name]:
        mask = np.ones(len(keep), bool)
        for key, frac in cond:
            x = q[key][keep]
            ok = np.isfinite(x)
            if not ok.any() or np.ptp(x[ok]) == 0:
                mask[:] = False
                break
            mask &= ok & (x <= np.quantile(x[ok], frac, method="linear"))
        if mask.sum() > (3 * len(keep) + 9) // 10 or len(keep) - mask.sum() < d["limit"]:
            mask[:] = False
        proposed = keep[mask][::-1].copy()
        cut = proposed[safe(a.indptr, a.indices, d["fixed"], keep, proposed)]
        dropped.extend(cut)
        keep = keep[~np.isin(keep, cut)]
        cuts.append(len(keep))
    return (keep, np.asarray(dropped, int), cuts, a if len(keep) == n else a[keep])


@njit
def resilient(ptr, ind, rev, ri, x, w, price, beta):
    m = len(x)
    counts = np.diff(rev).copy()
    cost = 100 * x.copy()
    for j in range(len(counts)):
        if counts[j] == 1:
            cost[ri[rev[j]]] += 100 * price * w[j]
        if counts[j] == 2:
            for h in range(rev[j], rev[j + 1]):
                cost[ri[h]] += beta * price * w[j]
    queue = [(cost[i], -i) for i in range(m)]
    heapify(queue)
    live = np.ones(m, np.bool_)
    path = np.empty(m, np.int32)
    for st in range(m):
        while True:
            fee, neg = heappop(queue)
            i = -neg
            if fee == cost[i]:
                break
            heappush(queue, (cost[i], neg))
        live[i] = False
        path[m - 1 - st] = i
        for h in range(ptr[i], ptr[i + 1]):
            j = ind[h]
            counts[j] -= 1
            if counts[j] == 1 or counts[j] == 2:
                inc = price * w[j] * (100 - beta if counts[j] == 1 else beta)
                for k in range(rev[j], rev[j + 1]):
                    if live[ri[k]]:
                        cost[ri[k]] += inc
    return path


def path(sig, step, rule):
    key, cover, price, beta, name = rule
    keep, dropped, cuts, a = step
    x = sig[0][key][keep]
    w = sig[1][cover]
    if beta:
        t = a.tocsc()
        seq = resilient(a.indptr, a.indices, t.indptr, t.indices, x, w, price, beta)
    else:
        seq = peel(a.indptr, a.indices, a.shape[1], x, w, price)
    return np.r_[keep[seq], dropped[::-1]]


def enrich(d, sig):
    q, c = sig
    a = d["g"]
    p = d["pool"]
    n = len(p)

    def raw(k):
        return np.array(col(d, k), float)

    def R(k):
        return rank(raw(k))

    counts = a.getnnz(axis=0)
    needed = (counts > 0) & ~d["fixed"]
    redundancy = counts[needed].mean() * d["limit"] / n
    difficulty = 1 / (1 + (redundancy / 0.55) ** 4)
    env = R("environmental_risk")
    bal = rank(d["balanced"])
    water = rank(R("awra_s0_jul") + R("awra_ss_jul") + R("precipitation_may_jul"))
    heat = rank(R("tmax_jul") - R("vp3pm_jul"))
    history = rank((np.nan_to_num(raw("oct_history")) * raw("oct_known") + 0.1) / (raw("oct_known") + 5))
    fuel = rank(R("tsf_jul") + R("kndvi_may_jul") - R("recent_fire"))
    recovery = rank(
        R("pulse_magnitude_quarter_change") + R("awra_s0_quarter_change") + R("kndvi_quarter_change")
    )

    def smooth(v):
        return rank(a @ v / np.diff(a.indptr))

    def surface(v):
        return rank(a.T @ v / np.maximum(1, counts))

    local = surface(smooth(env + bal))
    thin = 1 - rank(counts)
    pooled = rank(env + bal + local)
    mix = dict(
        env=env,
        bal=bal,
        patch=local,
        pooled=pooled,
        rare=thin,
        margin=rank(pooled + thin),
        local_env=rank(env + local),
        fuel=fuel,
        canopy=R("kndvi_may_jul"),
        history=history,
        weather=rank(heat - water),
        dry=1 - water,
        water=water,
        heat=heat,
        change=recovery,
        remote=rank(pooled - R("spatial_logit")),
        ecology=rank(pooled + fuel),
        contrast=rank(env - local),
        new_growth=rank(env + recovery),
        temperate=rank(pooled - heat),
        scarce=rank(bal + thin + history),
    )
    for name, v in mix.items():
        value = (1 - difficulty) * (0.05 + 0.95 * pooled**3) + difficulty * (0.003 + v**10)
        c["scarce_" + name] = np.where(d["fixed"], 0, np.rint(1000 * value)).astype("i8")
    for name in (
        "cluster",
        "cluster*green",
        "cluster*owner",
        "env*owner",
        "z_local_env",
        "z_local_prior",
        "balanced*green",
        "cluster*cure",
        "models*sparse",
        "balanced*sparse",
        "robust*sparse",
        "env",
        "balanced",
        "z_joint_green",
        "z_area_wet",
        "z_local_green",
    ):
        x = q[name] * 1e-06
        for power in (4, 12):
            q[name + "^" + str(power)] = np.rint(1000000.0 * (0.05 * x + 0.95 * x**power)).astype("i8")
    return (q, c)


def adapt(d, sig):
    q, c = enrich(d, sig)
    g = d["g"]
    n = g.shape[0]
    k = d["limit"]
    count = g.getnnz(axis=0)
    exposed = (count > 0) & ~d["fixed"]
    rho = float(count[exposed].mean()) * k / n
    for mode, scale in [
        ("linear", min(1, rho)),
        ("soft", rho / (rho + 0.4)),
        ("square", rho**2 / (rho**2 + 0.25)),
        ("peak", rho * rho / (rho * rho + 0.16) / (1 + 0.4 * rho)),
        ("slope", 1 - np.exp(-(rho**2))),
    ]:
        for cov in [
            "scarce_bal",
            "scarce_canopy",
            "scarce_temperate",
            "scarce_env",
            "scarce_margin",
            "scarce_local_env",
            "scarce_pooled",
            "scarce_fuel",
            "scarce_weather",
            "scarce_joint",
            "models",
            "focus_env",
            "focus_weather",
            "focus_history",
            "balanced",
            "uniform",
            "soft",
        ]:
            if cov in c:
                c[mode + "_" + cov] = np.rint(c[cov] * scale).astype("i8")

    def raw(k):
        return col(d, k).astype(float)

    def standard(k):
        return rank(q[k])

    for j in [
        "green",
        "cure",
        "owner",
        "env",
        "sparse",
        "local",
        "regional",
        "balanced",
        "age",
        "past",
        "pulse",
        "dry",
    ]:
        for alpha in (2, 4):
            q["local" + str(alpha) + "_" + j] = np.rint(
                1000000.0 * rank(alpha * standard("cluster") + standard(j))
            ).astype("i8")
    return (q, c)
