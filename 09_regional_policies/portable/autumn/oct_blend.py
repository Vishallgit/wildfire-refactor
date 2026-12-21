"""Regions 3, 4 and 7 share a spatial and seasonal scoring policy."""

import numpy as np
from scipy.special import expit

from .common import booster
from .oct_shared import col, peel, rank

MIX = {
    "spatial": (100, 0, 0, 0),
    "mostly_spatial": (75, 15, 10, 0),
    "balanced": (40, 30, 20, 10),
    "environment": (20, 20, 60, 0),
    "earlier_exact": (15, 70, 10, 5),
    "recurrence": (25, 10, 25, 40),
}


def signals(d):
    y = d["y"]
    p = d["pool"]
    env = col(d, "environmental_risk")
    if y == 2021:
        own = env[p]
        domain = env
        resp = env[p]
    else:
        receipts = d["auxiliary"][f"models_{y}"]
        assert receipts["years"] == list(range(2021, y))
        x = d["X"][:, [d["names"].index(n) for n in receipts["fields"]]]

        def score(name, rows):
            path = f"{name}_{y}"

            return booster(10, d["region"], path).predict(rows, num_threads=2)

        own = score("own", x[p])
        domain = score("domain", x)
        resp = score("owner", x[p])
    known = col(d, "oct_known")[p]
    freq = np.nan_to_num(col(d, "oct_history")[p])
    # Region 7 uses the full domain's known history as its shrinkage prior.
    prior = np.nanmean(col(d, "oct_history")) if d["region"] == 7 else np.mean(freq)
    shrunk = (freq * known + 3 * prior) / (known + 3)
    risk = np.maximum(1, np.rint(1000000.0 * (0.7 * domain + 0.3 * env))).astype("i8")
    recurrence = (
        0.55 * rank(shrunk)
        + 0.15 * rank(col(d, "local_rank10")[p])
        + 0.15 * rank(-col(d, "awra_s0_quarter_change")[p])
        + 0.15 * rank(-col(d, "kndvi_quarter_change")[p])
    )
    columns = np.vstack([rank(col(d, "spatial_logit")[p]), rank(own), rank(env[p]), recurrence])
    scores = {key: np.rint(10000.0 * (np.asarray(w) @ columns)).astype("i8") for key, w in MIX.items()}
    return (scores, risk, np.rint(100000.0 * rank(resp)).astype("i8"))


def path(d, q, c, rule):
    name, pen, w = rule
    a = d["g"]
    exact = np.rint(1000000.0 * rank(q[name])).astype("i8")
    coverage = np.where(d["fixed"], 0, np.rint(1000 * c[pen])).astype("i8")
    return peel(a.indptr, a.indices, a.shape[1], exact, coverage, int(w))


def build_three(d):
    p = d["pool"]
    bal = d["balanced"]
    env = col(d, "environmental_risk")
    scores, risk, owner = signals(d)

    def r(s):
        return rank(col(d, s)[p])

    def rr(v):
        return rank(v[p])

    def mn(v):
        return d["g"] @ np.array(v, dtype=float) / np.diff(d["g"].indptr)

    v = rr(env)
    b = rr(bal)
    o = rank(scores["earlier_exact"])
    s = r("spatial_logit")
    l = r("local_rank10")
    hist = np.nan_to_num(col(d, "oct_history"))
    cnt = col(d, "oct_known")
    rec = rr((hist * cnt + 4 * hist.mean()) / (cnt + 4))
    dry = (
        3 - r("awra_s0_may_jul") - r("awra_ss_jul") - r("cape_dmax_may_jul") + r("tmax_quarter_change")
    ) / 4
    stress = (
        2 - r("awra_s0_quarter_change") - r("kndvi_quarter_change") + r("kndvi_may_jul") + r("tsf_jul")
    ) / 4
    fuel = np.sqrt((1 - r("recent_fire")) * r("tsf_jul")) * r("kndvi_may_jul")
    a = rank(0.4 * v + 0.4 * b + 0.2 * o)
    sm = rank(mn(rank(bal) + rank(env)))
    q = {
        "old": scores["environment"] / 1000000.0,
        "season": b,
        "env": v,
        "earlier": o,
        "blend": a,
        "local": rank(a - sm * 0.5),
        "context": rank(0.55 * a + 0.45 * sm),
        "recur": rank(0.55 * rec + 0.3 * stress + 0.15 * l),
        "joint": rank(a * dry * stress),
        "stress": rank(stress),
        "fuel": rank(fuel),
        "dry": rank(dry),
        "fuel_season": rank(fuel * dry * b),
        "decay": rank((1 - s) * a),
        "spatial": s,
    }
    c = {
        "uniform": np.ones(len(bal)),
        "regular": 0.35 + 0.65 * rank(risk + 1000000.0 * bal),
        "risk": 0.05 + rank(risk + 1000000.0 * bal) ** 2,
    }
    return (q, c)


def build_four(d):
    p = d["pool"]
    bal = d["balanced"]
    env = col(d, "environmental_risk")
    scores, risk, owner = signals(d)

    def r(s):
        return rank(col(d, s)[p])

    def rr(v):
        return rank(v[p])

    def mn(v):
        return d["g"] @ np.array(v, dtype=float) / np.diff(d["g"].indptr)

    v = rr(env)
    b = rr(bal)
    o = rank(scores["earlier_exact"])
    s = r("spatial_logit")
    l = r("local_rank10")
    hist = np.nan_to_num(col(d, "oct_history"))
    cnt = col(d, "oct_known")
    if d["region"] == 7:
        h = col(d, "oct_history")
        hist = np.where(cnt > 0, h, np.nanmean(h))
    rec = rr((hist * cnt + 4 * hist.mean()) / (cnt + 4))
    dry = (
        3 - r("awra_s0_may_jul") - r("awra_ss_jul") - r("cape_dmax_may_jul") + r("tmax_quarter_change")
    ) / 4
    stress = (
        2 - r("awra_s0_quarter_change") - r("kndvi_quarter_change") + r("kndvi_may_jul") + r("tsf_jul")
    ) / 4
    fuel = np.sqrt((1 - r("recent_fire")) * r("tsf_jul")) * r("kndvi_may_jul")
    a = rank(0.4 * v + 0.4 * b + 0.2 * o)
    sm = rank(mn(rank(bal) + rank(env)))
    q = {
        "old": scores["environment"] / 1000000.0,
        "season": b,
        "env": v,
        "earlier": o,
        "blend": a,
        "local": rank(a - sm * 0.5),
        "context": rank(0.55 * a + 0.45 * sm),
        "recur": rank(0.55 * rec + 0.3 * stress + 0.15 * l),
        "joint": rank(a * dry * stress),
        "stress": rank(stress),
        "fuel": rank(fuel),
        "dry": rank(dry),
        "fuel_season": rank(fuel * dry * b),
        "decay": rank((1 - s) * a),
        "spatial": s,
    }
    c = {
        "uniform": np.ones(len(bal)),
        "regular": 0.35 + 0.65 * rank(risk + 1000000.0 * bal),
        "risk": 0.05 + rank(risk + 1000000.0 * bal) ** 2,
    }
    q.update({k: rank(v) for k, v in scores.items()})
    q["owner"] = rank(owner)
    q["loc"] = l
    q["dry_delta"] = rank((1 - r("awra_s0_quarter_change")) * (1 - r("kndvi_quarter_change")))
    q["recency"] = rank((1 - r("recent_fire")) * r("tsf_jul") * (1 - r("last_season")))
    q["history"] = rec
    q["hot"] = rank((r("tmax_may_jul") + r("tmax_quarter_change")) * (1 - r("awra_s0_jul")))
    q["fuel_age"] = rank(
        (1 - r("last_season")) * (1 - r("recent_fire")) * r("kndvi_may_jul") * r("tsf_jul")
    )
    q["local_fire"] = rank(mn(hist))
    q["hybrid"] = rank(np.sqrt(a * s) * (0.3 + 0.7 * l))
    c["env"] = 0.02 + rank(env) ** 4
    c["spatial"] = 0.02 + rank(col(d, "spatial_logit")) ** 4
    c["earlier"] = 0.02 + rank(risk) ** 4
    c["sharp"] = 0.003 + (0.5 * rank(env) + 0.5 * rank(bal)) ** 6
    return (q, c)


def base_features(d):
    q, c = build_three(d) if d["region"] == 3 else build_four(d)
    p = d["pool"]

    def r(s):
        return rank(col(d, s)[p])

    pulse = (r("precipitation_jul") + r("vp3pm_jul") + r("awra_s0_jul")) / 3
    warm = (r("tmax_quarter_change") + 1 - r("cape_dmax_may_jul")) / 2
    dry, stress = (q["dry"], q["stress"])
    for n, x in [
        ("pulse", pulse),
        ("warm", warm),
        ("transition", warm * pulse),
        ("contrast", warm * (1 - r("awra_s0_may_jul")) * pulse),
        ("fuelpulse", q["fuel"] * pulse),
        ("stresspulse", pulse * stress),
        ("earlydry", warm * (1 - r("awra_s0_may_jul"))),
    ]:
        for key in ["joint", "blend", "fuel_season"]:
            q[key + "_" + n] = rank(q[key] * x)
            q[key + "_soft_" + n] = rank(q[key] * (0.5 + x))
    for key in ["joint", "blend", "env", "fuel_season", "season"]:
        q[key + "_mix"] = rank(0.5 * q[key] + 0.25 * rank(pulse) + 0.25 * rank(warm))
        q[key + "_tails"] = rank(q[key] * np.maximum(pulse, dry))
        q[key + "_either"] = rank(q[key] * np.maximum(warm, pulse))
    return (q, c)


def order(d, sig, rule):
    seq = path(d, *sig, rule)
    assert np.array_equal(np.sort(seq), np.arange(len(d["pool"])))
    return seq


def earlier_features(d):
    q, c = base_features(d)
    p = d["pool"]

    def r(name):
        return rank(col(d, name)[p])

    a = d["g"]
    counts = a.getnnz(axis=0)

    def local(v):
        return rank(a @ v / np.diff(a.indptr))

    positive = rank(col(d, "pulse_magnitude_quarter_change"))
    loss = 1 - rank(col(d, "precipitation_quarter_change"))
    cool = 1 - rank(col(d, "tmax_may_jul"))
    moisture = 1 - rank(col(d, "awra_s0_quarter_change"))
    canopy = 1 - rank(col(d, "kndvi_quarter_change"))
    drying = (moisture + canopy + loss) / 3
    env = rank(col(d, "environmental_risk"))
    b = rank(d["balanced"])
    background = (env + b) / 2
    stress = rank(drying * background)
    q.update(
        pulse=positive[p],
        rainfall=loss[p],
        cool=cool[p],
        moisture=moisture[p],
        canopy=canopy[p],
        shallow=r("awra_s0_may_jul"),
        deep=r("awra_ss_jul"),
        seasonal=drying[p],
        risk_drying=stress[p],
        pulse_drying=rank(positive[p] * drying[p]),
        relative=1 - r("local_relative_score"),
        young=1 - r("tsf_may_jul"),
        rare=1 - rank(counts[p]),
        low_logit=1 - q["spatial"],
    )
    q["edge"] = rank(0.5 * q["loc"] + 0.5 * q["low_logit"])
    for key, v in [
        ("drying", drying),
        ("pulse", positive),
        ("cool", cool),
        ("moisture", moisture),
        ("canopy", canopy),
    ]:
        z = v[p]
        for name in ["blend", "context", "decay", "env", "recur", "dry_delta", "loc", "edge"]:
            q[name + "__" + key] = rank((0.1 + q[name]) * (0.1 + z))
        q["contrast_" + key] = rank(z - 0.5 * local(v))
        q["smoothed_" + key] = rank(q["blend"] * (0.5 + local(v)))
    for key in [
        "blend",
        "dry_delta",
        "stress",
        "pulse",
        "cool",
        "context",
        "loc",
        "edge",
        "risk_drying",
    ]:
        for name in ["low_logit", "loc", "history", "rare", "pulse_drying", "risk_drying"]:
            if key != name:
                q[key + "_gate_" + name] = rank(q[key] * (0.4 + q[name]))
    c.update(
        joint=0.08 + stress**3,
        contrast=0.04 + rank(positive * drying) ** 3,
        drydown=0.07 + rank(drying) ** 3,
        edge=0.2 + 0.8 * (1 - rank(counts)),
        fuel=0.1 + 0.9 * (1 - rank(col(d, "tsf_jul"))),
    )
    return (q, c)


def packed(d, sig):
    q, c = sig
    return (
        {k: np.rint(1000000.0 * rank(v)).astype("i8") for k, v in q.items()},
        {k: np.where(d["fixed"], 0, np.rint(1000 * v)).astype("i8") for k, v in c.items()},
    )


def advanced_features(d):
    q, c = earlier_features(d)

    def r(key):
        return rank(col(d, key))

    p = d["pool"]
    a = d["g"]
    density = a.getnnz(axis=0)

    def local(x):
        return rank(a @ x / np.diff(a.indptr))

    hot = (r("tmax_jul") + r("tmax_may_jul")) / 2
    stable = 1 - r("cape_dmax_quarter_change")
    rain = 1 - r("precipitation_jul")
    vp = 1 - r("vp3pm_quarter_change")
    dry = 1 - r("awra_ss_quarter_change")
    veg = 1 - r("kndvi_quarter_change")
    surface = 1 - r("awra_s0_quarter_change")
    potential = rank((dry + surface + veg) / 3)
    fire = rank(col(d, "environmental_risk"))
    pulse = r("pulse_magnitude_quarter_change")
    heat = rank((hot + stable + rain + vp) / 4)
    heat_prod = rank(hot * stable * rain)
    climate = rank((hot + stable + fire) / 3)
    decay = rank((dry + surface + veg + pulse) / 4)
    scarcity = 1 / np.sqrt(np.maximum(1, density))
    for key, x in [
        ("heat", heat),
        ("heatprod", heat_prod),
        ("climate", climate),
        ("hot", hot),
        ("stable", stable),
        ("fire", fire),
    ]:
        c[key + "4"] = 0.01 + x**4
        c[key + "8"] = 0.01 + x**8
        c[key + "both"] = 0.015 + x**5 + 0.4 * potential**4
        c[key + "scarce"] = 0.005 + x**6 + 0.22 * potential**4 + 0.15 * scarcity
        c[key + "dual"] = 0.005 + x**6 + 0.2 * decay**5 + 0.12 * scarcity
    q["dual_risk"] = rank(np.maximum(heat[p], decay[p]))
    q["heat_tail"] = rank(heat[p] * q["low_logit"])
    q["climate_context"] = rank(local(climate) * q["blend"])
    q["neighbour_dry"] = rank(local(potential) * q["edge"])
    q["trigger"] = rank((q["recur"] + 0.1) * (q["pulse"] + 0.1) * (0.5 + q["edge"]))
    q["dry_edge"] = rank(q["edge"] * decay[p])
    q["climate_edge"] = rank(q["edge"] * climate[p])
    q["fuel_transition"] = rank((q["loc"] + 0.15) * np.maximum(heat[p] ** 2, decay[p] ** 2))
    q["thermal"] = rank(climate[p] * q["edge"] * (0.5 + veg[p]))
    q["reversal"] = rank(np.maximum(q["edge__canopy"], q["recur__pulse"]))
    return (q, c)


def adaptive(d):
    q, c = advanced_features(d)
    a = d["g"]
    k = d["limit"]
    exposed = int(np.count_nonzero((a.getnnz(axis=0) > 0) & ~d["fixed"]))
    relative = exposed / (max(k, 1) * np.diff(a.indptr).max())
    mix = np.clip(relative - 1.35, 0, 1)
    q["adaptive"] = rank((1 - mix) * rank(q["edge_gate_pulse_drying"]) + mix * rank(q["reversal"]))
    q["pulse_or_regrowth"] = rank(np.maximum(q["pulse_gate_pulse_drying"], q["young"] * q["blend"]))
    for index, (fallback, v) in enumerate(
        [("risk", 50), ("regular", 60), ("joint", 70), ("uniform", 100), ("risk", 150)]
    ):
        for j, (target, w) in enumerate(
            [
                ("heatprod4", 90),
                ("heat4", 90),
                ("climate4", 18),
                ("stable4", 18),
                ("heatprod4", 180),
                ("climate4", 40),
            ]
        ):
            c["load_" + str(index) + "_" + str(j)] = (
                (1 - mix) * v * c[fallback] + mix * w * c[target]
            ) / 100
    return (q, c)


def seasonal(d):
    q, c = earlier_features(d)
    p = d["pool"]
    a = d["g"]
    deg = np.diff(a.indptr)

    def r(k):
        return rank(col(d, k)[p])

    def l(x):
        return rank(a @ x / deg)

    def sm(k):
        return l(rank(col(d, k)))

    s = q["spatial"]
    e = q["env"]
    h = q["history"]
    b = q["season"]
    o = q["earlier"]
    base = q["blend"]
    full = rank(col(d, "environmental_risk"))
    bal = rank(d["balanced"])
    nofire = 1 - r("current_dry_season")
    prev = 1 - r("previous_late_season")
    green = r("kndvi_may_jul")
    age = r("tsf_jul")
    cure = rank(
        1
        - r("kndvi_quarter_change")
        + (1 - r("awra_s0_quarter_change"))
        + (1 - r("awra_ss_quarter_change"))
    )
    dryness = rank(1 - r("precipitation_may_jul") + r("tmax_jul") - r("vp3pm_jul"))
    hazard = rank((0.25 + age) * (0.25 + green) * (0.25 + cure))
    fuel = rank(age + prev + nofire + green)
    edge = rank(l(full + bal) - 0.5 * sm("recent_fire"))
    cycle = rank((0.4 + h) * (0.5 + nofire) * (0.5 + prev) * (0.3 + age))
    for key, z in dict(
        no_recent=nofire,
        late_gap=prev,
        age=age,
        season_gap=1 - r("previous_dry_season"),
        cured=cure,
        dryair=dryness,
        growing=green,
        hazard=hazard,
        available=fuel,
        cycle=cycle,
        returning=rank(h + 0.5 * age + 0.4 * nofire),
        historical=rank(h + sm("oct_history")),
        peak=rank(s - 0.55 * sm("spatial_logit")),
        heat_fuel=rank(hazard + dryness),
        prior2=r("oct_recent2"),
        earlyburn=sm("current_dry_season"),
        surround=edge,
        thermal=rank(q["hot"] + age),
        change=rank(cure + dryness),
        adjacent=sm("oct_history"),
    ).items():
        q[key] = z
    for name, x in dict(
        sp=s, rf=base, seasonalmodel=b, raw=e, own=o, regional=edge, recurrence=h
    ).items():
        for label, z in dict(
            fuel=fuel,
            cure=cure,
            heat=dryness,
            cycle=cycle,
            local=q["loc"],
            stress=q["stress"],
            hazard=hazard,
            history=h,
            near=edge,
            spatial=s,
            env=e,
        ).items():
            q[name + "_" + label] = rank((0.25 + x) * (0.5 + z))
    q["model_consensus"] = rank(s + e + b + o)
    q["fuel_consensus"] = rank(h + fuel + cure + b + e)
    q["forest"] = rank((0.2 + green) * (0.3 + age) * (0.3 + h) * (0.5 + nofire))
    q["season_context"] = rank(b + edge - sm("previous_dry_season"))
    q["escape"] = rank(s + base + edge + q["forest"])
    q["local_compat"] = rank(0.5 * s + 0.2 * e + 0.15 * o + 0.15 * q["loc"])
    q["relief"] = rank(q["hot"] + q["stress"] + q["dry"] + q["recur"])
    q["experience"] = rank(h + rank(sm("oct_history")) + age + prev)
    q["concordant"] = rank(np.minimum(s, base) + np.minimum(h, hazard))
    q["recovery"] = rank(np.sqrt(1 - r("previous_dry_season")) * (0.25 + green) * (0.2 + h))
    q["peak_fire"] = rank(0.5 * s + 0.5 * base - 0.25 * sm("spatial_logit"))
    q["neighbourhood"] = rank(l(full + bal) + sm("oct_history") + s)
    q["source"] = rank(o + q["owner"] + e + s)
    q["season_consensus"] = rank(b + s + q["stress"])
    q["repeat"] = rank(h + s + age)
    q["heat_change"] = rank(q["hot"] + cure)
    q["weak_link"] = rank(np.minimum(s, e) + np.minimum(h, edge))
    q["vegetation"] = rank(age + green)
    q["active"] = rank(o + q["owner"] + s + age)
    q["local_exposure"] = rank(q["loc"] + h + base)
    q["peak_blend"] = rank(0.6 * base + 0.25 * s + 0.15 * q["loc"])
    q["combined"] = rank(s + e + o + h + hazard)
    q["disagree"] = rank(np.maximum(b, e) * (0.3 + age))
    c["pooled"] = 0.12 + 0.88 * ((full + bal + rank(col(d, "spatial_logit"))) / 3) ** 2
    c["cyclic"] = (
        0.08 + (0.5 * rank(col(d, "oct_history")) + 0.25 * rank(col(d, "tsf_jul")) + 0.25 * full) ** 3
    )
    return (q, c)


def climate(d):
    """Region 7 needs three standardised regional anomalies and one fixed blend."""
    q, c = seasonal(d)
    z = {}
    for key, (mean, sd) in d["climate"].items():
        value = (np.nanmedian(col(d, key).astype(float)) - mean) / max(sd, 1e-8)
        z[key] = value if np.isfinite(value) else 0
    hot = expit(4.0 * (z["tmax_jul"] - 1))
    wet = expit(4.0 * (0.5 * z["precipitation_may_jul"] + 0.5 * z["awra_s0_jul"] - 1))
    dry = rank((0.3 + q["spatial"]) * (0.25 + q["dryair"]) * (0.75 + q["season"]))
    fire = rank(q["regional_fuel"] + q["rf_near"] + q["blend_soft_stresspulse"])
    rain = rank(q["season_either"] + q["own_history"] + q["season_mix"])
    q["sharp:dry_signal:fire_season:wet_recur"] = rank(
        hot * dry + (1 - hot) * (wet * rain + (1 - wet) * fire)
    )
    return q, c


def apply(d, recipe):
    r = d["region"]
    if r == 7:
        assert recipe[-1] == "none"
        recipe = recipe[:3]
    payload = {3: base_features, 4: adaptive, 7: climate}[r](d)
    return np.sort(order(d, payload, recipe)[: d["limit"]])
