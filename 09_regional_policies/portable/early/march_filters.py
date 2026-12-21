"""March regions 5–35. Fixed regional cuts, factors and multi-pass filters."""

import hashlib
import numpy as np
import geodesic as geo
from .march_inputs import stage_inputs, load_source_history, prior_scores


def percentile(values):
    x = np.asarray(values)
    finite = np.isfinite(x)
    levels, inv, count = np.unique(x[finite], return_inverse=True, return_counts=True)
    out = np.full(x.size, 0.5)
    out[finite] = ((np.cumsum(count) - count / 2) / max(1, count.sum()))[inv]
    return out


PCT = percentile


def factor_panel(y, d, neighbors):
    ids = d["ids"]
    pool = d[f"pool_{y}"]
    n = len(pool)
    ix = np.argsort(ids)
    pos = ix[np.searchsorted(ids[ix], pool)]
    assert np.array_equal(ids[pos], pool)
    adj = neighbors[pos]
    r, c = np.divmod(pool, 2250)
    fields = {k.split("_", 2)[2]: PCT(d[k]) for k in d if k.startswith(f"env_{y}_")}
    rank = 1 - (np.arange(n) + 0.5) / n
    raw = d[f"logits_{y}"]
    allrisk = np.zeros(len(ids))
    allrisk[pos] = rank
    hazard = np.r_[allrisk**5, 0.0]
    rank_field = np.r_[PCT(raw), 0.0]
    height = rank_field[adj]
    valid = adj < len(ids)
    mean = (height * valid).sum(1) / valid.sum(1)
    density = hazard[adj].sum(1)
    density_local = np.zeros(n)
    density_ring = np.zeros(n)
    ar, ac = np.divmod(np.r_[ids, 0][adj], 2250)
    for k, dest in [(2, density_local), (4, density_ring)]:
        dest[:] = (
            hazard[adj] * ((ar - r[:, None]) ** 2 + (ac - c[:, None]) ** 2 <= k * k)
        ).sum(1)
    f = fields
    factors = {
        "rank": rank,
        "hotspot": PCT(density),
        "core": PCT(density_local),
        "outer_core": PCT(density_ring),
        "contrast": PCT(rank_field[pos] - mean),
        "march": f["march_history"],
        "season": f["season_history"],
        "dry": (f["tmax"] + 1 - f["awra_s0"] + 1 - f["precipitation"]) / 3,
        "fuel": (f["kndvi"] + f["tsf"]) / 2,
        "cure": (2 - f["kndvi_change"] - f["awra_s0_change"]) / 2,
        "fire_weather": (f["tmax"] + f["cape_dmax"] + f["era5_u10"]) / 3,
        "long_unburnt": f["tsf"],
        "rain_growth": (f["precipitation_change"] + f["kndvi"]) / 2,
        "season_and_fuel": (f["season_history"] + f["tsf"] + f["kndvi"]) / 3,
    }
    months = d["hist_months"]
    h = d["hist"]
    for period, allowed in [
        ("march_short", [3]),
        ("fire_season", [1, 2, 3, 4]),
        ("annual_history", range(1, 13)),
    ]:
        take = (months <= (y - 1) * 100 + 12) & np.isin(months % 100, list(allowed))
        w = 2 ** ((months[take] // 100 - y + 1) / 3)
        fire = np.einsum("m,mi->i", w, h[take] == 1)
        known = np.einsum("m,mi->i", w, h[take] >= 0)
        layers = np.r_[fire, 0][adj].sum(1) / (1 + np.r_[known, 0][adj].sum(1))
        factors[period] = PCT(layers)
    return dict(
        pool=pool,
        n=n,
        cap=n if n < 50 else 3 * n // 100,
        pos=pos,
        r=r,
        c=c,
        adj=adj,
        nodes=len(ids),
        factors=factors,
    )


def regional_panel(y, data, neighbors, prior=None):
    p = factor_panel(y, data, neighbors)
    p["cap"] = p["n"] if p["n"] < 50 else p["n"] * 2 // 100
    lookup = np.full(p["nodes"] + 1, p["n"], dtype=int)
    lookup[p["pos"]] = np.arange(p["n"])
    p["adjpool"] = lookup[p["adj"]]
    f = p["factors"]
    for k in data:
        prefix = f"env_{y}_"
        if k.startswith(prefix) and k[len(prefix) :] not in (
            "spatial",
            "march_history",
            "season_history",
        ):
            f[k[len(prefix) :]] = PCT(data[k])
    if prior is not None:
        layers = [PCT(v) for v in prior]
        for i, a in enumerate(layers):
            f["prior" + str(i)] = a
        f["prior_mean"] = np.mean(layers, axis=0)
    months = data["hist_months"]
    h = data["hist"]
    idx = p["pos"]
    before = months <= (y - 1) * 100 + 12
    for name, season, half in [
        ("march_site", [3], 4),
        ("summer_site", [12, 1, 2, 3, 4], 3),
        ("annual_site", list(range(1, 13)), 6),
    ]:
        ok = before & np.isin(months % 100, season)
        weights = 2.0 ** ((months[ok] // 100 - y + 1) / half)
        positive = np.einsum("i,ij->j", weights, h[ok] == 1)
        total = np.einsum("i,ij->j", weights, h[ok] >= 0)
        f[name] = PCT((positive[idx] + 0.002) / (1 + total[idx]))
    hist = {int(stamp): v for stamp, v in zip(months, h)}
    donor_years = [
        t
        for t in range(2006, 2021)
        if t * 100 + 3 in hist
        and all(((t - 1) * 100 + j in hist for j in range(7, 13)))
    ]

    def pattern(t):
        ix = [hist[(t - 1) * 100 + j] for j in range(7, 13)]
        return np.sum(np.array(ix) == 1, axis=0)

    if donor_years and all(((y - 1) * 100 + j in hist for j in range(7, 13))):
        current = pattern(y)
        distances = []
        rates = []
        ids = data["ids"]
        r, c = np.divmod(ids, 2250)
        _, tile = np.unique(r // 15 * 2250 + c // 15, return_inverse=True)

        def profile(v):
            return np.sqrt(np.bincount(tile, weights=v) + 0.25)

        now = profile(current)
        for t in donor_years:
            distances.append(np.mean((now - profile(pattern(t))) ** 2))
            fires = hist[t * 100 + 3] == 1
            rates.append(np.r_[fires, False][p["adj"]].sum(1))
        near = np.argsort(distances, kind="stable")
        for count in (3, 7):
            f["analogue" + str(count)] = PCT(
                np.mean(np.asarray(rates)[near[:count]], axis=0)
            )
    else:
        for count in (3, 7):
            f["analogue" + str(count)] = np.full(p["n"], 0.5)
    return p


Q = (0.25, 0.5, 0.75)


def disk(ids):
    rr, cc = np.divmod(ids, 2250)
    dense = np.full(
        (int(rr.max() - rr.min()) + 25, int(cc.max() - cc.min()) + 25),
        len(ids),
        np.int32,
    )
    rr0 = rr - rr.min() + 12
    cc0 = cc - cc.min() + 12
    dense[rr0, cc0] = np.arange(len(ids))
    lat = -44 + (np.arange(rr.min(), rr.max() + 1) * 4 + 1.5) * 0.005
    cols = []
    for dr in range(-5, 6):
        for dc in range(-6, 7):
            d = geo.geodesic_distance_m(
                lat, 0.0 * lat, lat + dr * 0.02, 0.0 * lat + dc * 0.02
            )
            if min(d) > 10000.000001:
                continue
            idx = dense[rr0 + dr, cc0 + dc].copy()
            idx[d[rr - rr.min()] > 10000.000001] = len(ids)
            cols.append(idx)
    return np.column_stack(cols)


def pack(x):
    return int.from_bytes(np.packbits(x, bitorder="little").tobytes(), "little")


def keep(a, removed):
    mask = np.unpackbits(
        np.frombuffer(removed.to_bytes((len(a) + 7) // 8, "little"), np.uint8),
        bitorder="little",
        count=len(a),
    ).astype(bool)
    return a[~mask]


def terms(p, a):
    columns = {k: v[a] for k, v in p["fields"].items()}
    neighbours = p["adj"][a]
    degree = np.bincount(neighbours.ravel(), minlength=p["domain"] + 1)
    degree[-1] = 2**30
    covered = degree[neighbours]
    columns["exclusive_10km"] = (covered == 1).sum(axis=1)
    columns["shared_10km"] = (1 / covered).sum(axis=1)
    present = np.zeros(p["domain"] + 1, dtype=bool)
    present[p["pos"][a]] = True
    columns["nearby_count"] = present[neighbours].sum(axis=1)
    masks = {}
    for k, x in columns.items():
        finite = np.isfinite(x)
        values = x[finite]
        valid = len(values) > 0 and np.ptp(values) > 0
        for q, cut in zip(Q, np.quantile(values, Q) if valid else [0] * len(Q)):
            masks[k, "<=", q] = pack(finite & (x <= cut)) if valid else 0
            masks[k, ">=", q] = pack(finite & (x >= cut)) if valid else 0
    return masks


def clip_removal(mask, excess):
    if mask.bit_count() <= excess:
        return mask
    low, high = (0, mask.bit_length())
    while high - low > 1:
        mid = (low + high) // 2
        if (mask >> mid).bit_count() >= excess:
            low = mid
        else:
            high = mid
    return mask >> low << low


def pool_mask(columns, stage, living, excess):
    cut = living
    for term in stage:
        cut &= columns[term]
    return clip_removal(cut, excess)


def replay_policy(p, passes):
    a = np.arange(len(p["pool"]))
    for stages in passes:
        if len(a) <= p["cap"]:
            break
        columns = terms(p, a)
        living = (1 << len(a)) - 1
        for conditions in stages:
            excess = living.bit_count() - p["cap"]
            if excess <= 0:
                break
            cut = pool_mask(columns, map(tuple, conditions), living, excess)
            living &= ~cut
        a = keep(a, (1 << len(a)) - 1 ^ living)
    return a


def double_terms(p, a):
    columns = {k: v[a] for k, v in p["fields"].items()}
    neighbours = p["adj"][a]
    degree = np.bincount(neighbours.ravel(), minlength=p["domain"] + 1)
    degree[-1] = 2**30
    covered = degree[neighbours]
    columns["exclusive_10km"] = (covered == 1).sum(axis=1)
    columns["shared_10km"] = (1 / covered).sum(axis=1)
    present = np.zeros(p["domain"] + 1, dtype=bool)
    present[p["pos"][a]] = True
    columns["nearby_count"] = present[neighbours].sum(axis=1)
    masks = {}
    for k, x in columns.items():
        finite = np.isfinite(x)
        values = x[finite]
        valid = len(values) > 0 and np.ptp(values) > 0
        comparable = np.asarray(x, dtype=np.float64)
        for q, cut in zip(Q, np.quantile(values, Q) if valid else [0] * len(Q)):
            masks[k, "<=", q] = (
                pack(finite & (comparable <= np.float64(cut))) if valid else 0
            )
            masks[k, ">=", q] = (
                pack(finite & (comparable >= np.float64(cut))) if valid else 0
            )
    return masks


def apply(region, panel, plan):
    year = panel["year"]
    ids, pos = (panel["ids"], panel["pool"])
    pool = ids[pos]
    percent = plan.get("historical_cap_exceptions", {}).get(
        str(year), plan["cap_percent"]
    )
    cap = (
        len(pool) if len(pool) < plan["keep_all_below"] else len(pool) * percent // 100
    )
    if len(pool) <= cap:
        return pool
    if region in (29, 30, 31, 32, 34) and cap == 0:
        return pool[:0]
    if region == 35:
        return pool[:cap]
    if region == 30:
        raise ValueError(
            "March region 30 requires review for a pool above the published cap"
        )
    fields = {k: v.astype(np.float32) for k, v in stage_inputs(panel).items()}
    neighbors = disk(ids)
    if region != 5:
        history, _ = load_source_history(panel)
        factor_inputs = {f"env_{year}_{k}": v for k, v in fields.items()}
        factor_inputs.update(
            ids=ids,
            hist_months=np.array([stamp for stamp, _ in history]),
            hist=np.stack([values for _, values in history]).astype(np.int8),
        )
        factor_inputs[f"pool_{year}"] = pool
        factor_inputs[f"logits_{year}"] = panel["raw"]
        if region == 6:
            factors = factor_panel(year, factor_inputs, neighbors)["factors"]
        else:
            prior = prior_scores(panel) if region == 8 else None
            expected = plan.get("historical_prior_hashes", {}).get(str(year))
            if (
                expected
                and hashlib.sha256(prior.astype("<f4").tobytes()).hexdigest()
                != expected
            ):
                raise ValueError(
                    "Prior features differ from the fixed historical values"
                )
            factors = regional_panel(year, factor_inputs, neighbors, prior)["factors"]
        fields.update({"factor_" + k: v for k, v in factors.items()})
    fields["spatial"] = panel["raw"][pos]
    if region >= 23:
        fields = {k: np.asarray(v, dtype=np.float64) for k, v in fields.items()}
    inputs = dict(
        fields=fields, pos=pos, domain=len(ids), adj=neighbors[pos], pool=pool, cap=cap
    )
    if region in (26, 33):
        indices = replay_policy(inputs, plan["passes"])
    else:
        indices = np.arange(len(pool))
        for stage in plan["stages"]:
            if len(indices) <= cap:
                break
            predicates = (double_terms if region == 22 else terms)(inputs, indices)
            removed = (1 << len(indices)) - 1
            for condition in stage:
                removed &= predicates[tuple(condition)]
            indices = keep(indices, removed)
    if len(indices) > cap:
        raise ValueError(
            f"March region {region} kept {len(indices)} above its {cap}-alert limit. Review this issue."
        )
    return pool[indices]
