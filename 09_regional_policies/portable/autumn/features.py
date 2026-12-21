"""Read production predictor windows from a regional Step 9 master."""

import math
from functools import lru_cache

import h5py
import numpy as np
from forecast_inputs import dates
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from . import neighbours as ref
from .common import asset, booster, inputs, need


def weighted(values, valid, area):
    valid = valid & (area > 0)
    assert np.isfinite(values[valid]).all()
    w = np.where(valid, area, 0.0)
    den = w.sum(axis=1)
    return np.divide(
        (w * np.where(valid, values, 0.0)).sum(axis=1), den, out=np.full(len(den), np.nan), where=den > 0
    )


def september(r, y, ranking, master_dir, doc):
    ids, raw = ranking.ids, ranking.logits
    pool = ranking.order[: len(ranking.candidates)]
    master, runtime, config = inputs(master_dir, r)

    def authenticated(record):
        return asset(master_dir, record)

    records = {row["path"]: row for row in runtime["files"] + runtime["target_files"]}

    def load(name):
        return np.load(
            authenticated(records[f"RUNTIME_MMAP/{name}.npy"]), mmap_mode="r", allow_pickle=False
        )

    np.testing.assert_array_equal(load("global_block_ids"), ids)
    area = np.asarray(load("area_km2"), dtype=float)
    need(np.array_equal(area > 0, load("member_mask")) and np.all(area.sum(1) > 0), "area")
    columns = {}
    if r >= 12:
        static_records = {i["path"]: i for i in master["authoritative_files"]}
        for name in ("elevation", "slope", "distance_major_roads", "distance_railway", "population"):
            with h5py.File(
                authenticated(static_records[f"DELIVERED_FEATURE_PARTITIONS/{name}/static.h5"]), "r"
            ) as src:
                need(
                    src.attrs["field"] == name and src.attrs["region_sha256"] == master["region_sha256"],
                    name,
                )
                columns[name] = weighted(src["values"][0], src["valid"][0], area)
    old = {}
    for yr in range(2004, y):
        hpath = f"HISTORICAL_TARGET_STORE/monthly/{yr}09.npz"
        with np.load(authenticated(records[hpath])) as data:
            old[yr] = data["strict_label"]
        need(old[yr].shape == ids.shape and np.isin(old[yr], [-1, 0, 1]).all(), hpath)
    fields = ["awra_s0", "awra_ss", "kndvi", "precipitation", "tmax", "tsf", "pulse_magnitude"]
    field_ix = [config["monthly_fields"].index(s) for s in fields]
    features = dict(columns, logit=raw)
    h = np.stack([old[k] for k in range(2004, y)])
    for length in (3, 8, len(h)):
        tail = h[-length:]
        n = (tail >= 0).sum(0)
        fire = (tail == 1).sum(0)
        key = "all" if length == len(h) else str(length)
        features["known_" + key] = n
        features["recurrence_" + key] = np.divide(fire, n, out=np.full(len(ids), np.nan), where=n > 0)
    expected = [y * 100 + i for i in range(1, 7)]
    places = [runtime["year_months"][str(y)].index(m) for m in expected]
    v, b = (load("values_" + str(y)), load("validity_" + str(y)))
    for name, j in zip(fields, field_ix):
        months = np.empty((len(ids), 6), dtype="f4")
        for start in range(0, len(ids), 4096):
            sl = slice(start, start + 4096)
            for k, idx in enumerate(places):
                valid = (b[sl, idx, :] >> j & 1).astype(bool)
                months[sl, k] = weighted(v[sl, idx, :, j], valid, area[sl])
        features[name + "_jun"] = months[:, -1]
        features[name + "_apr_jun"] = months[:, 3:].mean(1)
        features[name + "_quarter_change"] = months[:, 3:].mean(1) - months[:, :3].mean(1)
    lat, lon = ref.centres(ids)
    xyz = ref.earth_xyz(lat, lon)
    near = cKDTree(xyz).query(xyz, k=32)[1]
    features["local_rank"] = (raw[near] <= raw[:, None]).mean(1)
    features["local_mean_logit"] = raw[near].mean(1)
    if r >= 12:
        features["latitude"] = lat
        features["longitude"] = lon
        features["eligible_area_km2"] = area.sum(1)
        for field in (
            "elevation",
            "slope",
            "kndvi_jun",
            "awra_s0_quarter_change",
            "precipitation_quarter_change",
            "recurrence_3",
            "recurrence_all",
        ):
            local = features[field][near]
            known = np.isfinite(local)
            count = known.sum(1)
            local_mean = np.divide(
                np.where(known, local, 0.0).sum(1),
                count,
                out=np.full(len(count), np.nan),
                where=count > 0,
            )
            features[field + "_local_mean"] = local_mean
            features[field + "_local_difference"] = features[field] - local_mean
    names = list(features)
    X = np.column_stack(list(features.values())).astype("f4")
    assert not np.isinf(X).any()
    names = np.array(names)
    need(names.tolist() == doc["names"], "Unexpected September feature order")
    return dict(ids=ids, pool=pool, X=X, names=names, area=area.sum(1))


def weighted_october(values, ok, area):
    weights = np.where(ok, area, 0.0)
    den = weights.sum(axis=1)
    return np.divide(
        (np.where(ok, values, 0.0) * weights).sum(axis=1),
        den,
        out=np.full(len(den), np.nan),
        where=den > 0,
    )


def rank(x):
    ok = np.isfinite(x)
    out = np.full(len(x), 0.5)
    if ok.any():
        out[ok] = (rankdata(x[ok]) - 0.5) / ok.sum()
    return out


def october(r, y, ranking, root, g):
    ids, score = ranking.ids, ranking.logits
    pool = ranking.order[: len(ranking.candidates)]
    small = r >= 21
    master, rt, cfg = inputs(root, r)
    recs = {a["path"]: a for a in rt["files"] + rt["target_files"]}

    def array(k):
        return np.load(asset(root, recs[f"RUNTIME_MMAP/{k}.npy"]), mmap_mode="r")

    @lru_cache(128)
    def label(ym):
        need(ym <= y * 100 + 7, "Post-cutoff read")
        key = f"HISTORICAL_TARGET_STORE/monthly/{ym}.npz"
        if key not in recs:
            need(y <= 2025, ("Missing past source", ym))
            return np.full(len(ids), -1, dtype="i1")
        with np.load(asset(root, recs[key])) as z:
            v = z["strict_label"].astype("i1")
        need(v.shape == ids.shape and np.isin(v, [-1, 0, 1]).all(), key)
        return v

    np.testing.assert_array_equal(ids, array("global_block_ids"))
    area = array("area_km2")
    need(np.array_equal(area > 0, array("member_mask")), "Region area")
    if r == 6:
        return dict(ids=ids, pool=pool)
    sv, ok = (array("numeric_statics"), array("numeric_valid"))
    static = {
        f"numeric_static_{j}": weighted_october(sv[:, :, j], ok[:, :, j].astype(bool), area)
        for j in range(sv.shape[2])
    }
    names = [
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
    ]
    xyz = ref.xyz(*ref.coords(ids))
    near = cKDTree(xyz).query(xyz, k=16, workers=1)[1]
    if small:
        names = names[:6]
        static = {}
    if r == 5:
        names = names[:9]
    f = dict(static)
    ms = [100 * y + i for i in range(2, 8)]
    positions = [rt["year_months"][str(y)].index(m) for m in ms]
    v, b = (array(f"values_{y}"), array(f"validity_{y}"))
    channels = [cfg["monthly_fields"].index(name) for name in names]
    slabs = {name: np.empty((len(ids), 6), dtype="f4") for name in names}
    for sl0 in range(0, len(ids), 2048):
        sl = slice(sl0, sl0 + 2048)
        for k, ix in enumerate(positions):
            values = np.ascontiguousarray(v[sl, ix, :, :])
            masks = np.ascontiguousarray(b[sl, ix, :])
            for name, j in zip(names, channels):
                slabs[name][sl, k] = weighted_october(
                    values[:, :, j], (masks >> j & 1).astype(bool), area[sl]
                )
    for name, monthly in slabs.items():
        f[name + "_jul"] = monthly[:, -1]
        f[name + "_may_jul"] = monthly[:, 3:].mean(axis=1)
        f[name + "_quarter_change"] = f[name + "_may_jul"] - monthly[:, :3].mean(axis=1)

    def frequency(key, months):
        a = np.stack([label(m) for m in months])
        known = (a >= 0).sum(0)
        if key == "oct_history":
            f["oct_known"] = known
        f[key] = np.divide((a == 1).sum(0), known, out=np.full(len(ids), np.nan), where=known > 0)

    for n in [3, 7, y - 2004]:
        frequency(
            "oct_" + ("history" if n == y - 2004 else str(n)), [k * 100 + 10 for k in range(y - n, y)]
        )
    if "oct_7" not in f:
        f["oct_7"] = f["oct_history"]
    frequency("recent_fire", [100 * y + i for i in range(1, 8)])
    frequency("last_season", [100 * (y - 1) + i for i in (8, 9, 10, 11, 12)])
    hist = f["oct_history"][near]
    valid = np.isfinite(hist).sum(axis=1)
    f["near_oct_history"] = np.divide(
        np.nansum(hist, axis=1), valid, out=np.full(len(ids), np.nan), where=valid > 0
    )
    if small:
        del f["last_season"], f["near_oct_history"]
    if r >= 7:
        frequency("oct_recent2", [(y - k) * 100 + 10 for k in (1, 2)])
        frequency("previous_dry_season", [(y - 1) * 100 + i for i in range(5, 13)])
        frequency("current_dry_season", [y * 100 + i for i in range(5, 8)])
        frequency("previous_late_season", [(y - 1) * 100 + i for i in (10, 11, 12)])
        f["oct_previous"] = np.where(label((y - 1) * 100 + 10) < 0, np.nan, label((y - 1) * 100 + 10))
    if r == 5:
        names = [
            "tmax_may_jul",
            "tmax_quarter_change",
            "awra_s0_jul",
            "awra_s0_quarter_change",
            "kndvi_quarter_change",
            "kndvi_may_jul",
            "tsf_jul",
            "awra_s0_may_jul",
            "awra_ss_jul",
            "cape_dmax_may_jul",
            "tmax_jul",
            "kndvi_jul",
        ]
        return dict(
            ids=ids, pool=pool, names=names, X=np.column_stack([f[k] for k in names]).astype("f4")
        )
    if r in (1, 2):
        del f["oct_known"]
    feature_names = sorted(f)
    X = np.column_stack([f[k] for k in feature_names]).astype("f4")
    balanced = None
    if not small and r > 2 and (r != 18):
        norm = np.diff(g.indptr)

        def mean(x):
            return g @ np.asarray(x, dtype="f8") / norm

        xp = {k: rank(np.asarray(f[k], dtype="f4")) for k in feature_names}
        for name in [
            "awra_s0",
            "awra_ss",
            "kndvi",
            "precipitation",
            "tmax",
            "vp3pm",
            "cape_dmax",
            "tsf",
        ]:
            for key in [name + "_jul", name + "_quarter_change"]:
                m = mean(xp[key])
                xp[key + "_contrast"] = xp[key] - m
        for key in [
            "recent_fire",
            "last_season",
            "oct_history",
            "oct_3",
            "oct_7",
            "tsf_jul",
            "kndvi_jul",
        ]:
            xp[key + "_mean10"] = mean(xp[key])
        freq = np.nan_to_num(f["oct_history"])
        cnt = f["oct_known"]
        xp["history_post"] = (cnt * freq + 4 * mean(freq)) / (cnt + 4)
        for i in [1, 2, 3]:
            lag = np.stack([label(100 * (y - i) + m) for m in [8, 9, 10, 11, 12]])
            known = (lag >= 0).sum(0)
            hit = (lag == 1).sum(0)
            xp["prev" + str(i)] = np.divide(hit, known, out=np.full(len(ids), np.nan), where=known > 0)
            xp["prev10_" + str(i)] = mean(hit) / np.maximum(mean(known), 1e-09)
        xp["fuel_dry"] = xp["kndvi_may_jul"] * (1 - xp["awra_s0_jul"]) * (1 - xp["kndvi_quarter_change"])
        xp["vapour"] = xp["tmax_jul"] - xp["vp3pm_jul"]
        xn = sorted(xp)
        arr = np.column_stack([xp[k] for k in xn]).astype("f4")
        bm = booster(10, r, "balanced")
        need(bm.feature_name() == xn, "Balanced features")
        balanced = bm.predict(arr, num_threads=2)
    if r == 18:
        f["local_relative_score"] = score - score[near].mean(1)
    if not small and r != 18:
        model = booster(10, r, "environmental_filter")
        need(model.feature_name() == feature_names, "Environment features")
        f["environmental_risk"] = model.predict(X, num_threads=2)
        f["local_relative_score"] = score - score[near].mean(1)
        f["local_risk_peak"] = f["environmental_risk"] - f["environmental_risk"][near].mean(1)
    f["spatial_logit"] = score
    names = sorted(f)
    X = np.column_stack([f[k] for k in names]).astype("f4")
    if r == 2:
        old = X
        graph = g

        def col(n):
            return old[:, names.index(n)]

        def rank2(x):
            return rank(x).astype("f4")

        a = np.stack([label(100 * i + 10) for i in range(2004, y)])
        known = (a >= 0).sum(0).astype("i2")
        positive = (a == 1).sum(0).astype("i2")
        rr = np.repeat(np.arange(len(ids)), np.diff(g.indptr))
        cc = g.indices
        shrunk = (positive + 4 * (positive.sum() / known.sum())) / (known + 4)
        less = np.bincount(
            rr, weights=(score[cc] < score[rr]) + 0.5 * (score[cc] == score[rr]), minlength=len(ids)
        )
        lr = less / np.diff(graph.indptr)
        wet = col("awra_s0_quarter_change")
        deep = col("awra_ss_quarter_change")
        veg = col("kndvi_quarter_change")
        rain = col("precipitation_quarter_change")
        extra = [
            lr,
            known,
            positive,
            shrunk,
            rank2(score),
            rank2(lr),
            rank2(shrunk),
            (rank2(-wet) + rank2(-deep) + rank2(-rain)) / 3,
            rank2(-veg),
            rank2(col("environmental_risk")),
        ]
        newnames = [
            "local_rank10",
            "oct_known",
            "oct_pos",
            "oct_shrunk",
            "score_pct",
            "local_pct",
            "rec_pct",
            "drying_pct",
            "veg_decline_pct",
            "hist_env_pct",
        ]
        X = np.column_stack([old, *extra]).astype("f4")
        names += newnames
    return dict(
        ids=ids, pool=pool, area=area.sum(1, dtype=np.float64), names=names, X=X, balanced=balanced
    )


def november(r, y, ranking, root):
    keys, s = ranking.ids, ranking.logits
    pool = ranking.order[: len(ranking.candidates)]
    mf, rt, cfg = inputs(root, r)
    fields = cfg["monthly_fields"]
    assert len(fields) == 22
    files = {q["path"]: q for q in rt["files"] + rt["target_files"]}

    @lru_cache(None)
    def arr(name):
        rec = files["RUNTIME_MMAP/" + name + ".npy"]
        return np.load(asset(root, rec), mmap_mode="r", allow_pickle=False)

    ids = arr("global_block_ids")
    area = arr("area_km2")
    assert np.array_equal(area > 0, arr("member_mask")) and np.array_equal(ids, keys)

    @lru_cache(None)
    def history(month):
        assert month <= 100 * y + 8
        key = f"HISTORICAL_TARGET_STORE/monthly/{month}.npz"
        if key not in files:
            if y > 2025:
                raise ValueError(("Unavailable history", r, month))
            return np.full(len(ids), -1, dtype="i1")
        with np.load(asset(root, files[key]), allow_pickle=False) as z:
            t = z["strict_label"]
        assert t.shape == ids.shape and np.isin(t, [-1, 0, 1]).all()
        return t

    g = ref.geometry(ids)
    deg = np.diff(g.indptr)

    def avg(a):
        return g @ np.asarray(a, dtype=float) / deg

    months = dates(11, y)
    f = {
        "spatial": s,
        "local_score": avg(s),
        "spatial_contrast": s - avg(s),
        "density": avg(np.isin(ids, ids[pool])),
    }

    def freq(k, ms):
        assert max(ms) <= 100 * y + 8
        t = np.stack([history(i) for i in ms])
        n = (t >= 0).sum(0)
        h = (t == 1).sum(0)
        if k == "nov":
            f["nov_shrunk"] = (h + 4 * avg(h) / np.maximum(1, avg(n))) / (n + 4)
        f[k] = np.divide(h, n, out=np.full(len(ids), np.nan), where=n > 0)
        f[k + "_near"] = np.divide(avg(h), avg(n), out=np.full(len(ids), np.nan), where=avg(n) > 0)

    for key, n in [("nov", y - 2004), ("nov3", 3), ("nov7", 7), ("nov_prior", 1)]:
        freq(key, [100 * j + 11 for j in range(y - n, y)])
    freq("prior_season", [(y - 1) * 100 + i for i in range(8, 13)])
    freq("recent", [100 * y + i for i in range(1, 9)])
    freq("dry_season", [100 * y + i for i in range(5, 9)])
    feats = {k: v[pool] for k, v in f.items()}
    n = len(pool)
    z = np.empty((n, 24, len(fields)), dtype="f4")
    colbits = np.uint64(1) << np.arange(len(fields), dtype="u8")
    for sub in np.array_split(np.argsort(pool), max(1, math.ceil(n / 512))):
        ix = pool[sub]
        w = area[ix, None, :, None]
        for yr0 in range(y - 2, y + 1):
            target = [j for j, m0 in enumerate(months) if m0 // 100 == yr0]
            slots = [rt["year_months"][str(yr0)].index(months[j]) for j in target]
            v = arr(f"values_{yr0}")
            ok = arr(f"validity_{yr0}")
            vals = v[ix[:, None], slots]
            mask = ok[ix[:, None], slots].astype("u8")[..., None]
            valid = (mask & colbits != 0) & (w > 0)
            den = np.where(valid, w, 0.0).sum(2)
            z[sub[:, None], target] = np.divide(
                (np.where(valid, vals, 0.0) * w).sum(2),
                den,
                out=np.full_like(den, np.nan, dtype=float),
                where=den > 0,
            )
    for j, k in enumerate(fields):
        a = z[:, :, j]
        for suffix, vs in [
            ("aug", a[:, -1]),
            ("jja", a[:, -3:].mean(1)),
            ("aug_yoy", a[:, -1] - a[:, -13]),
            ("jja_yoy", a[:, -3:].mean(1) - a[:, -15:-12].mean(1)),
            ("mar_aug", a[:, -6:].mean(1)),
            ("older12", a[:, :12].mean(1)),
            ("recent12", a[:, -12:].mean(1)),
            ("nov_prior", a[:, 2 + 12]),
            ("nov_change", a[:, 14] - a[:, 2]),
            ("jul", a[:, -2]),
        ]:
            feats.setdefault(k + "_" + suffix, vs)
    for key in [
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
    ]:
        a = z[:, :, fields.index(key)]
        feats[key + "_change"] = a[:, -3:].mean(1) - a[:, -6:-3].mean(1)
    v = arr(f"values_{y}")
    ok = arr(f"validity_{y}")

    def full(name):
        j = fields.index(name)
        col = []
        for month in range(3, 9):
            ix = rt["year_months"][str(y)].index(y * 100 + month)
            val = v[:, ix, :, j]
            mask = (ok[:, ix, :] >> j & 1).astype(bool) & (area > 0)
            den = np.where(mask, area, 0).sum(1, dtype=float)
            num = (np.where(mask, val, 0) * area).sum(1, dtype=float)
            col.append(np.divide(num, den, out=np.full(len(area), np.nan), where=den > 0))
        return np.array(col, dtype="f4").T

    for key in (
        [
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
        ]
        if r <= 4
        else ["tsf", "kndvi", "awra_s0", "precipitation", "tmax"]
    ):
        a = full(key)
        if r <= 4:
            feats[key + "_aug"] = a[pool, -1]
            feats[key + "_jja"] = a[pool, 3:].mean(1)
            feats[key + "_change"] = feats[key + "_jja"] - a[pool, :3].mean(1)
            if key not in ("tsf", "kndvi", "awra_s0", "precipitation", "tmax"):
                continue
        for suffix in (
            ["jja"] if key == "precipitation" else ["aug", "change"] if key == "kndvi" else ["aug"]
        ):
            v0 = {
                "aug": a[:, -1],
                "jja": a[:, 3:].mean(1),
                "change": a[:, 3:].mean(1) - a[:, :3].mean(1),
            }[suffix]
            valid = np.isfinite(v0)
            feats[key + "_" + suffix] = v0[pool]
            feats[key + "_" + suffix + "_contrast"] = (
                v0 - avg(np.where(valid, v0, 0)) / np.maximum(avg(valid), 1e-09)
            )[pool]
    return {k: np.asarray(v, dtype="f4") for k, v in feats.items()}
