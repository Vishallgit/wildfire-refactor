"""Issue-time environmental features, using the published May transformations."""

import warnings

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from .tree import probabilities


def weighted(x, ok, w):
    weights = np.where(ok, w, 0.0)
    den = weights.sum(axis=1)
    mean = np.divide(
        (np.where(ok, x, 0.0) * weights).sum(axis=1),
        den,
        out=np.full(len(x), np.nan),
        where=den > 0,
    )
    sd = np.sqrt(
        np.divide(
            (np.where(ok, x - mean[:, None], 0.0) ** 2 * weights).sum(axis=1),
            den,
            out=np.full(len(x), np.nan),
            where=den > 0,
        )
    )
    return mean, sd


def month_shift(m, delta):
    serial = (m // 100) * 12 + (m % 100 - 1) + delta
    return serial // 12 * 100 + serial % 12 + 1


def environmental(ar, fields, y, selected, ncols):
    area, member, ids = ar.area, ar.members, ar.ids
    load = lambda n: ar.array(n.removesuffix(".npy"))
    runtime = ar.rt
    stat, statok = ar.array("numeric_statics"), ar.array("numeric_valid")
    cat, catok = ar.array("categorical_statics"), ar.array("categorical_valid")
    k = len(selected)
    cache = {}
    weights = np.asarray(area[selected], dtype=np.float64)
    mem = np.asarray(member[selected], bool)
    months = [month_shift(y * 100 + 2, -lag) for lag in [0, 1, 2, 3, 4, 5, 12]]
    summaries = []
    for m in months:
        yy = m // 100
        if yy not in cache:
            cache[yy] = (load(f"values_{yy}.npy"), load(f"validity_{yy}.npy"))
        value, valid = cache[yy]
        mi = runtime["year_months"][str(yy)].index(m)
        block = np.asarray(value[selected, mi, :, :], dtype=np.float64)
        bits = np.asarray(valid[selected, mi, :], dtype=np.uint32)
        ok = ((bits[:, :, None] >> np.arange(22, dtype=np.uint32)) & 1).astype(
            bool
        ) & mem[:, :, None]
        assert np.isfinite(block[ok]).all()
        w = np.where(ok, weights[:, :, None], 0.0)
        den = w.sum(axis=1)
        means = np.divide(
            (np.where(ok, block, 0.0) * w).sum(axis=1),
            den,
            out=np.full((k, 22), np.nan),
            where=den > 0,
        )
        summaries.append(means)
    a = np.stack(summaries)
    columns = []
    for j in range(22):
        columns.extend(
            [
                a[0, :, j],
                a[1, :, j],
                a[2, :, j],
                a[:3, :, j].mean(axis=0),
                a[:3, :, j].mean(axis=0) - a[3:6, :, j].mean(axis=0),
                a[0, :, j] - a[6, :, j],
            ]
        )
    for j, f in enumerate(fields["numeric_names"]):
        x = np.asarray(stat[selected, :, j], dtype=np.float64)
        ok = np.asarray(statok[selected, :, j], bool) & mem
        if f == "aspect_degrees":
            si = weighted(np.sin(np.deg2rad(x)), ok, weights)[0]
            co = weighted(np.cos(np.deg2rad(x)), ok, weights)[0]
            columns.extend([si, co, np.hypot(si, co)])
        else:
            columns.extend(weighted(x, ok, weights))
    for j, f in enumerate(fields["categorical_names"]):
        x = np.asarray(cat[selected, :, j], dtype=np.int64)
        ok = np.asarray(catok[selected, :, j], bool) & mem
        mode = np.full(k, np.nan)
        best = np.zeros(k)
        for category in np.unique(x[ok]):
            value = np.where(ok & (x == category), weights, 0.0).sum(axis=1)
            improve = value > best
            mode[improve] = category
            best[improve] = value[improve]
        columns.append(mode)
    matrix = np.full((len(ids), ncols), np.nan, dtype=np.float64)
    matrix[selected] = np.column_stack(columns)
    return matrix


def pctrank(x):
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    out[ok] = (rankdata(x[ok], method="average") - 0.5) / ok.sum()
    return out


def seasonal(hist, climates, climate, geo, ids, y, region):
    hist = dict(zip(range(2004, 2021), hist))
    climates = dict(zip(range(2005, 2021), climates))
    pastyears = [t for t in hist if t < y]
    past = np.stack([hist[t] for t in pastyears])
    pos = past == 1
    known = past >= 0
    decay = 0.85 ** np.arange(len(past) - 1, -1, -1)[:, None]
    rate = (pos.sum(0) + 0.5) / (known.sum(0) + 1)
    recent = (0.25 + (pos * decay).sum(0)) / (2 + (known * decay).sum(0))
    last = np.where(pos, np.array(pastyears)[:, None], -1).max(0)
    gap = np.where(last >= 0, y - last, np.nan)
    loc = (geo @ pos.sum(0) + 0.5) / (geo @ known.sum(0) + 1)
    dy = [t for t in climates if 2005 <= t < y and t <= 2020]
    analogue = rate.copy()
    foot = loc.copy()
    if len(dy) >= 4:
        C = np.stack([climates[t] for t in dy])
        H = np.stack([hist[t] for t in dy])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(C, axis=0)
        ok = np.isfinite(C) & np.isfinite(climate) & (sd > 1e-5)
        delta = np.divide(C - climate, sd, out=np.zeros_like(C), where=ok)
        den = ok.sum(2)
        dist = np.divide(
            (delta * delta).sum(2), den, out=np.full(den.shape, np.inf), where=den >= 6
        )
        dist = np.where(H >= 0, dist, np.inf)
        nearest = np.argsort(dist, axis=0, kind="stable")[:4]
        dd = np.take_along_axis(dist, nearest, 0)
        w = np.where(np.isfinite(dd), 1 / (1 + dd) ** 2, 0)
        h = np.take_along_axis(H, nearest, 0) == 1
        support = w.sum(0)
        signal = (w * h).sum(0)
        analogue = (signal + rate) / (1 + support)
        foot = (geo @ signal + loc) / (1 + geo @ support)
    X = np.column_stack(
        [climate, rate, recent, gap, loc, analogue, foot, ids // 2250, ids % 2250]
    ).astype(np.float32)
    a, b = [probabilities(region, i, X) for i in range(2)]
    return np.column_stack(
        [a, b, (pctrank(a) + pctrank(b)) / 2, rate, recent, gap, loc, analogue, foot]
    )


def propensity(hist, w, y, ids, graph, region):
    n = len(ids)
    lat = -44 + (ids // 2250 * 4 + 1.5) * 0.005
    lon = 110 + (ids % 2250 * 4 + 1.5) * 0.005

    def pct(x):
        out = np.full(n, 0.5)
        ok = np.isfinite(x)
        if ok.any():
            out[ok] = (rankdata(x[ok]) - 0.5) / ok.sum()
        return out

    def features(w, y):
        prefix = hist[: min(17, max(0, y - 2004))]
        known = (prefix >= 0).sum(0)
        positive = (prefix == 1).sum(0)
        rate = (positive + 0.5) / (known + 1)
        if len(prefix):
            weights = 0.8 ** np.arange(len(prefix) - 1, -1, -1)[:, None]
            recent = (0.25 + ((prefix == 1) * weights).sum(0)) / (
                2 + ((prefix >= 0) * weights).sum(0)
            )
            last = np.where(
                prefix == 1, np.arange(2004, 2004 + len(prefix))[:, None], -1
            ).max(0)
        else:
            recent = np.full(n, 0.125)
            last = np.full(n, -1)
        gap = np.where(last >= 0, y - last, 25)
        local = (graph @ positive + 0.5) / (graph @ known + 1)
        extra = np.column_stack([rate, positive, known, recent, gap, local, lat, lon])
        return np.column_stack(
            [w, np.column_stack([pct(w[:, j]) for j in range(w.shape[1])]), extra]
        ).astype(np.float32)

    x = features(w, y)
    return {f"model{i}_{y}": probabilities(region, i, x) for i in range(3)}


def analog(hist, history_weather, w, y, weather_names):
    n = len(w)
    fw = {str(y): w}
    flat = history_weather.reshape(-1, 12)
    np.nanmedian(flat, axis=0)
    scale = np.nanpercentile(flat, 75, axis=0) - np.nanpercentile(flat, 25, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    known = hist >= 0
    positive = hist == 1
    prior = (positive.sum(0) + 0.5) / (known.sum(0) + 1)
    output = {}
    names = []
    groups = {
        "all": list(range(12)),
        "water": [0, 1, 2, 3, 8, 9],
        "vegetation": [4, 5, 10, 11],
    }
    local_centre = np.nanmedian(history_weather, axis=0)
    local_scale = np.nanpercentile(history_weather, 75, axis=0) - np.nanpercentile(
        history_weather, 25, axis=0
    )
    local_scale = np.maximum(local_scale, 0.15 * scale)
    for y in [y]:
        anomalies = (fw[str(y)] - local_centre) / local_scale
        for j, field in enumerate(weather_names):
            name = "climatology_" + field
            output[f"{name}_{y}"] = np.where(
                np.isfinite(anomalies[:, j]), anomalies[:, j], 0.0
            )
            names.append(name)
        distance = (
            (history_weather - fw[str(y)][None, :, :]) / scale[None, None, :]
        ) ** 2
        for group, columns in groups.items():
            valid = np.isfinite(distance[:, :, columns])
            den = valid.sum(2)
            dist = np.divide(
                np.where(valid, distance[:, :, columns], 0).sum(2),
                den,
                out=np.full((17, n), np.inf),
                where=den > 0,
            )
            for bw in [0.25, 0.5, 1.0, 2.0, 4.0]:
                weight = np.exp(-np.minimum(dist, 1000) / (2 * bw * bw))
                for alpha in [1.0, 4.0]:
                    name = f"analog_{group}_{bw}_{alpha}"
                    output[f"{name}_{y}"] = (
                        (weight * positive).sum(0) + alpha * prior
                    ) / ((weight * known).sum(0) + alpha)
                    names.append(name)
            order = np.argsort(np.where(known, dist, np.inf), axis=0, kind="stable")
            for k in [3, 5, 8]:
                ix = order[:k]
                h = np.take_along_axis(positive, ix, axis=0)
                ok = np.take_along_axis(known, ix, axis=0)
                name = f"nearest_{group}_{k}"
                output[f"{name}_{y}"] = (h.sum(0) + prior) / (ok.sum(0) + 1)
                names.append(name)

    return dict(names=np.array(names), **output)


def region18_analogs(labels, historical, w, y, ids, pool, rate, weather_names):
    YEARS = [y]
    model = {f"pool_{y}": pool, "history_rate": rate}
    weather = {str(y): w, "names": np.array(weather_names)}
    latitude = -44 + (ids // 2250 * 4 + 1.5) * 0.005
    longitude = 110 + (ids % 2250 * 4 + 1.5) * 0.005
    spatial = np.column_stack(
        (latitude * 111, longitude * 111 * np.cos(np.deg2rad(latitude.mean())))
    )
    spatial -= np.mean(spatial, axis=0)

    center = np.nanmedian(historical, axis=0)
    q25, q75 = np.nanpercentile(historical, [25, 75], axis=0)
    regional = np.nanpercentile(historical.reshape(-1, 12), [25, 75], axis=0)
    scale = np.maximum(regional[1] - regional[0], 1.0e-5)
    local_scale = np.maximum(q75 - q25, 0.2 * scale)
    rng = np.random.default_rng(180102)
    case_y, case_block = np.where(labels == 1)
    back_y, back_block = [], []
    for i, label in enumerate(labels):
        ix = rng.choice(np.flatnonzero(label >= 0), 3000, replace=False)
        back_y.extend([i] * len(ix))
        back_block.extend(ix)
    back_y, back_block = np.array(back_y), np.array(back_block)
    output = {}
    names = []

    def store(name, y, arr):
        assert np.isfinite(arr).all()
        output[f"{name}_{y}"] = arr.astype(np.float32)
        if y == YEARS[0]:
            names.append(name)

    for group, columns in {
        "water": [0, 1, 2, 3, 8, 9],
        "vegetation": [4, 5, 10, 11],
        "levels": [0, 2, 4, 6, 8, 10],
    }.items():
        for relative, spatial_km in [(False, 50), (True, 50), (True, 180)]:

            def features(values, positions):
                if relative:
                    climate = (
                        values[:, columns] - center[positions][:, columns]
                    ) / local_scale[positions][:, columns]
                else:
                    climate = values[:, columns] / scale[columns]
                return np.column_stack(
                    (
                        np.nan_to_num(climate, nan=0, posinf=0, neginf=0),
                        spatial[positions] / spatial_km,
                    )
                )

            positives = cKDTree(features(historical[case_y, case_block], case_block))
            background = cKDTree(features(historical[back_y, back_block], back_block))
            for year in YEARS:
                pool = model[f"pool_{year}"]
                x = features(weather[str(year)][pool], pool)
                d_case = positives.query(x, k=[3, 16, 48])[0]
                d_bg = background.query(x, k=[12, 64, 192])[0]
                for j, k in enumerate([3, 16, 48]):
                    # k-neighbour volume density ratio, in log space up to a constant scale.
                    risk = np.log((d_bg[:, j] + 0.01) / (d_case[:, j] + 0.01))
                    store(
                        f"kernel_{group}_{int(relative)}_{spatial_km}_{k}", year, risk
                    )
    for year in YEARS:
        pool = model[f"pool_{year}"]
        target = weather[str(year)][pool]
        for group, columns in {
            "water": [0, 1, 2, 3, 8, 9],
            "vegetation": [4, 5, 10, 11],
            "levels": [0, 2, 4, 6, 8, 10],
        }.items():
            distance = np.nanmean(
                (
                    (historical[:, pool][:, :, columns] - target[:, columns])
                    / scale[columns]
                )
                ** 2,
                axis=2,
            )
            for width in (0.35, 1.0, 2.0):
                weights = np.exp(
                    -np.nan_to_num(distance, nan=100) / (2 * width * width)
                )
                prior = model["history_rate"][pool]
                prob = ((weights * (labels[:, pool] == 1)).sum(axis=0) + prior) / (
                    (weights * (labels[:, pool] >= 0)).sum(axis=0) + 1.0
                )
                store(f"local_{group}_{width}", year, prob)
        for j, name in enumerate(weather["names"].tolist()):
            store(
                "anomaly_" + name,
                year,
                np.nan_to_num(
                    (target[:, j] - center[pool, j]) / local_scale[pool, j], nan=0.0
                ),
            )
    return dict(names=np.asarray(names), **output)
