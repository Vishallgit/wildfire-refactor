"""January ranking, fitted tree inference and spatial retention rules."""

from pathlib import Path
import gzip, json, heapq, math
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter
from scipy.special import expit
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import geodesic as geo
from geodesic import geodesic_distance_m
from selection import check_file as ck, read


def checked(path, rec):
    return ck(path, rec["sha256"])


def ll(ids):
    return (-44 + (ids // 2250 * 4 + 1.5) * 0.005, 110 + (ids % 2250 * 4 + 1.5) * 0.005)


def checked_record(path, rec):
    s = path.stat()
    if s.st_size != rec["bytes"]:
        raise ValueError(path)
    return ck(path, rec["sha256"])


def features(fr, p, names):
    if not names:
        return {}
    master_rec = fr["source_identity"]
    master = Path(master_rec["path"]).parent
    m = read(ck(Path(master_rec["path"]), master_rec["sha256"]))

    def config(rec):
        return read(ck(master / rec["path"], rec["sha256"]))

    runtime = config(m["runtime_receipt"])
    cfg = config(m["config"])
    if (
        fr["region_sha256"] != m["region_sha256"]
        or runtime["region_sha256"] != fr["region_sha256"]
    ):
        raise ValueError("Geometry mismatch")
    regs = {r["path"]: r for r in runtime["files"] + m["authoritative_files"]}

    def mmap(name):
        key = "RUNTIME_MMAP/" + name + ".npy"
        path = master / key
        return np.load(
            checked_record(path, regs[key]), mmap_mode="r", allow_pickle=False
        )

    ix = p["ix"]
    ids = p["allids"]
    n = len(ix)
    if not np.array_equal(ids, mmap("global_block_ids")):
        raise ValueError("ID mapping")
    member = mmap("member_mask")[ix]
    area = mmap("area_km2")[ix]

    def average(x, ok, slots, w):
        valid = ok & slots & np.isfinite(x)
        weights = np.where(valid, w, 0.0)
        den = weights.sum(axis=1, dtype=np.float64)
        return np.divide(
            (weights * np.where(valid, x, 0.0)).sum(axis=1, dtype=np.float64),
            den,
            out=np.full(len(x), np.nan),
            where=den > 0,
        )

    result = {}
    monthly = {}
    for name in names:
        field, kind = name.split("__")
        if kind == "rank_fraction":
            result[name] = 1 - np.arange(n, dtype=float) / max(1, len(ids) - 1)
        elif kind in ("mean", "native_mode"):
            rel = f"DELIVERED_FEATURE_PARTITIONS/{field}/static.h5"
            with h5py.File(ck(master / rel, regs[rel]["sha256"])) as h:
                x = h["values"][0][ix]
                valid = h["valid"][0][ix].astype(bool)
            if kind == "mean":
                result[name] = average(x, valid, member, area)
            else:
                ok = valid & member
                w = np.where(ok, area, 0.0)
                codes = np.unique(x[ok])
                values = np.full(n, np.nan)
                good = w.sum(1) > 0
                if len(codes):
                    values[good] = codes[
                        np.argmax(
                            np.column_stack(
                                [(w * (x == code)).sum(1)[good] for code in codes]
                            ),
                            axis=1,
                        )
                    ]
                result[name] = values
        else:
            transform, lag = kind.split("_lag")
            monthly.setdefault(int(lag), []).append(
                (name, cfg["monthly_fields"].index(field), transform)
            )
            result[name] = np.empty(n, dtype=float)
    prep = {Path(r["path"]).name: r for r in fr["preprocessing_files"]}

    def normalizer(name):
        rec = prep[name]
        path = Path(rec["path"])
        return np.load(checked_record(path, rec), mmap_mode="r", allow_pickle=False)

    if monthly:
        mu = normalizer("seasonal_mean.npy")
        sd = normalizer("seasonal_scale.npy")
    for lag, cols in monthly.items():
        month = fr["fold"]["forecast_sources"][-lag - 1]
        year = month // 100
        ti = runtime["year_months"][str(year)].index(month)
        cm = month % 100 - 1
        values = mmap(f"values_{year}")
        valid = mmap(f"validity_{year}")
        for start in range(0, n, 512):
            s = slice(start, min(n, start + 512))
            rows = ix[s]
            x = values[rows, ti]
            bits = valid[rows, ti]
            means = mu[rows, cm]
            scales = sd[rows, cm]
            for name, j, kind in cols:
                col = x[:, :, j]
                ok = (bits >> j & 1).astype(bool)
                if kind == "anomaly":
                    z = np.zeros_like(col, dtype=np.float32)
                    z[ok] = (col[ok] - means[:, :, j][ok]) / scales[:, :, j][ok]
                    col = z
                elif kind != "raw":
                    raise ValueError(kind)
                result[name][s] = average(col, ok, member[s], area[s])
    return result


def region_one(fr, p):
    raw = len(p["ids"])
    f = p["feat"]
    kept = np.ones(raw, bool)
    cat = f["iwashashi__native_mode"]
    if np.unique(cat[np.isfinite(cat)]).size >= 2:
        kept &= cat != 5
    for name, high in [
        ("precipitation__raw_lag13", True),
        ("awra_dd__anomaly_lag13", True),
        ("kndvi__raw_lag13", False),
        ("precipitation__raw_lag00", False),
    ]:
        x = f[name]
        v = x[kept & np.isfinite(x)]
        if kept.sum() <= 399 or np.unique(v).size < 2:
            continue
        cut = np.median(v)
        drop = kept & (x >= cut if high else x <= cut)
        if drop.sum() * 100 <= 60 * kept.sum():
            kept &= ~drop
    ids = p["allids"]
    incoming = p["ids"][kept]
    ix = p["ix"][kept]
    if not len(incoming) or min(22, 22 * raw // 1488, 3 * raw // 100) == 0:
        return incoming[:0]
    lat, lon, xyz = shape(ids)
    il, io = (lat[ix], lon[ix])
    dist = geo.geodesic_distance_m(il[:, None], io[:, None], il[None, :], io[None, :])
    master = Path(fr["source_identity"]["path"]).parent
    m = read(master / "MASTER_DATA_MANIFEST.json")
    r = m["runtime_receipt"]
    rt = read(ck(master / r["path"], r["sha256"]))
    files = {
        int(Path(f["path"]).stem): f
        for f in rt["target_files"]
        if f["path"].startswith("HISTORICAL_TARGET_STORE/monthly/")
        and f["path"].endswith(".npz")
    }
    hist = hist_rates(ids, fr["year"], master, files, {})
    context = []
    for i, g in enumerate(cKDTree(xyz).query_ball_point(xyz[ix], 15000.000001)):
        g = np.asarray(g)
        within = geo.geodesic_distance_m(il[i], io[i], lat[g], lon[g]) <= 15000.000001
        context.append(p["logits"][g[within]].mean())
    orders = {}
    for name, val in [
        ("seasons", (hist["jan"][ix] + hist["summer"][ix]) / 2),
        ("jan", hist["jan"][ix]),
        ("context15", np.asarray(context)),
    ]:
        order = rank(val, incoming)
        for spacing in (0, 5):
            orders[name, spacing] = diversify(order, dist, spacing)
    subset = choose(
        {"orders": orders, "cap": raw * 3 // 100},
        (("seasons", 5), ("context15", 0), 60),
    )
    ids = incoming[subset]
    local = np.full(len(incoming), -1, int)
    local[subset] = np.arange(len(ids))
    d = dist[np.ix_(subset, subset)]

    def priority(name):
        mapped = local[orders[name, 0]]
        return np.argsort(diversify(mapped[mapped >= 0], d, 5)) + 1

    order = np.argsort(
        np.minimum(priority("jan") * 75, priority("context15") * 25), kind="stable"
    )[: min(33, 33 * raw // 1488)]
    ids = ids[order]
    d = d[np.ix_(order, order)] / 1000
    np.fill_diagonal(d, np.inf)
    support = np.exp(-0.5 * (d / 5) ** 2) @ (1 / (1 + np.arange(len(ids))))
    order = np.argsort(-support, kind="stable")
    blocked = np.zeros(len(ids), bool)
    front = []
    for i in order:
        if not blocked[i]:
            front.append(i)
            blocked |= d[i] <= 8
    order = np.r_[np.asarray(front, int), order[~np.isin(order, front)]]
    return ids[order[: min(3 * raw // 100, 22, 22 * raw // 1488)]]


def shape(ids):
    row, col = np.divmod(ids, 2250)
    lat = -44 + (4 * row + 1.5) * 0.005
    lon = 110 + (4 * col + 1.5) * 0.005
    r, l = (np.radians(lat), np.radians(lon))
    e2 = 0.0066943799901413165
    n = 6378137 / np.sqrt(1 - e2 * np.sin(r) ** 2)
    return (
        lat,
        lon,
        np.column_stack(
            (
                n * np.cos(r) * np.cos(l),
                n * np.cos(r) * np.sin(l),
                n * (1 - e2) * np.sin(r),
            )
        ),
    )


def hist_rates(ids, year, master, files, cache):
    row, col = np.divmod(ids, 2250)
    row -= row.min()
    col -= col.min()
    dims = (row.max() + 1, col.max() + 1)

    def smooth(a, sigma):
        image = np.zeros(dims)
        image[row, col] = a
        return gaussian_filter(image, sigma, mode="constant")[row, col]

    out = {}
    for name, months, n_seasons in [
        ("jan", (1,), 17),
        ("summer", (9, 10, 11, 12, 1, 2, 3), 5),
    ]:
        periods = [
            [(season - (m >= 9)) * 100 + m for m in months]
            for season in range(2004, year)
        ]
        periods = [
            seq
            for seq in periods
            if max(seq) <= (year - 1) * 100 + 10 and all((m in files for m in seq))
        ]
        dates = [m for seq in periods[-n_seasons:] for m in seq]
        pos = np.zeros(len(ids), dtype=int)
        known = pos.copy()
        for m in dates:
            if m not in cache:
                with np.load(
                    checked(master / files[m]["path"], files[m]), allow_pickle=False
                ) as f:
                    labels = f["strict_label"]
                    assert (
                        labels.shape == ids.shape and np.isin(labels, [-1, 0, 1]).all()
                    )
                    if "global_block_ids" in f:
                        assert np.array_equal(f["global_block_ids"], ids)
                    cache[m] = labels.astype(np.int8)
            pos += cache[m] == 1
            known += cache[m] >= 0
        global_rate = (pos.sum() + 1) / (known.sum() + 2000)
        estimates = [
            (smooth(pos, s) + 2 * global_rate) / (smooth(known, s) + 2)
            for s in (1.5, 5)
        ]
        out[name] = np.log(np.sqrt(estimates[0] * estimates[1]) + 1e-05)
    return out


def rank(values, ids):
    return np.lexsort((ids, -values))


def diversify(order, dist, km):
    if km == 0:
        return order
    result = []
    left = np.ones(len(order), bool)
    while left.any():
        eligible = left.copy()
        for ix in order:
            if eligible[ix]:
                result.append(ix)
                left[ix] = False
                eligible[dist[ix] <= km * 1000 + 1e-06] = False
    return np.array(result, dtype=int)


def choose(panel, spec):
    a, b, share = spec
    first = panel["orders"][a]
    second = panel["orders"][b]
    n = panel["cap"]
    k = (n * share + 50) // 100
    if k == 0:
        return second[:n]
    selected = first[:k]
    return np.r_[selected, second[~np.isin(second, selected)][: n - k]]


def _tree_values(tree, X):
    node = np.zeros(len(X), dtype=np.int32)
    leaf = np.asarray(tree["is_leaf"], dtype=bool)
    left = np.asarray(tree["left"], dtype=np.int32)
    right = np.asarray(tree["right"], dtype=np.int32)
    feature = np.asarray(tree["feature_idx"], dtype=np.int32)
    threshold = np.asarray(tree["num_threshold"], dtype=np.float64)
    value = np.asarray(tree["value"], dtype=np.float64)
    missing_left = np.asarray(tree["missing_go_to_left"], dtype=bool)
    while True:
        active = np.flatnonzero(~leaf[node])
        if not len(active):
            break
        at = node[active]
        x = X[active, feature[at]]
        go_left = np.where(np.isnan(x), missing_left[at], x <= threshold[at])
        node[active] = np.where(go_left, left[at], right[at])
    return value[node]


def _raw_model(model, X):
    result = np.full(len(X), model["baseline_raw"], dtype=np.float64)
    for tree in model["trees"]:
        result += _tree_values(tree, X)
    assert np.isfinite(result).all()
    return result


def _rank_descending(values):
    order = np.argsort(-np.asarray(values), kind="stable")
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(len(order))
    return ranks


def _select(exact_score, coverage_score, recipe, cap, ids):
    n = len(exact_score)
    re, rc = (_rank_descending(exact_score), _rank_descending(coverage_score))
    e = int(recipe["exact_percent"])
    if recipe["kind"] == "rank_mean":
        f = int(recipe["forecast_percent"])
        cost = (100 - f) * (e * re + (100 - e) * rc) + 100 * f * np.arange(
            n, dtype=np.int64
        )
        order = np.argsort(cost, kind="stable")
    elif recipe["kind"] == "threshold_then_cover":
        high = np.flatnonzero(exact_score >= recipe["logit_cutoff"])
        weight = recipe["within_threshold_exact_weight"]
        priority = weight * re[high] + (100 - weight) * rc[high]
        primary_count = cap - cap * recipe["coverage_reserve_percent"] // 100
        ordered = high[np.argsort(priority, kind="stable")]
        if "tile_width_blocks" in recipe and len(ordered) > primary_count:
            width = recipe["tile_width_blocks"]
            row, col = np.divmod(np.asarray(ids)[ordered], 2250)
            tiles = row // width * 2250 + col // width
            visits = {}
            turn = np.empty(len(ordered), dtype=int)
            for index, tile in enumerate(tiles):
                turn[index] = visits.get(tile, 0)
                visits[tile] = turn[index] + 1
            ordered = ordered[np.argsort(turn, kind="stable")]
        primary = ordered[:primary_count]
        retained = np.zeros(n, dtype=bool)
        retained[primary] = True
        coverage_order = np.argsort(rc, kind="stable")
        order = np.r_[primary, coverage_order[~retained[coverage_order]]]
    elif recipe["kind"] == "reciprocal_rank":
        k = int(recipe["smoothing"])
        score = e / (k + re + 1.0) + (100 - e) / (k + rc + 1.0)
        order = np.argsort(-score, kind="stable")
    elif recipe["kind"] == "exact_quota_then_coverage":
        exact_order = np.argsort(re, kind="stable")
        coverage_order = np.argsort(rc, kind="stable")
        quota = e * cap // 100
        kept_exact = exact_order[:quota]
        keep = np.zeros(n, dtype=bool)
        keep[kept_exact] = True
        order = np.r_[kept_exact, coverage_order[~keep[coverage_order]]]
    else:
        raise ValueError("Unknown forecast ranking recipe")
    mask = np.zeros(n, dtype=bool)
    mask[order[:cap]] = True
    assert int(mask.sum()) == min(n, cap)
    return mask


def capped_order(ids, exact_score, cover_score, rule, limit):
    exact_order = np.argsort(-exact_score, kind="stable")
    cover_order = np.argsort(-cover_score, kind="stable")
    if rule["kind"] == "rank_fusion":
        exact_rank = np.argsort(exact_order) + 1
        cover_rank = np.argsort(cover_order) + 1
        weight = rule["exact_percent"] / 100
        priority = weight / (60 + exact_rank) + (1 - weight) / (60 + cover_rank)
        return np.argsort(-priority, kind="stable")[:limit]
    exact_head = exact_order[exact_score[exact_order] >= rule["exact_logit"]]
    if rule["tile"]:
        width = rule["tile"]
        row, col = np.divmod(ids, 2250)
        tile = row // width * 2250 + col // width
        shortlist = cover_order[: min(len(ids), 6 * limit)]
        visits = {}
        if rule["discount_exact_tiles"]:
            for block in exact_head[:limit]:
                key = tile[block]
                visits[key] = visits.get(key, 0) + 1
        turns = []
        for block in shortlist:
            key = tile[block]
            turns.append(visits.get(key, 0))
            visits[key] = turns[-1] + 1
        cover_order = np.r_[
            shortlist[np.argsort(turns, kind="stable")], cover_order[len(shortlist) :]
        ]
    retained = np.zeros(len(ids), dtype=bool)
    result = []
    i = j = taken_exact = 0
    for step in range(1, limit + 1):
        while i < len(exact_head) and retained[exact_head[i]]:
            i += 1
        if i < len(exact_head) and 100 * taken_exact < rule["exact_percent"] * step:
            block = exact_head[i]
            taken_exact += 1
        else:
            while retained[cover_order[j]]:
                j += 1
            block = cover_order[j]
        retained[block] = True
        result.append(block)
    return np.asarray(result, dtype=int)


def linear_order(panel, recipe):
    raw = np.column_stack([panel["feat"][name] for name in recipe["feature_names"]])
    median = np.array(recipe["medians"])
    features = np.clip(
        (np.where(np.isfinite(raw), raw, median) - median) / np.array(recipe["scales"]),
        -8.0,
        8.0,
    )
    score = features @ np.array(recipe["coefficients"]) + recipe["intercept"]
    return np.argsort(-score, kind="stable")


def spaced(block_ids, raw_logits, activity_mean):
    ids = np.asarray(block_ids, dtype=np.int64)
    scores = np.asarray(raw_logits)
    if (
        ids.ndim != 1
        or scores.shape != ids.shape
        or (not np.isfinite(scores).all())
        or (len(np.unique(ids)) != len(ids))
    ):
        raise ValueError("Expected distinct block IDs and one finite score per block")
    if not math.isfinite(activity_mean) or activity_mean < 0:
        raise ValueError("Activity mean must be finite and nonnegative")
    count = min(len(ids), math.ceil(30 * activity_mean))
    pool = ids[np.lexsort((ids, -scores))[:count]]
    if count < 50:
        return pool
    lat = -44 + (4 * (pool // 2250) + 1.5) * 0.005
    lon = 110 + (4 * (pool % 2250) + 1.5) * 0.005
    available = np.ones(count, dtype=bool)
    chosen = []
    for i in range(count):
        if available[i]:
            chosen.append(i)
            if len(chosen) == 3:
                break
            distances = geodesic_distance_m(
                np.full(count, lat[i]), np.full(count, lon[i]), lat, lon
            )
            available &= distances > 35000 + 1e-06
    return pool[chosen]


def xyz(lat, lon):
    p, l = (np.deg2rad(lat), np.deg2rad(lon))
    e = geo.WGS84_F * (2 - geo.WGS84_F)
    r = geo.WGS84_A / np.sqrt(1 - e * np.sin(p) ** 2)
    return np.column_stack(
        (r * np.cos(p) * np.cos(l), r * np.cos(p) * np.sin(l), r * (1 - e) * np.sin(p))
    )


def neighborhood(allids, candidate_rows):
    lat, lon = ll(allids)
    points = xyz(lat, lon)
    edges = cKDTree(points[candidate_rows]).sparse_distance_matrix(
        cKDTree(points), 10000.000001, output_type="coo_matrix"
    )
    keep = np.ones(len(edges.data), dtype=bool)
    rim = np.flatnonzero(edges.data > 9999.0)
    if len(rim):
        a, b = (candidate_rows[edges.row[rim]], edges.col[rim])
        keep[rim] = (
            geo.geodesic_distance_m(lat[a], lon[a], lat[b], lon[b]) <= 10000.000001
        )
    graph = csr_matrix(
        (np.ones(keep.sum(), dtype=np.int8), (edges.row[keep], edges.col[keep])),
        shape=(len(candidate_rows), len(allids)),
    )
    return graph


def greedy(graph, risk, exact_gain, cover_total, cap, exact_weight, first_gain):
    if exact_weight == 1:
        return np.arange(cap)
    exact = exact_gain * exact_weight
    cover = (1 - exact_weight) / cover_total
    upper = exact + cover * first_gain
    heap = [(-float(value), i, 0) for i, value in enumerate(upper)]
    heapq.heapify(heap)
    covered = np.zeros(len(risk), dtype=bool)
    chosen = []
    while len(chosen) < cap:
        _, i, stamp = heapq.heappop(heap)
        cells = graph.indices[graph.indptr[i] : graph.indptr[i + 1]]
        if stamp == len(chosen):
            chosen.append(i)
            covered[cells] = True
        else:
            gain = exact[i] + cover * risk[cells[~covered[cells]]].sum()
            heapq.heappush(heap, (-float(gain), i, len(chosen)))
    return np.asarray(chosen)


def coverage_select(panel, policy):
    ix = panel["ix"]
    cap = policy["cap_numerator"] * len(ix) // policy["cap_denominator"]
    risk = expit(panel["logits"].astype(np.float64))
    assert cap > 0 and np.all(np.diff(risk[ix]) <= 0)
    graph = neighborhood(panel["allids"], ix)
    initial = np.asarray(graph @ risk).ravel()
    exact_total = risk[ix[:cap]].sum()
    cover_total = risk[np.unique(graph.indices)].sum()
    assert exact_total > 0 and cover_total > 0
    exact_gain = risk[ix] / exact_total
    trials = []
    best_key = None
    for weight in policy["exact_weights"]:
        order = greedy(graph, risk, exact_gain, cover_total, cap, weight, initial)
        assert len(np.unique(order)) == cap
        exact = float(exact_gain[order].sum())
        cover = float(risk[np.unique(graph[order].indices)].sum() / cover_total)
        trials.append(
            dict(exact_weight=weight, exact_proxy=exact, coverage_proxy=cover)
        )
        key = (min(exact, cover), exact + cover)
        if best_key is None or key > best_key:
            mask = np.zeros(len(ix), dtype=bool)
            mask[order] = True
            best_key = key
            winner = weight
    return (mask, dict(winner=winner, compared=trials))


GROUPS = {
    "heat": {"tmax": 1, "tmin": 1},
    "dryness": {"awra_s0": -1, "precipitation": -1, "awra_ss": -1},
    "heat_dryness": {"tmax": 1, "awra_s0": -1, "precipitation": -1, "vp3pm": -1},
}


def recipes():
    yield {"kind": "rank"}
    for width in (2, 4, 8, 16):
        yield {"kind": "tile_round_robin", "width": width}
    for pool_depth in (2, 4, 8):
        for radius in (3, 5, 10, 15):
            for w in (25, 50, 75, 100):
                for isolated in (False, True):
                    yield dict(
                        kind="spatial_rank",
                        pool_depth=pool_depth,
                        radius_km=radius,
                        prefer_isolated=isolated,
                        spatial_percent=w,
                    )
    for depth in (2, 4, 8):
        for name in GROUPS:
            for lags in ((0,), (0, 5), (0, 5, 13, 22)):
                for weather_weight in (25, 50, 75, 100):
                    yield dict(
                        kind="forecast_weather",
                        group=name,
                        lags=lags,
                        weather_weight=weather_weight,
                        depth=depth,
                    )


def weather_select(panel, recipe):
    ids = panel["ids"]
    cap = len(ids) // 100
    mask = np.zeros(len(ids), dtype=bool)
    if not cap:
        return mask
    if recipe["kind"] == "rank":
        order = np.arange(cap)
    elif recipe["kind"] == "spatial_rank":
        order = spatial_rank(panel, recipe, cap)
    elif recipe["kind"] == "regularized_linear":
        order = weather_linear_order(panel, recipe)
    elif recipe["kind"] == "tile_round_robin":
        row, col = np.divmod(ids, 2250)
        width = recipe["width"]
        tiles = row // width * 2250 + col // width
        unique, inverse = np.unique(tiles, return_inverse=True)
        counts = np.zeros(len(unique), dtype=int)
        turns = np.empty(len(ids), dtype=int)
        for i, tile in enumerate(inverse):
            turns[i] = counts[tile]
            counts[tile] += 1
        order = np.argsort(turns, kind="stable")
    else:
        assert recipe["kind"] == "forecast_weather"
        from scipy.stats import rankdata

        n = min(len(ids), cap * recipe["depth"])
        cost = np.zeros(n)
        for field, sign in GROUPS[recipe["group"]].items():
            for lag in recipe["lags"]:
                x = panel["feat"][f"{field}__anomaly_lag{lag:02}"][:n]
                good = np.isfinite(x)
                ranks = np.full(n, 0.5)
                if np.any(good):
                    ranks[good] = (rankdata(-sign * x[good]) - 0.5) / good.sum()
                cost += ranks
        cost /= len(GROUPS[recipe["group"]]) * len(recipe["lags"])
        weight = recipe["weather_weight"] / 100
        cost = weight * cost + (1 - weight) * (np.arange(n) + 0.5) / n
        order = np.argsort(cost, kind="stable")
    mask[order[:cap]] = True
    return mask


def spatial_rank(panel, recipe, cap):
    ids = panel["ids"]
    n = min(len(ids), cap * recipe["pool_depth"])
    lat, lon = ll(ids[:n])
    coords = xyz(lat, lon)
    radius = recipe["radius_km"] * 1000
    tree = cKDTree(coords)
    edges = tree.sparse_distance_matrix(tree, radius, output_type="coo_matrix")
    influence = np.exp(-2 * (edges.data / radius) ** 2)
    ranks = np.arange(n)
    likelihood = np.exp(-ranks / max(1, cap))
    density = np.bincount(
        edges.row, weights=influence * likelihood[edges.col], minlength=n
    )
    order = np.argsort(-density, kind="stable")
    priority = np.empty(n, dtype=int)
    priority[order] = ranks
    if recipe["prefer_isolated"]:
        priority = n - 1 - priority
    w = recipe["spatial_percent"]
    return np.argsort(w * priority + (100 - w) * ranks, kind="stable")


def weather_linear_order(panel, recipe):
    raw = np.column_stack([panel["feat"][name] for name in recipe["feature_names"]])
    median = np.array(recipe["medians"])
    features = np.clip(
        (np.where(np.isfinite(raw), raw, median) - median) / np.array(recipe["scales"]),
        -8.0,
        8.0,
    )
    score = features @ np.array(recipe["coefficients"]) + recipe["intercept"]
    return np.argsort(-score, kind="stable")


def select_large_pool(panel, logits, policy):
    pool = panel["ix"]
    cap = len(pool) // 100
    assert len(pool) >= policy["keep_all_below"] and cap > 0
    assert np.array_equal(panel["ids"], panel["allids"][pool])
    risk = expit(logits.astype(np.float64))
    graph = neighborhood(panel["allids"], pool)
    reachable = float(risk[np.unique(graph.indices)].sum())
    top_mass = float(risk[pool[:cap]].sum())
    assert reachable > 0 and top_mass > 0
    first_gains = np.asarray(graph @ risk).ravel()
    exact_gains = risk[pool] / top_mass
    best_key = None
    best_mask = None
    best_rule = None
    tested = 0

    def compare(mask, rule):
        nonlocal best_key, best_mask, best_rule, tested
        tested += 1
        assert mask.dtype == bool and mask.shape == pool.shape and (mask.sum() == cap)
        covered = np.unique(graph[mask].indices)
        key = (
            float(risk[covered].sum() / reachable),
            float(risk[pool[mask]].sum() / top_mass),
        )
        if best_key is None or key > best_key:
            best_key, best_mask, best_rule = (key, mask.copy(), rule)

    for rule in recipes():
        compare(weather_select(panel, rule), rule)
    for weight in policy["greedy_exact_weights"]:
        indices = greedy(graph, risk, exact_gains, reachable, cap, weight, first_gains)
        mask = np.zeros(len(pool), dtype=bool)
        mask[indices] = True
        compare(mask, {"kind": "greedy_coverage", "exact_weight": weight})
    return (
        best_mask,
        dict(
            rule=best_rule,
            tested=tested,
            fraction_of_reachable_score_within_10km=best_key[0],
            fraction_of_top_ranked_score_on_selected_blocks=best_key[1],
        ),
    )


def apply(label, year, ranking, fr, policy):
    pool = ranking.candidates
    n = len(pool)
    if (
        label in ("33", "37", "18")
        or n < policy.get("keep_all_below", 0)
        or year in policy.get("unfiltered_years", ())
    ):
        return pool
    if label == "38":
        return spaced(ranking.ids, ranking.logits, ranking.mean)
    panel = dict(
        ids=pool,
        allids=ranking.ids,
        ix=ranking.order[:n],
        logits=ranking.logits,
        y=year,
    )
    if label == "1":
        panel["feat"] = features(
            fr,
            panel,
            [
                "iwashashi__native_mode",
                "precipitation__raw_lag13",
                "awra_dd__anomaly_lag13",
                "kndvi__raw_lag13",
                "precipitation__raw_lag00",
            ],
        )
        return region_one(fr, panel)
    cap = n * policy["cap_numerator"] // policy["cap_denominator"]
    if cap == 0:
        return pool[:0]
    if label == "27":
        return pool[coverage_select(panel, policy)[0]]
    if label == "30.1":
        panel["feat"] = features(
            fr,
            panel,
            [
                f"{field}__anomaly_lag{lag:02}"
                for field in (
                    "awra_s0",
                    "precipitation",
                    "awra_ss",
                    "tmax",
                    "tmin",
                    "vp3pm",
                )
                for lag in (0, 5, 13, 22)
            ],
        )
        return pool[select_large_pool(panel, ranking.logits, policy)[0]]
    recipe = policy["ranking_recipe"]
    names = policy.get("feature_names") or recipe["feature_names"]
    panel["feat"] = features(fr, panel, names)
    if "trees" not in policy:
        return pool[np.sort(linear_order(panel, recipe)[:cap])]
    raw = np.column_stack([panel["feat"][name] for name in names]).astype(np.float64)
    data = np.where(
        np.isfinite(raw), raw, np.asarray(policy["imputation_medians"], float)
    )
    file = ck(Path(__file__).with_name(policy["trees"]), policy["tree_sha256"])
    weights = json.loads(gzip.decompress(file.read_bytes()))
    exact = _raw_model(weights["exact_model"], data)
    coverage = _raw_model(weights["coverage_model"], data)
    if label == "19":
        lookahead = policy["ranking_limit_basis_points"] * n // 10000
        return pool[capped_order(pool, exact, coverage, recipe, lookahead)[:cap]]
    return pool[_select(exact, coverage, recipe, cap, pool)]
