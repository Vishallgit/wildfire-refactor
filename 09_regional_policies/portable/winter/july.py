"""Final July regional score, interval and coverage filters."""

import heapq
from pathlib import Path

import geodesic as geo
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from .common import STORE, booster, check, need, read, receipt


def coordinates(ids):
    lat = -44 + (ids // 2250 * 4 + 1.5) * 0.005
    lon = 110 + (ids % 2250 * 4 + 1.5) * 0.005
    phi, lam = np.deg2rad(lat), np.deg2rad(lon)
    e2 = geo.WGS84_F * (2 - geo.WGS84_F)
    r = geo.WGS84_A / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    xyz = np.column_stack(
        (
            r * np.cos(phi) * np.cos(lam),
            r * np.cos(phi) * np.sin(lam),
            r * (1 - e2) * np.sin(phi),
        )
    )
    return lat, lon, xyz


MONTHLY = (
    "awra_dd",
    "awra_e0",
    "awra_etot",
    "awra_qtot",
    "awra_s0",
    "awra_sd",
    "awra_ss",
    "kndvi",
    "ignitions",
    "era5_msl",
    "era5_u10",
    "era5_v10",
    "precipitation",
    "tmax",
    "tmean",
    "tmin",
    "vp3pm",
    "vp9am",
    "pulse_magnitude",
    "time_since_peak",
    "tsf",
    "cape_dmax",
)
NUMERIC = (
    "elevation",
    "slope",
    "distance_major_roads",
    "distance_railway",
    "distance_transmission",
    "population",
    "aspect_sin",
    "aspect_cos",
    "aspect_degrees",
)
CATEGORICAL = ("vegetation", "iwashashi", "pyroregion")


def graph(full, idx, km=10):
    lat, lon, xyz = coordinates(full)
    tree = cKDTree(xyz)
    rr = []
    cc = []
    for start in range(0, len(idx), 384):
        near = tree.query_ball_point(xyz[idx[start : start + 384]], (km * 1000 + 1e-6))
        a = np.repeat(np.arange(start, start + len(near)), [len(x) for x in near])
        b = np.concatenate(near).astype(np.int32)
        d = geo.geodesic_distance_m(lat[idx[a]], lon[idx[a]], lat[b], lon[b])
        ok = d <= (km * 1000 + 1e-6)
        rr.append(a[ok])
        cc.append(b[ok])
    r = np.concatenate(rr)
    c = np.concatenate(cc)
    return csr_matrix((np.ones(len(r), bool), (r, c)), shape=(len(idx), len(full)))


def source(fr, full, year):
    master = Path(fr["source_identity"]["path"]).parent
    manifest = read(check(master / "MASTER_DATA_MANIFEST.json", fr["source_identity"]))
    rr = manifest["runtime_receipt"]
    runtime = read(check(master / rr["path"], rr))
    need(
        runtime["region_sha256"] == manifest["region_sha256"] == fr["region_sha256"],
        "Archive domain",
    )
    need(
        fr["fold"]["forecast_sources"]
        == [
            i // 12 * 100 + i % 12 + 1
            for i in range((year - 2) * 12 + 4, year * 12 + 4)
        ],
        "July forecast window",
    )
    files = {a["path"]: a for a in runtime["files"] + manifest["authoritative_files"]}
    checked = set()

    def loadfile(rel):
        if rel.startswith("HISTORICAL_TARGET_STORE/"):
            need(
                int(Path(rel).stem) < year * 100 + 1 and rel.endswith("07.npz"),
                "Prior July only",
            )
        if rel not in checked:
            check(master / rel, files[rel])
            checked.add(rel)
        return master / rel

    def array(name):
        return np.load(
            loadfile("RUNTIME_MMAP/" + name + ".npy"), mmap_mode="r", allow_pickle=False
        )

    np.testing.assert_array_equal(full, array("global_block_ids"))
    return runtime, array, loadfile


def extract(src, year, ids, raw, ix):
    runtime, load, _ = src
    n = len(ix)
    ids = load("global_block_ids")
    member = load("member_mask").astype(bool)
    areas = load("area_km2")
    full_area = np.where(member, areas, 0).sum(1, dtype=np.float64)
    assert np.all(np.isfinite(full_area) & (full_area > 0))
    num = load("numeric_statics")
    numvalid = load("numeric_valid")
    cat = load("categorical_statics")
    catvalid = load("categorical_valid")
    assert num.shape == (len(ids), 16, len(NUMERIC)) and cat.shape == (
        len(ids),
        16,
        len(CATEGORICAL),
    )

    def aggregate(x, ok, mm, aa):
        valid = ok & mm[..., None] & np.isfinite(x)
        w = np.where(valid, aa[..., None], 0.0)
        den = w.sum(axis=-2)
        safe = np.where(valid, x, 0.0)
        mean = np.divide(
            (safe * w).sum(axis=-2), den, out=np.full(den.shape, np.nan), where=den > 0
        )
        delta = np.where(valid, x - mean[..., None, :], 0.0)
        sd = np.sqrt(
            np.divide(
                (delta * delta * w).sum(axis=-2),
                den,
                out=np.full(den.shape, np.nan),
                where=den > 0,
            )
        )
        return mean, sd

    nummean, numsd = aggregate(num, numvalid, member, areas)
    static_names = []
    static_values = []
    for j, name in enumerate(NUMERIC):
        for suffix, value in [("mean", nummean[:, j]), ("sd", numsd[:, j])]:
            static_names.append(name + "__native_" + suffix)
            static_values.append(value)
    for j, name in enumerate(CATEGORICAL):
        valid = catvalid[:, :, j] & member
        w = np.where(valid, areas, 0.0)
        den = w.sum(1)
        codes = np.unique(cat[:, :, j][valid])
        assert len(codes) < 512
        fractions = np.column_stack(
            [
                np.divide(
                    (w * (cat[:, :, j] == c)).sum(1),
                    den,
                    out=np.full(len(ids), np.nan),
                    where=den > 0,
                )
                for c in codes
            ]
        )
        mode = np.where(
            den > 0, codes[np.nan_to_num(fractions, nan=-1).argmax(1)], np.nan
        )
        static_names.append(name + "__native_mode")
        static_values.append(mode)
        for k, c in enumerate(codes):
            static_names.append(name + "__fraction_" + str(int(c)))
            static_values.append(fractions[:, k])
    static = np.column_stack(static_values).astype("f4")
    month_cache = {}
    months = [
        i // 12 * 100 + i % 12 + 1 for i in range((year - 2) * 12 + 4, year * 12 + 4)
    ]
    values = np.empty((n, 24, 22), dtype="f4")
    sds = np.empty_like(values)
    for t, month in enumerate(months):
        sy = month // 100
        if sy not in month_cache:
            month_cache[sy] = (load(f"values_{sy}"), load(f"validity_{sy}"))
        va, bits = month_cache[sy]
        ti = runtime["year_months"][str(sy)].index(month)
        for start in range(0, n, 1024):
            take = ix[start : start + 1024]
            x = np.asarray(va[take, ti])
            packed = np.asarray(bits[take, ti])
            assert not np.any(packed >> np.uint32(22))
            valid = ((packed[:, :, None] >> np.arange(22, dtype=np.uint32)) & 1).astype(
                bool
            )
            assert np.array_equal(valid, np.isfinite(x))
            values[start : start + len(take), t], sds[start : start + len(take), t] = (
                aggregate(x, valid, member[take], areas[take])
            )
    names = list(static_names)
    blocks = [static[ix]]
    for j, name in enumerate(MONTHLY):
        for lag in range(24):
            names.extend(
                [f"{name}__raw_lag{lag:02d}", f"{name}__native_sd_lag{lag:02d}"]
            )
            blocks.extend([values[:, 23 - lag, j, None], sds[:, 23 - lag, j, None]])

        def mean_available(x):
            ok = np.isfinite(x)
            ct = ok.sum(1)
            return np.divide(
                np.where(ok, x, 0).sum(1), ct, out=np.full(len(x), np.nan), where=ct > 0
            )

        for length in (3, 6, 12, 24):
            names.append(f"{name}__latest{length}_mean")
            blocks.append(mean_available(values[:, -length:, j])[:, None])
        names.extend(
            [
                name + "__latest3_minus_previous3",
                name + "__latest3_yoy",
                name + "__latestmonth_yoy",
            ]
        )
        blocks.extend(
            [
                (
                    mean_available(values[:, -3:, j])
                    - mean_available(values[:, -6:-3, j])
                )[:, None],
                (
                    mean_available(values[:, -3:, j])
                    - mean_available(values[:, 9:12, j])
                )[:, None],
                (values[:, -1, j] - values[:, -13, j])[:, None],
            ]
        )
    names.append("model_C__raw_logit")
    blocks.append(raw[ix, None])
    X = np.column_stack(blocks).astype("f4")
    assert X.shape == (n, len(names)) and not np.isinf(X).any()

    return names, X, full_area


def risk_columns(src, y, full, logits, idx, names, X):
    runtime, load, loadfile = src
    full = load("global_block_ids")
    member = load("member_mask").astype(bool)
    area = load("area_km2")
    static = load("numeric_statics")
    sv = load("numeric_valid")

    def avg(x, v):
        ok = member & v & np.isfinite(x)
        w = np.where(ok, area, 0)
        den = w.sum(1)
        return np.divide(
            (np.where(ok, x, 0) * w).sum(1),
            den,
            out=np.full(len(full), np.nan),
            where=den > 0,
        )

    stat = [avg(static[:, :, i], sv[:, :, i]) for i in range(static.shape[-1])]
    rr, cc = np.divmod(full, 2250)
    rr = rr - rr.min()
    cc = cc - cc.min()
    shape = (rr.max() + 1, cc.max() + 1)

    def smooth(x, r):
        ok = np.isfinite(x)
        a = np.zeros(shape)
        b = np.zeros(shape)
        a[rr, cc] = np.where(ok, x, 0)
        b[rr, cc] = ok
        return (gaussian_filter(a, r) / np.maximum(gaussian_filter(b, r), 1e-10))[
            rr, cc
        ]

    history = {}
    keep = [
        i
        for i, n in enumerate(names)
        if n.endswith(
            (
                "__native_mean",
                "__native_sd",
                "__raw_logit",
                "__raw_lag00",
                "__raw_lag09",
                "__raw_lag21",
                "__latest3_mean",
                "__latest12_mean",
                "__latest3_yoy",
                "__latest3_minus_previous3",
            )
        )
    ]

    X = X[:, keep]
    pool = np.zeros(len(full))
    pool[idx] = 1
    rank = rankdata(logits) / len(full)
    cols = [logits, rank, *stat]
    for radius in [1.5, 4, 10]:
        cols.extend(
            [smooth(rank, radius), rank - smooth(rank, radius), smooth(pool, radius)]
        )
    for prev in range(2004, y):
        if prev not in history:
            rel = f"HISTORICAL_TARGET_STORE/monthly/{prev}07.npz"
            with np.load(loadfile(rel), allow_pickle=False) as z:
                history[prev] = z["strict_label"]
                assert (
                    np.isin(history[prev], [-1, 0, 1]).all()
                    and history[prev].shape == full.shape
                )
    for window in (1, 3, 7, 30):
        past = np.stack([history[p] for p in range(max(2004, y - window), y)])
        known = (past >= 0).sum(0)
        hot = (past == 1).sum(0) / np.maximum(1, known)
        hot[known == 0] = np.nan
        cols.extend([hot, smooth(hot, 2), smooth(hot, 6)])
    vals = load("values_" + str(y))
    bits = load("validity_" + str(y))
    for month in (1, 4):
        i = runtime["year_months"][str(y)].index(100 * y + month)
        v = vals[:, i]
        ok = bits[:, i]
        for j in (0, 4, 5, 6, 7, 8, 12, 13, 14, 16, 20):
            cols.append(avg(v[:, :, j], ((ok >> j) & 1).astype(bool)))
    GX = np.column_stack(cols).astype("f4")
    X = np.column_stack([X, GX[idx]]).astype("f4")

    return X, GX


def region2(src, y, logit, idx, ordered):
    runtime, array, loadfile = src
    available = [
        i // 12 * 100 + i % 12 + 1 for i in range((y - 2) * 12 + 4, y * 12 + 4)
    ]
    ids = array("global_block_ids")
    member = array("member_mask").astype(bool)
    area = array("area_km2")
    rid, cid = np.divmod(ids, 2250)
    rid -= rid.min()
    cid -= cid.min()
    shape = (rid.max() + 1, cid.max() + 1)

    def smooth(values, r):
        ok = np.isfinite(values)
        a = np.zeros(shape)
        valid = np.zeros(shape)
        a[rid, cid] = np.where(ok, values, 0)
        valid[rid, cid] = ok
        return (gaussian_filter(a, r) / np.maximum(gaussian_filter(valid, r), 1e-12))[
            rid, cid
        ]

    def avg(x, v):
        known = member & v & np.isfinite(x)
        w = np.where(known, area, 0.0)
        den = w.sum(1)
        return np.divide(
            (np.where(known, x, 0.0) * w).sum(1),
            den,
            out=np.full(len(ids), np.nan),
            where=den > 0,
        )

    static = array("numeric_statics")
    sv = array("numeric_valid")
    cat = array("categorical_statics")
    cv = array("categorical_valid")
    static_cols = {
        f"static_{j}": avg(static[:, :, j], sv[:, :, j])
        for j in range(static.shape[-1])
    }
    for j in range(cat.shape[-1]):
        values = cat[:, :, j]
        valid = cv[:, :, j].astype(bool) & member
        for c in np.unique(values[valid]):
            static_cols[f"class_{j}_{c}"] = avg((values == c).astype("f4"), valid)
    history = {}

    def hot(y):
        if y not in history:
            with np.load(
                loadfile(f"HISTORICAL_TARGET_STORE/monthly/{y}07.npz")
            ) as data:
                history[y] = data["strict_label"]
        return history[y]

    cache = {}

    def monthly(y, mon):
        key = (y, mon)
        if key not in cache:
            vals = array("values_" + str(y))
            bits = array("validity_" + str(y))
            i = runtime["year_months"][str(y)].index(100 * y + mon)
            cache[key] = np.column_stack(
                [
                    avg(vals[:, i, :, j], ((bits[:, i] >> j) & 1).astype(bool))
                    for j in range(22)
                ]
            ).astype("f4")
        return cache[key]

    cols = dict(
        static_cols, raw_logit=logit, score_percentile=rankdata(logit) / len(ids)
    )
    original_pool = np.zeros(len(ids))
    original_pool[idx] = 1
    for r in (1.5, 4, 10):
        mean = smooth(cols["score_percentile"], r)
        cols[f"contrast_{r}"] = cols["score_percentile"] - mean
        cols[f"density_{r}"] = smooth(original_pool, r)
        cols[f"local_score_{r}"] = mean
    for window in (1, 3, 7, 30):
        h = np.stack([hot(year) for year in range(max(2004, y - window), y)])
        known = (h >= 0).sum(0)
        f = np.divide(
            (h == 1).sum(0), known, out=np.full(len(ids), np.nan), where=known > 0
        )
        cols[f"prior_july_{window}"] = f
        for r in (2, 6):
            cols[f"prior_july_{window}_smooth_{r}"] = smooth(f, r)
    for yy, mm in ((y, 4), (y, 3), (y, 1), (y - 1, 7), (y - 1, 4)):
        assert yy * 100 + mm in available
        value = monthly(yy, mm)
        for j in range(22):
            cols[f"month_{y - yy}_{mm}_{j}"] = value[:, j]
            if yy == y and mm == 4 and j in (0, 3, 4, 7, 8, 12, 13, 14, 16, 20):
                cols[f"april_local_{j}"] = smooth(value[:, j], 3)
    X = np.column_stack(list(cols.values())).astype("f4")
    assert not np.isinf(X).any()

    need(list(cols) == ordered, "R02 predictor schema changed")
    return X


SIMPLE = (15, 17, 21, 22, 23, 24, 25, 26)


def budget(r, y, n):
    if r in SIMPLE:
        return n if n <= 50 else n // 100
    if r in (4, 5):
        return n
    if r == 2 and n < 50:
        return n
    if r == 13 and y == 2025:
        return 15 * n // 100
    bp = {
        1: 2500,
        2: 400,
        3: 300,
        6: 1500,
        7: 300,
        8: 200,
        9: 200,
        10: 1000,
        11: 50,
        12: 200,
        13: 200,
        14: 200,
        16: 100,
        18: 100,
        19: 100,
        20: 100,
    }
    return n * bp[r] // 10000


def intervals(ids, names, X, policy):
    columns = {k: X[:, names.index(k)].astype(np.float64) for k in policy["features"]}
    alive = np.ones(len(ids), bool)

    for stage in policy["stages"]:
        code = np.zeros(len(ids), np.int32)
        finite = alive.copy()
        abstain = False
        for name, edges in zip(stage["features"], stage["edges"]):
            x = columns[name]
            ok = np.isfinite(x)
            values = x[ok & alive]
            if not len(values) or values.min() == values.max():
                abstain = True
                break
            finite &= ok
            # Fixed numerical boundaries; a value equal to a boundary enters the upper interval.
            code = code * (len(edges) + 1) + np.searchsorted(edges, x, side="right")
        if not abstain:
            alive &= ~(finite & np.isin(code, stage["remove_bins"]))

    return ids[alive]


def relative_rank(x):
    # Ties share the midpoint of their empirical CDF interval in the original pool.
    # Constant and unavailable fields abstain for the entire year.
    good = np.isfinite(x)
    out = np.full(len(x), -1, dtype=np.int32)
    v = np.sort(x[good])
    if len(v) > 1 and v[-1] != v[0]:
        lo = v.searchsorted(x[good], side="left")
        hi = v.searchsorted(x[good], side="right")
        out[good] = ((lo + hi) * 10000) // (2 * len(v))
    return out


def ranks(ids, names, x, policy, cap):
    data = {}
    for i, name in enumerate(names):
        family, suffix = name.split("__", 1)
        if suffix in ("raw_logit", "native_mean", "native_sd") or (
            family in MONTHLY
            and suffix
            in (
                "raw_lag00",
                "raw_lag09",
                "raw_lag21",
                "latest3_mean",
                "latest12_mean",
                "latest3_yoy",
                "latest3_minus_previous3",
            )
        ):
            data[name] = relative_rank(x[:, i])
    lat, lon, xyz = coordinates(ids)
    tree = cKDTree(xyz)
    edges = tree.query_pairs(15000.000001, output_type="ndarray")
    a, b = edges.T
    dist = (
        geo.geodesic_distance_m(lat[a], lon[a], lat[b], lon[b])
        if len(a)
        else np.empty(0)
    )
    for km in (5, 10, 15):
        ok = dist <= 1000 * km + 1e-6
        counts = np.bincount(np.r_[a[ok], b[ok]], minlength=len(ids))
        stronger = np.bincount(np.maximum(a[ok], b[ok]), minlength=len(ids))
        data[f"local_{km}km__density"] = relative_rank(counts)
        data[f"local_{km}km__stronger"] = relative_rank(stronger)

    live = np.ones(len(ids), bool)
    for stage in policy["rules"]:
        live &= ~mask_for(data, stage)
    live, km = spacing(ids, live, cap)
    return ids[live]


def mask_for(data, stage):
    parts = [(data[key] >= lo) & (data[key] < hi) for key, lo, hi in stage]
    return np.logical_and.reduce(parts)


def spacing(ids, live, cap):
    if cap == 0:
        return np.zeros(len(ids), bool), 0
    if live.sum() <= cap:
        return live, 0
    # For a new year where the filters alone exceed budget, try a deterministic
    # WGS84 spacing grid. Each radius starts from the same surviving candidates.
    indices = np.flatnonzero(live)
    lat, lon, xyz = coordinates(ids[indices])
    delta = geo.geodesic_distance_m(
        lat[:, None], lon[:, None], lat[None, :], lon[None, :]
    )
    for km in range(1, 5001):
        keep = np.ones(len(indices), bool)
        for i in range(len(keep)):
            if keep[i]:
                keep[i + 1 :] &= delta[i, i + 1 :] > 1000 * km + 1e-6
        if keep.sum() <= cap:
            out = np.zeros(len(ids), bool)
            out[indices[keep]] = True
            return out, km
    raise ValueError("Hard alert cap cannot be reached")


def quantile(values):
    values = np.asarray(values)
    known = np.isfinite(values)
    q = np.full(len(values), 0.5, dtype="f8")
    if known.any() and np.ptp(values[known]) > 0:
        q[known] = (rankdata(values[known], method="average") - 0.5) / known.sum()
    return q


def peel(g, loss, mass, cap):
    """Recompute exclusive coverage costs when the second-last owner disappears."""
    degree = g.getnnz(axis=0)
    owners = np.asarray(g.T @ np.arange(len(loss), dtype="i8")).ravel()
    only = degree == 1
    np.add.at(loss, owners[only], mass[only])
    q = [(int(v), -i) for i, v in enumerate(loss)]
    heapq.heapify(q)
    live = np.ones(len(loss), bool)
    for _ in range(len(loss) - cap):
        while True:
            cost, neg = heapq.heappop(q)
            i = -neg
            if live[i] and cost == loss[i]:
                break
        live[i] = False
        cells = g.indices[g.indptr[i] : g.indptr[i + 1]]
        degree[cells] -= 1
        owners[cells] -= i
        exclusive = cells[degree[cells] == 1]
        if len(exclusive):
            affected = owners[exclusive]
            np.add.at(loss, affected, mass[exclusive])
            for j in np.unique(affected):
                heapq.heappush(q, (int(loss[j]), -int(j)))
    return live


def model(path, X, trees):

    fitted = booster(path.parent, path.name)
    p = fitted.predict(X, num_iteration=trees, num_threads=2)
    need(np.isfinite(p).all(), "Non-finite risk")
    return np.clip(p, 0.0, 1.0)


def filter_pool(root, r, y, fr, full, logits, idx, pol, cap):
    folder = root / f"R{r:02}"
    ids = full[idx]
    if cap == 0:
        return ids[:0]
    if r in SIMPLE or r in (4, 5):
        return ids[:cap]
    src = source(fr, full, y)
    if r == 2:
        if len(ids) < 50:
            return ids
        X = region2(src, y, logits, idx, pol["ordered_features"])
        prob = model(folder / pol["risk_model"], X, pol["trees"])
        loss = np.rint(1e7 * prob[idx]).astype("i8")
        mass = pol["coverage_weight"] * np.rint(
            1e6 * np.power(prob, pol["coverage_power"])
        ).astype("i8")
        return ids[peel(graph(full, idx), loss, mass, cap)]
    names, X, area = extract(src, y, full, logits, idx)
    if r == 1:
        return intervals(ids, names, X, pol)
    if r in (3, 7, 8, 9):
        return ranks(ids, names, X, pol, cap)
    if r == 11:
        rule = pol["rule"]
        w = rule["weight"] / 100
        soil = quantile(X[:, names.index("awra_s0__raw_lag09")])
        loss = np.rint(1e6 * ((1 - w) * quantile(logits[idx]) + w * (1 - soil))).astype(
            "i8"
        )
        risk = np.clip(np.exp(logits.astype("f8") - float(np.max(logits))), 1e-12, 1.0)
        mass = rule["scale"] * np.rint(
            1e4 * (0.05 + 0.95 * risk) * area / np.mean(area)
        ).astype("i8")
        return ids[peel(graph(full, idx, rule["radius"]), loss, mass, cap)]
    X, G = risk_columns(src, y, full, logits, idx, names, X)
    return apply_scores(folder, r, full, idx, pol, cap, X, G)


def apply_scores(folder, r, full, idx, pol, cap, X, G):
    ids = full[idx]
    rule = pol["parameters"]
    need(rule["rank_blend"] == 0 and rule["confidence_ceiling"] == 1, "Risk setting")
    prob = model(folder / "exact_2025.txt", X, rule["exact_trees"])
    loss = np.rint(1e8 * prob).astype("i8")
    if rule["coverage_scale"] == 0:
        return ids[np.sort(np.argsort(-loss, kind="stable")[:cap])]
    c = model(folder / "coverage_2025.txt", G, rule["coverage_trees"])
    c[idx] = 0.5 * (prob + c[idx])
    mass = rule["coverage_scale"] * np.rint(1e6 * c ** rule["weight_power"]).astype(
        "i8"
    )
    g = graph(full, idx)
    if r in (12, 13, 14, 16, 18, 19, 20) and cap == 1:
        return ids[[int(np.argmax(loss + np.asarray(g @ mass).ravel()))]]
    if r == 20 and cap == 2:
        # Region 20 explicitly optimizes all two-alert sets in ranked order.
        neighborhoods = [
            g.indices[g.indptr[i] : g.indptr[i + 1]] for i in range(len(ids))
        ]
        best = -1
        for i, first in enumerate(neighborhoods):
            for j in range(i + 1, len(ids)):
                score = (
                    loss[i] + loss[j] + mass[np.union1d(first, neighborhoods[j])].sum()
                )
                if score > best:
                    best, pair = score, [i, j]
        return ids[pair]
    return ids[peel(g, loss, mass, cap)]


def select(r, y, ranking, master):
    root = STORE / "7"
    pol = read(root / f"R{r:02}" / "rule.json")
    idx = ranking.order[: len(ranking.candidates)]
    cap = budget(r, y, len(idx))
    if cap == 0 or r in SIMPLE or r in (4, 5) or (r == 2 and len(idx) < 50):
        return ranking.candidates[:cap]
    got = filter_pool(
        root, r, y, receipt(master, 7, y), ranking.ids, ranking.logits, idx, pol, cap
    )
    need(len(got) <= cap and len(np.unique(got)) == len(got), "July cap or membership")
    return got
