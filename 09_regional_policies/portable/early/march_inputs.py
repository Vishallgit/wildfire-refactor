"""Regional environmental inputs and recurrence features for March."""

import hashlib, json
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from selection import read


def xyz(lat, lon, geo):
    phi, lam = (np.deg2rad(lat), np.deg2rad(lon))
    e2 = geo.WGS84_F * (2 - geo.WGS84_F)
    rm = geo.WGS84_A / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    return np.column_stack(
        (
            rm * np.cos(phi) * np.cos(lam),
            rm * np.cos(phi) * np.sin(lam),
            rm * (1 - e2) * np.sin(phi),
        )
    )


def neighborhoods(alert_ids, target_ids, radius, geo):
    al, ao = coords(alert_ids)
    tl, to = coords(target_ids)
    tree = cKDTree(xyz(tl, to, geo))
    centres = xyz(al, ao, geo)
    offsets = [0]
    indices, distances = ([], [])
    for start in range(0, len(alert_ids), 512):
        groups = tree.query_ball_point(
            centres[start : start + 512], radius * 1000 + 1e-06, return_sorted=True
        )
        sizes = np.array([len(g) for g in groups])
        src = np.repeat(np.arange(start, start + len(groups)), sizes)
        dst = np.concatenate(groups).astype(np.int32)
        dist = (
            geo.geodesic_distance_m(al[src], ao[src], tl[dst], to[dst])
            if len(src)
            else np.empty(0)
        )
        good = dist <= radius * 1000 + 1e-06
        counts = np.bincount(src[good] - start, minlength=len(groups))
        offsets.extend((offsets[-1] + np.cumsum(counts)).tolist())
        indices.append(dst[good])
        distances.append(dist[good])
    return csr_matrix(
        (np.concatenate(distances), np.concatenate(indices), np.array(offsets)),
        shape=(len(alert_ids), len(target_ids)),
    )


def within(graph, km):
    out = graph.copy()
    out.data = (out.data <= km * 1000 + 1e-06).astype(np.int32)
    out.eliminate_zeros()
    return out


def coords(ids):
    return (-44 + (ids // 2250 * 4 + 1.5) * 0.005, 110 + (ids % 2250 * 4 + 1.5) * 0.005)


@lru_cache(maxsize=512)
def checked_extra_hash(path, size, modified, changed):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 << 20), b""):
            checksum.update(chunk)
    stat = path.stat()
    assert (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) == (
        size,
        modified,
        changed,
    )
    return checksum.hexdigest()


def extra_member(root, record):
    path = Path(record["path"])
    path = path if path.is_absolute() else root / path
    stat = path.stat()
    assert stat.st_size == record["bytes"]
    assert (
        checked_extra_hash(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        == record["sha256"]
    )
    return path


def extra_context(panel):
    source = panel["freeze"]["source_identity"]
    root = Path(source["path"]).parent
    manifest = json.loads(extra_member(root, source).read_bytes())
    assert manifest["region_sha256"] == panel["freeze"]["region_sha256"]
    runtime = json.loads(extra_member(root, manifest["runtime_receipt"]).read_bytes())
    return (root, manifest, runtime)


def extra_percentile(values):
    known = np.isfinite(values)
    result = np.full(len(values), 0.5)
    if np.any(known):
        result[known] = (rankdata(values[known], method="average") - 0.5) / known.sum()
    return result


def extra_environment(panel, root, manifest, runtime):
    year, pool = (panel["year"], panel["pool"])
    index = {record["path"]: record for record in runtime["files"]}
    config = json.loads(extra_member(root, manifest["config"]).read_bytes())

    def array(key):
        return np.load(
            extra_member(root, index["RUNTIME_MMAP/" + key + ".npy"]),
            allow_pickle=False,
            mmap_mode="r",
        )

    assert np.array_equal(panel["ids"], array("global_block_ids"))
    native_area = array("area_km2")[pool].astype(float)
    values = array(f"values_{year - 1}")
    validity = array(f"validity_{year - 1}")
    months = runtime["year_months"][str(year - 1)]
    signals = {}
    for field in ("tmax", "precipitation", "awra_s0", "kndvi", "cape_dmax"):
        j = config["monthly_fields"].index(field)
        series = []
        for month in (7, 8, 9, 10, 11, 12):
            ti = months.index(100 * (year - 1) + month)
            x = values[pool, ti, :, j].astype(float)
            good = (validity[pool, ti, :] >> j & 1).astype(bool) & np.isfinite(x)
            weights = np.where(good, native_area, 0.0)
            series.append(
                np.divide(
                    (weights * np.where(good, x, 0.0)).sum(1),
                    weights.sum(1),
                    out=np.full(len(pool), np.nan),
                    where=weights.sum(1) > 0,
                )
            )
        signals[field] = np.array(series)
    hot = extra_percentile(signals["tmax"][3:].mean(0))
    dry = extra_percentile(-signals["precipitation"][3:].mean(0))
    soil = extra_percentile(-signals["awra_s0"][3:].mean(0))
    fuel = extra_percentile(signals["kndvi"][:3].mean(0))
    decline = extra_percentile(
        signals["kndvi"][:3].mean(0) - signals["kndvi"][3:].mean(0)
    )
    cape = extra_percentile(signals["cape_dmax"][3:].mean(0))
    panel["signals"] = {
        f"{field}_{month}": val
        for field, series in signals.items()
        for month, val in enumerate(series, 7)
    }
    return {
        "warm_dry": (hot + dry + soil) / 3,
        "antecedent_fuel_then_dry": (fuel + decline + soil) / 3,
        "dry_lightning_potential": (cape + dry + soil) / 3,
    }


def load_source_history(p):
    root, manifest, runtime = extra_context(p)
    ids = p["ids"]
    records = []
    source_hashes = {}
    latest = (p["year"] - 1) * 100 + 12
    for entry in runtime["target_files"]:
        rel = Path(entry["path"])
        if rel.parent.as_posix() != "HISTORICAL_TARGET_STORE/monthly":
            continue
        stamp = int(rel.stem)
        if not 200403 <= stamp <= latest:
            continue
        with np.load(extra_member(root, entry), allow_pickle=False) as arr:
            flags = arr["strict_label"]
            assert flags.shape == ids.shape and np.isin(flags, [-1, 0, 1]).all()
            if "global_block_ids" in arr:
                assert np.array_equal(arr["global_block_ids"], ids)
        records.append((stamp, flags))
        source_hashes[stamp] = entry["sha256"]
    assert records
    return (sorted(records, key=lambda item: item[0]), source_hashes)


def feature_orders(panel):
    records, source_hashes = load_source_history(panel)
    assert (
        records
        and max((stamp for stamp, _ in records)) <= (panel["year"] - 1) * 100 + 12
    )
    assert not any((stamp == panel["year"] * 100 + 3 for stamp, _ in records))
    n = len(panel["ids"])
    signals = {name: np.zeros((2, n), dtype=float) for name in SEASONS}
    for stamp, label in records:
        year, month = divmod(stamp, 100)
        age = panel["year"] - year
        recent = 2 ** (-(age - 1) / 3)
        flags = np.stack((label == 1, label >= 0)).astype(float)
        if month == 3:
            signals["march_all"] += flags
            signals["march_recent"] += flags * recent
        if month in (2, 3, 4):
            signals["feb_mar_apr_recent"] += flags * recent
        if month in (12, 1, 2, 3, 4):
            signals["wet_recent"] += flags * recent
    pool = panel["pool"]
    spatial = 1 - (np.arange(len(pool)) + 0.5) / len(pool)
    row, column = np.divmod(panel["ids"], 2250)
    row, column = (row - row.min(), column - column.min())
    valid = np.zeros((row.max() + 1, column.max() + 1), dtype=float)
    valid[row, column] = 1
    sequences = {}
    for season, raw_counts in signals.items():
        global_rate = float(raw_counts[0].sum() / raw_counts[1].sum())
        lattice = np.zeros((2, *valid.shape))
        lattice[:, row, column] = raw_counts
        for sigma in SIGMAS:
            counts = gaussian_filter(lattice, (0, sigma, sigma), mode="constant")[
                :, row[pool], column[pool]
            ]
            support = gaussian_filter(valid, sigma, mode="constant")[
                row[pool], column[pool]
            ]
            positive = np.divide(
                counts[0], support, out=np.zeros(len(pool)), where=support > 0
            )
            known = np.divide(
                counts[1], support, out=np.zeros(len(pool)), where=support > 0
            )
            for prior_months in SHRINKAGE:
                posterior = np.divide(
                    positive + prior_months * global_rate,
                    known + prior_months,
                    out=np.full(len(pool), global_rate),
                    where=known + prior_months > 0,
                )
                historical = extra_percentile(posterior)
                for spatial_percent in RANK_PERCENT:
                    score = (
                        100 - spatial_percent
                    ) * historical + spatial_percent * spatial

                    name = f"{season}_sigma{sigma}_prior{prior_months}_spatial{spatial_percent}"
                    if name in HYBRID_RISKS:
                        sequences[name] = score
    assert len(sequences) == len(HYBRID_RISKS)
    return (
        sequences,
        {
            "history_sha256": source_hashes,
            "latest_eligible_month": max(source_hashes),
            "cutoff": (panel["year"] - 1) * 100 + 12,
            "recent_half_life_years": 3,
        },
    )


SEASONS = ("march_all", "march_recent", "feb_mar_apr_recent", "wet_recent")
SIGMAS = (1, 3)
SHRINKAGE = (10,)
RANK_PERCENT = (0,)
HYBRID_RISKS = tuple(
    (f"{s}_sigma{v}_prior10_spatial0" for s in SEASONS for v in SIGMAS)
)


def stage_inputs(p):
    pool = p["pool"]
    root, manifest, runtime = extra_context(p)
    config = read(extra_member(root, manifest["config"]))
    records = {r["path"]: r for r in runtime["files"]}

    def mmap(key):
        return np.load(
            extra_member(root, records["RUNTIME_MMAP/" + key + ".npy"]),
            mmap_mode="r",
            allow_pickle=False,
        )

    assert np.array_equal(mmap("global_block_ids"), p["ids"])
    prev = p["year"] - 1
    months = runtime["year_months"][str(prev)]
    assert max(months) <= 100 * prev + 12
    values = mmap(f"values_{prev}")
    validity = mmap(f"validity_{prev}")
    area = mmap("area_km2")[pool].astype(float)
    fields = config["monthly_fields"]
    data = {}
    for field in (
        "precipitation",
        "tmax",
        "awra_s0",
        "awra_ss",
        "kndvi",
        "awra_etot",
        "cape_dmax",
        "tsf",
        "time_since_peak",
        "vp3pm",
        "era5_u10",
    ):
        if field not in fields:
            continue
        col = fields.index(field)
        series = []
        for month in (7, 8, 9, 10, 11, 12):
            ti = months.index(prev * 100 + month)
            x = values[pool, ti, :, col].astype(float)
            valid = (
                (validity[pool, ti, :] >> col & 1 != 0) & np.isfinite(x) & (area > 0)
            )
            weights = np.where(valid, area, 0.0)
            w = weights.sum(1)
            series.append(
                np.divide(
                    (np.where(valid, x, 0.0) * weights).sum(1),
                    w,
                    out=np.full(len(w), np.nan),
                    where=w > 0,
                )
            )
        series = np.array(series)
        data[field] = series[3:].mean(0)
        if field in ("kndvi", "awra_s0", "precipitation", "tsf"):
            data[field + "_change"] = series[3:].mean(0) - series[:3].mean(0)
    risks, _ = feature_orders(p)
    data["march_history"] = risks["march_recent_sigma1_prior10_spatial0"]
    data["season_history"] = risks["feb_mar_apr_recent_sigma3_prior10_spatial0"]
    data["spatial"] = p["raw"][pool]
    return data


def extended_inputs(p):
    pool = p["pool"]
    root, manifest, runtime = extra_context(p)
    config = read(extra_member(root, manifest["config"]))
    records = {r["path"]: r for r in runtime["files"]}

    def mmap(key):
        return np.load(
            extra_member(root, records["RUNTIME_MMAP/" + key + ".npy"]),
            mmap_mode="r",
            allow_pickle=False,
        )

    assert np.array_equal(mmap("global_block_ids"), p["ids"])
    prev = p["year"] - 1
    months = runtime["year_months"][str(prev)]
    assert max(months) <= 100 * prev + 12
    values = mmap(f"values_{prev}")
    validity = mmap(f"validity_{prev}")
    area = mmap("area_km2")[pool].astype(float)
    fields = config["monthly_fields"]
    data = {}
    for field in (
        "precipitation",
        "tmax",
        "awra_s0",
        "awra_ss",
        "kndvi",
        "awra_etot",
        "cape_dmax",
        "tsf",
        "time_since_peak",
        "vp3pm",
        "era5_u10",
    ):
        if field not in fields:
            continue
        col = fields.index(field)
        series = []
        for month in (7, 8, 9, 10, 11, 12):
            ti = months.index(prev * 100 + month)
            x = values[pool, ti, :, col].astype(float)
            valid = (
                (validity[pool, ti, :] >> col & 1 != 0) & np.isfinite(x) & (area > 0)
            )
            weights = np.where(valid, area, 0.0)
            w = weights.sum(1)
            series.append(
                np.divide(
                    (np.where(valid, x, 0.0) * weights).sum(1),
                    w,
                    out=np.full(len(w), np.nan),
                    where=w > 0,
                )
            )
        series = np.array(series)
        data[field] = series[3:].mean(0)
        data[field + "_jul_sep"] = series[:3].mean(0)
        data[field + "_december"] = series[5]
        data[field + "_dec_minus_oct"] = series[5] - series[3]
        if field in ("kndvi", "awra_s0", "precipitation", "tsf"):
            data[field + "_change"] = series[3:].mean(0) - series[:3].mean(0)
    risks, _ = feature_orders(p)
    data["march_history"] = risks["march_recent_sigma1_prior10_spatial0"]
    data["season_history"] = risks["feb_mar_apr_recent_sigma3_prior10_spatial0"]
    data["spatial"] = p["raw"][pool]
    return data


def feature_context(p):
    root, man, rt = extra_context(p)
    files = {r["path"]: r for r in rt["files"]}

    def arr(name):
        return np.load(
            extra_member(root, files["RUNTIME_MMAP/" + name + ".npy"]), mmap_mode="r"
        )

    ids = arr("global_block_ids")
    assert np.array_equal(ids, p["ids"])
    area = arr("area_km2")
    config = read(extra_member(root, man["config"]))
    fieldnames = config["monthly_fields"]
    fields = [
        fieldnames.index(x)
        for x in (
            "precipitation",
            "tmax",
            "awra_s0",
            "awra_ss",
            "kndvi",
            "awra_etot",
            "cape_dmax",
            "tsf",
            "time_since_peak",
            "vp3pm",
            "era5_u10",
        )
        if x in fieldnames
    ]
    history = dict(load_source_history(p)[0])
    rows, cols = np.divmod(ids, 2250)
    rows = rows - rows.min()
    cols = cols - cols.min()

    def weather(y, index):
        prev = y - 1
        months = rt["year_months"][str(prev)]
        times = [months.index(prev * 100 + m) for m in (7, 8, 9, 10, 11, 12)]
        assert all((months[t] <= (y - 1) * 100 + 12 for t in times))
        vv = arr("values_" + str(prev))
        mask = arr("validity_" + str(prev))
        out = np.empty((len(index), 3 * len(fields)))
        order = np.argsort(index, kind="stable")
        for start in range(0, len(index), 256):
            batch = order[start : start + 256]
            ix = index[batch]
            val = vv[ix][:, times]
            valid = mask[ix][:, times]
            ar = area[ix, None, :]
            for j, k in enumerate(fields):
                x = val[:, :, :, k].astype(float)
                ok = (valid >> k & 1 != 0) & np.isfinite(x) & (ar > 0)
                w = np.where(ok, ar, 0.0)
                sw = w.sum(2)
                s = np.divide(
                    (np.where(ok, x, 0.0) * w).sum(2),
                    sw,
                    out=np.full(sw.shape, np.nan),
                    where=sw > 0,
                )
                last = s[:, 3:].mean(1)
                first = s[:, :3].mean(1)
                out[batch, 3 * j : 3 * j + 3] = np.stack(
                    (last, last - first, s[:, 5] - s[:, 3]), 1
                )
        return out

    def histcols(y, idx):
        eligible = {
            stamp: flags
            for stamp, flags in history.items()
            if stamp <= (y - 1) * 100 + 12
        }
        cols2 = []
        for season in [(3,), (1, 2, 3, 4, 12), tuple(range(1, 13))]:
            relevant = [(k, v) for k, v in eligible.items() if k % 100 in season]
            pos = np.zeros(len(ids))
            seen = np.zeros(len(ids))
            for k, flags in relevant:
                w = 2 ** ((k // 100 - y + 1) / 5)
                pos += w * (flags == 1)
                seen += w * (flags >= 0)
            for scale in (0.0, 2.0, 8.0):
                if scale:
                    lattice = np.zeros((2, rows.max() + 1, cols.max() + 1))
                    lattice[:, rows, cols] = np.stack([pos, seen])
                    a, b = gaussian_filter(lattice, (0, scale, scale), mode="constant")[
                        :, rows[idx], cols[idx]
                    ]
                else:
                    a, b = (pos[idx], seen[idx])
                cols2.append((a + 0.01) / (b + 1))
        return np.column_stack([rows[idx], cols[idx], *cols2])

    def xyear(y, idx):
        return np.column_stack([weather(y, idx), histcols(y, idx)])

    return (rt, history, xyear)


def reference_scores(panel):
    from sklearn.ensemble import HistGradientBoostingClassifier

    rt, history, xyear = feature_context(dict(panel, year=2021))
    X = []
    Y = []
    W = []
    donors = []
    for y in range(2008, 2021):
        if 100 * y + 3 not in history or str(y - 1) not in rt["year_months"]:
            continue
        label = history[100 * y + 3]
        pos = np.flatnonzero(label == 1)
        neg = np.flatnonzero(label == 0)
        if not len(pos) or not len(neg):
            continue
        rng = np.random.default_rng(47 + y)
        pos = np.sort(rng.choice(pos, min(2500, len(pos)), replace=False))
        neg = np.sort(rng.choice(neg, min(4500, len(neg)), replace=False))
        ix = np.r_[pos, neg]
        X.append(xyear(y, ix))
        Y.append(label[ix])
        W.append(
            np.r_[np.full(len(pos), 1 / len(pos)), np.full(len(neg), 1 / len(neg))]
        )
        donors.append(y)
    assert len(donors) >= 6 and max(donors) < 2021
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    W = np.concatenate(W)
    mid = np.array(
        [np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in X.T]
    )
    X = np.where(np.isfinite(X), X, mid)
    fitted = []
    for leaves, reg in ((5, 4.0), (15, 8.0)):
        model = HistGradientBoostingClassifier(
            max_iter=80,
            max_leaf_nodes=leaves,
            learning_rate=0.06,
            l2_regularization=reg,
            min_samples_leaf=24,
            early_stopping=False,
            random_state=47,
        )
        model.fit(X, Y, sample_weight=W * len(W) / W.sum())
        fitted.append(model)
    rng = np.random.default_rng(701)
    cuts = np.nanquantile(X, [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875], axis=0)

    def bins(A):
        return np.column_stack(
            [
                np.searchsorted(cuts[:, j], A[:, j], side="left")
                for j in range(A.shape[1])
            ]
        )

    B = bins(X)
    ferns = []
    for _ in range(161):
        c = rng.choice(X.shape[1], 3, replace=False)
        key = (B[:, c[0]] * 8 + B[:, c[1]]) * 8 + B[:, c[2]]
        a = np.bincount(key[Y == 1], W[Y == 1], minlength=512)
        b = np.bincount(key[Y == 0], W[Y == 0], minlength=512)
        ferns.append((c, np.log((a + 0.012) / (b + 0.012))))
    return (mid, cuts, ferns, fitted)


def prior_scores(panel):
    mid, cuts, ferns, fitted = reference_scores(panel)
    _, _, xyear = feature_context(panel)
    y, pool = (panel["year"], panel["pool"])
    A = xyear(y, pool)
    A = np.where(np.isfinite(A), A, mid)
    Q = np.column_stack(
        [np.searchsorted(cuts[:, j], A[:, j], side="left") for j in range(A.shape[1])]
    )
    bayes = np.mean(
        [ratio[(Q[:, c[0]] * 8 + Q[:, c[1]]) * 8 + Q[:, c[2]]] for c, ratio in ferns], 0
    )
    layers = [bayes] + [m.predict_proba(A)[:, 1] for m in fitted]
    return np.asarray(layers, np.float32)
