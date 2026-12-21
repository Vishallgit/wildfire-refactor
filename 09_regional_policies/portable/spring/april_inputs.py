"""Rebuild issue-time policy inputs using only approved predictors and earlier seasons."""

import re
import warnings
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from scipy.special import expit, ndtri
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier

from .archive import check, need, read
from .recurrence import historical_risk


def rank_z(score):
    return ndtri(
        np.clip((rankdata(score, method="average") - 0.5) / len(score), 0.0005, 0.9995)
    )


def historical_features(history, c5, c12, forecast_z):
    known = history >= 0
    fires = history == 1
    rate = fires.sum() / max(1, known.sum())
    age = np.arange(len(history) - 1, -1, -1)
    out = {}
    for name, duration in (("long", np.inf), ("recent", 4)):
        weight = np.exp2(-age / duration)
        burned = weight @ fires
        valid = weight @ known
        local = (burned + 3 * rate) / (valid + 3)
        local5 = (c5 @ burned + 3 * rate) / (c5 @ valid + 3)
        local12 = (c12 @ burned + 3 * rate) / (c12 @ valid + 3)
        out[name] = rank_z(0.55 * local + 0.30 * local5 + 0.15 * local12)
    # Match the current forecast to historical positive patterns. Each past
    # April contributes a mean forecast-rank score over its observed fires.
    match = (fires @ forecast_z) / np.maximum(1, fires.sum(axis=1))
    match[fires.sum(axis=1) == 0] = -np.inf
    chosen = np.argsort(-match, kind="stable")[:3]
    burned, valid = fires[chosen].sum(axis=0), known[chosen].sum(axis=0)
    p5 = (c5 @ burned + 3 * rate) / (c5 @ valid + 3)
    p12 = (c12 @ burned + 3 * rate) / (c12 @ valid + 3)
    out["analog"] = rank_z(
        0.40 * (burned + 3 * rate) / (valid + 3) + 0.40 * p5 + 0.20 * p12
    )
    out["history"] = rank_z(
        0.5 * out["long"] + 0.3 * out["recent"] + 0.2 * out["analog"]
    )
    return out, (2004 + chosen).tolist()


def ranks(v):
    ok = np.isfinite(v)
    r = np.full(len(v), 0.5)
    if ok.any():
        r[ok] = (rankdata(v[ok]) - 0.5) / ok.sum()
    return r


def within(graph, maxbin):
    result = graph.copy()
    result.data = result.data <= maxbin
    result.eliminate_zeros()
    return result


def open_archive(fr):
    rec = fr["source_identity"]
    mp = check(Path(rec["path"]), rec)
    master = mp.parent
    mf = read(mp)
    rr = mf["runtime_receipt"]
    rt = read(check(master / rr["path"], rr))
    rows = {
        v["path"]: v
        for v in [*rt["files"], *rt["target_files"], *mf["authoritative_files"]]
    }

    @lru_cache(maxsize=None)
    def path(key):
        return check(master / key, rows[key])

    return path


def builders(fr, ids):
    path = open_archive(fr)
    end = fr["year"]
    area16 = np.load(path("RUNTIME_MMAP/area_km2.npy"))
    member = np.load(path("RUNTIME_MMAP/member_mask.npy"))
    need(
        np.array_equal(np.load(path("RUNTIME_MMAP/global_block_ids.npy")), ids),
        "Native policy row identity",
    )
    with h5py.File(path("DELIVERED_FEATURE_PARTITIONS/iwashashi/static.h5")) as f:
        codes = f["values"][0]
        valid = f["valid"][0].astype(bool) & member.astype(bool)
    terrain = np.full(len(ids), np.nan)
    best = np.zeros(len(ids))
    for code in np.unique(codes[valid]):
        share = np.where(valid & (codes == code), area16, 0).sum(
            axis=1, dtype=np.float64
        )
        mask = share > best
        best[mask] = share[mask]
        terrain[mask] = code

    @lru_cache(maxsize=None)
    def labels(month):
        need(month <= end * 100 + 1, "Post-issue policy history")
        with np.load(path(f"HISTORICAL_TARGET_STORE/monthly/{month}.npz")) as f:
            row = f["strict_label"]
        need(
            row.shape == ids.shape and np.isin(row, (-1, 0, 1)).all(),
            "Historical labels",
        )
        return row

    def monthly(field, y, months):
        need(
            all(y * 100 + m <= end * 100 + 1 for m in months),
            "Post-issue monthly predictor",
        )
        with h5py.File(path(f"DELIVERED_FEATURE_PARTITIONS/{field}/{y}.h5")) as f:
            stamps = [int(v) for v in re.findall(r"\d{6}", str(f.attrs["months"]))]
            out = []
            for month in months:
                i = stamps.index(y * 100 + month)
                v = f["values"][i]
                ok = f["valid"][i].astype(bool) & np.isfinite(v) & (area16 > 0)
                w = np.where(ok, area16, 0.0)
                den = w.sum(axis=1)
                out.append(
                    np.divide(
                        np.where(ok, w * v, 0.0).sum(axis=1),
                        den,
                        out=np.full(len(ids), np.nan),
                        where=den > 0,
                    )
                )
        return np.stack(out)

    return labels, monthly, terrain


def climate3(fr, ids):
    _, monthly, _ = builders(fr, ids)
    end = fr["year"]
    out = {}
    for field in ("precipitation", "kndvi", "awra_sd"):
        previous = np.stack([monthly(field, y, [1])[0] for y in range(2008, end)])
        val = monthly(field, end, [1])[0]
        ok = np.isfinite(previous)
        count = ok.sum(axis=0)
        average = np.divide(
            np.where(ok, previous, 0).sum(axis=0),
            count,
            out=np.full(len(val), np.nan),
            where=count > 0,
        )
        var = np.divide(
            np.where(ok, (previous - average) ** 2, 0).sum(axis=0),
            count,
            out=np.full(len(val), np.nan),
            where=count > 0,
        )
        z = np.divide(
            val - average,
            np.sqrt(var),
            out=np.full(len(val), np.nan),
            where=(var > 0) & (count >= 5),
        )
        out[field] = (ranks(val), ranks(z))
    return out


def generate(fr, ids, ix, raw, graph):
    end = fr["year"]
    r = fr["region_id"]
    labels, monthly, terrain = builders(fr, ids)
    c5 = within(graph, 3)
    c12 = within(graph, 6)
    z = rank_z(raw)
    past = np.stack([labels(t * 100 + 4) for t in range(2004, end)])
    hist, _ = historical_features(past, c5, c12, z)
    hazard = rank_z(historical_risk(past, c5, c12))
    hx = 0.5 * hist["history"] + 0.5 * hazard
    if r == 1:
        sm = rank_z((c5 @ expit(0.75 * z + 0.25 * hx)) / c5.getnnz(axis=1))
        return dict(
            forecast=z[ix], history=hx[ix], recurrence=hazard[ix], smooth5=sm[ix]
        )
    training = []
    for y in range(2008, end + 1):
        past = np.stack([labels(t * 100 + 4) for t in range(2004, y)])
        fire = past == 1
        known = past >= 0
        prior = (fire.sum() + 0.5) / (known.sum() + 1)
        cols = [ids // 2250, ids % 2250, terrain]
        for subset in (slice(None), slice(-3, None), slice(-1, None)):
            pos = fire[subset].sum(axis=0)
            obs = known[subset].sum(axis=0)
            cols.extend(
                [
                    (pos + 3 * prior) / (obs + 3),
                    (c5 @ pos + 5 * prior) / (c5 @ obs + 5),
                    (c12 @ pos + 8 * prior) / (c12 @ obs + 8),
                ]
            )
        for months in (
            [(y - 1) * 100 + m for m in (1, 2, 3)],
            [(y - 2) * 100 + m for m in (10, 11, 12)],
            [(y - 2) * 100 + m for m in (5, 6, 7, 8, 9)],
        ):
            h = np.stack([labels(m) for m in months])
            p = (h == 1).sum(axis=0)
            k = (h >= 0).sum(axis=0)
            cols.extend(
                [
                    np.divide(p, k, out=np.full(len(ids), np.nan), where=k > 0),
                    (c5 @ p + 3 * prior) / (c5 @ k + 3),
                    (c12 @ p + 6 * prior) / (c12 @ k + 6),
                ]
            )
        for fld in ("precipitation", "kndvi", "awra_sd", "tsf"):
            v = monthly(fld, y, [1])[0]
            cols.append(v)
        X = np.column_stack(cols).astype(np.float32)
        if y < end:
            obs = labels(y * 100 + 4)
            ix_train = np.flatnonzero(obs >= 0)
            rng = np.random.default_rng(1500 + y)
            ix_train = rng.choice(
                ix_train, size=min(19000, len(ix_train)), replace=False
            )
            training.append((y, X[ix_train], obs[ix_train]))

    learn_x = np.concatenate([q[1] for q in training])
    learn_y = np.concatenate([q[2] for q in training])
    assert max(q[0] for q in training) < y
    booster = HistGradientBoostingClassifier(
        max_iter=130,
        learning_rate=0.065,
        max_leaf_nodes=35,
        min_samples_leaf=100,
        l2_regularization=8,
        early_stopping=False,
        random_state=184,
    )
    booster.fit(learn_x, learn_y)
    b = rank_z(booster.decision_function(X))
    sm = rank_z((c5 @ expit(0.8 * z + 0.2 * b)) / c5.getnnz(axis=1))
    values = np.column_stack(
        (z[ix], hx[ix], b[ix], sm[ix], hazard[ix], hist["analog"][ix], X[ix, -4:])
    )
    if r <= 4:
        return values[:, :6]
    FIELDS = ("precipitation", "awra_sd", "kndvi", "tmax")
    layer = within(graph, 5)
    april = lambda y: labels(y * 100 + 4)
    history = []
    old_targets = []
    training = []
    model = None
    for y in range(2005, end + 1):
        current = []
        for field in FIELDS:
            recent = monthly(field, y, [1])[0]
            previous = monthly(field, y - 1, [11, 12]).mean(axis=0)
            current.extend([recent, recent - previous])
        climate = np.stack(current, axis=1).astype(np.float32)
        old_targets.append(april(y - 1))
        past = np.stack(old_targets)
        known = past >= 0
        positive = past == 1
        decay = np.power(0.82, np.arange(len(past) - 1, -1, -1))[:, None]
        recurrence = (0.25 + (positive * decay).sum(axis=0)) / (
            2 + (known * decay).sum(axis=0)
        )
        gap = np.where(positive, np.arange(len(past))[:, None], -1).max(axis=0)
        gap = np.where(known.any(axis=0), len(past) - 1 - gap, np.nan)
        if len(history) >= 4:
            donors = np.stack(history)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sigma = np.nanstd(donors, axis=0)
            valid = np.isfinite(donors) & np.isfinite(climate) & (sigma > 1e-8)
            delta = np.divide(
                donors - climate, sigma, out=np.zeros_like(donors), where=valid
            )
            num = valid.sum(axis=2)
            dist = np.divide(
                (delta * delta).sum(axis=2),
                num,
                out=np.full(num.shape, np.inf),
                where=num >= 4,
            )
            past_donor = past[1:]  # starts with April 2005, aligned to climate history
            dist = np.where(past_donor >= 0, dist, np.inf)
            nearest = np.argsort(dist, axis=0, kind="stable")[:4]
            dd = np.take_along_axis(dist, nearest, axis=0)
            w = np.where(np.isfinite(dd), 1 / (1 + dd) ** 2, 0.0)
            obs = np.take_along_axis(past_donor, nearest, axis=0) == 1
            support = w.sum(axis=0)
            signal = (w * obs).sum(axis=0)
            analog = (signal + recurrence) / (1 + support)
            footprint = (layer @ signal + recurrence) / (1 + layer @ support)
            X = np.column_stack(
                (
                    climate,
                    recurrence,
                    gap,
                    analog,
                    footprint,
                    terrain,
                    ids // 2250,
                    ids % 2250,
                )
            ).astype(np.float32)
            if y < 2021:
                # Fit only on donor Aprils through 2020; reuse the fixed model for every evaluated year.
                target = april(y)
                rng = np.random.default_rng(763 + y)
                sample = np.flatnonzero(target >= 0)
                sample = rng.choice(sample, min(22000, len(sample)), replace=False)
                training.append((X[sample], target[sample]))
            else:
                if model is None:
                    model = HistGradientBoostingClassifier(
                        max_iter=120,
                        max_leaf_nodes=23,
                        min_samples_leaf=100,
                        learning_rate=0.07,
                        l2_regularization=7,
                        early_stopping=False,
                        random_state=351,
                    )
                    model.fit(
                        np.concatenate([a for a, b in training]),
                        np.concatenate([b for a, b in training]),
                    )
                if y != end:
                    history.append(climate)
                    continue
                extra = np.column_stack(
                    (
                        climate[:, 1::2],
                        climate[:, 6],
                        recurrence,
                        gap,
                        analog,
                        footprint,
                        model.decision_function(X),
                        terrain,
                    )
                )
                return np.column_stack((values, extra[ix]))
        history.append(climate)
