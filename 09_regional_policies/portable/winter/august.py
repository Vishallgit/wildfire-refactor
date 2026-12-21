"""Apply the final August policies and rebuild local distance matrices."""

import json
from pathlib import Path

import geodesic as geo
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit

from .common import STORE, booster, check, need, read, receipt


class Source:
    def __init__(self, fr, ids, y):
        self.y = y
        key = fr["source_identity"]
        p = check(Path(key["path"]), key)
        mf = read(p)
        self.base = p.parent
        rr = mf["runtime_receipt"]
        runtime = read(check(self.base / rr["path"], rr))
        self.refs = {x["path"]: x for x in mf["authoritative_files"] + runtime["files"]}
        self.n = len(ids)
        need(
            mf["region_sha256"] == fr["region_sha256"] == runtime["region_sha256"],
            "Foreign geography",
        )
        need(np.array_equal(ids, self.arr("global_block_ids")), "Block order")

    def source(self, k):
        return check(self.base / k, self.refs[k])

    def arr(self, k):
        return np.load(self.source("RUNTIME_MMAP/" + k + ".npy"), allow_pickle=False)

    def hist(self):
        data = []
        for past in range(2004, self.y):
            with np.load(
                self.source(f"HISTORICAL_TARGET_STORE/monthly/{past}08.npz"),
                allow_pickle=False,
            ) as z:
                data.append(z["strict_label"])
        return np.stack(data)

    def members(self):
        m = self.arr("member_mask").astype(bool)
        return m, np.where(m, self.arr("area_km2"), 0.0)

    def fields(self, scores, rank, first=False):
        import h5py

        y = self.y
        mem, weight = self.members()

        def average(v, valid):
            w = np.where(mem & valid, weight, 0.0)
            den = w.sum(axis=1, dtype=np.float64)
            return np.divide(
                (np.where(w > 0, v, 0.0) * w).sum(axis=1, dtype=np.float64),
                den,
                out=np.full(self.n, np.nan),
                where=den > 0,
            )

        fields = {}
        for name in (
            ("slope",)
            if first
            else ("elevation", "slope", "distance_major_roads", "vegetation")
        ):
            with h5py.File(
                self.source(f"DELIVERED_FEATURE_PARTITIONS/{name}/static.h5")
            ) as h:
                v = h["values"][0]
                valid = h["valid"][0].astype(bool) & mem
            if name == "vegetation":
                mass = np.zeros(self.n)
                mode = np.full(self.n, np.nan)
                for cat in np.unique(v[valid]):
                    amount = np.where(valid & (v == cat), weight, 0.0).sum(axis=1)
                    mode[amount > mass] = cat
                    mass = np.maximum(mass, amount)
                fields[name] = mode
            else:
                fields[name] = average(v, valid)
        fields["logit"] = scores
        frac = np.empty(self.n, dtype=np.float32)
        frac[rank] = np.arange(self.n) / self.n
        fields["rank_fraction"] = frac
        for name in (
            ("tsf", "kndvi", "awra_s0")
            if first
            else (
                "tsf",
                "kndvi",
                "precipitation",
                "awra_s0",
                "awra_sd",
                "tmax",
                "pulse_magnitude",
            )
        ):
            with h5py.File(
                self.source(f"DELIVERED_FEATURE_PARTITIONS/{name}/{y}.h5")
            ) as h:
                need(
                    json.loads(h.attrs["months"])[:5]
                    == list(range(100 * y + 1, 100 * y + 6)),
                    name,
                )
                monthly = np.stack(
                    [
                        average(h["values"][i], h["valid"][i].astype(bool))
                        for i in (range(5) if first else (0, 2, 4))
                    ]
                )
            fields[name + "_may"] = monthly[-1]
            if first:
                n = np.isfinite(monthly).sum(axis=0)
                fields[name + "_change"] = monthly[-1] - np.divide(
                    np.nansum(monthly, axis=0),
                    n,
                    out=np.full(self.n, np.nan),
                    where=n > 0,
                )
            else:
                fields[name + "_march"] = monthly[1]
                fields[name + "_may_jan_change"] = monthly[2] - monthly[0]
        hist = self.hist()
        positive = (hist == 1).sum(0)
        known = (hist >= 0).sum(0)
        if first:
            fields.update(
                score=scores,
                known=known,
                support=known / (y - 2004),
                prior_smoothed=(positive + 0.5) / (known + 1.0),
            )
            return fields
        recent = (hist[-5:] == 1).sum(0)
        recent_known = (hist[-5:] >= 0).sum(0)
        fields["frequency"] = ratio(positive, known)
        fields["observed_fraction"] = known / (y - 2004)
        fields["five_year_frequency"] = ratio(recent, recent_known)
        fields["years_since_known_fire"] = last_fire(hist)
        return matrix(fields)

    def spatial(self, score, order, G):
        fraction = np.empty(self.n)
        fraction[order] = np.arange(self.n) / self.n
        f = dict(frozen_logit=score, rank_fraction=fraction)
        for k in (5, 10, 15):
            nb = within(G, k)
            count = nb.getnnz(axis=1)
            avg = (nb @ score) / count
            if k == 10:
                near = nb
            f[f"prominence_{k}"] = score - avg
            f[f"spread_{k}"] = np.sqrt(
                np.maximum(0, (nb @ (score * score)) / count - avg**2)
            )
            f[f"high_score_density_{k}"] = (
                nb @ (fraction < 0.05).astype(float)
            ) / count
        hist = self.hist()
        for n, tag in ((len(hist), "all"), (5, "recent")):
            s = hist[-n:]
            known = (s >= 0).sum(0)
            positive = (s == 1).sum(0)
            f["known_" + tag] = known
            f["recurrence_" + tag] = ratio(positive, known)
            f["nearby_recurrence_" + tag] = ratio(near @ positive, near @ known)
        f["years_since_fire"] = last_fire(hist)
        return matrix(f)


def last_fire(h):
    return np.where((h == 1).any(0), 1 + np.argmax(h[::-1] == 1, axis=0), np.nan)


def ratio(a, b):
    return np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)


def matrix(f):
    return np.column_stack(list(f.values())).astype("float32"), list(f)


def within(G, km, dtype=np.int32):
    g = G.copy()
    g.data = (g.data <= km * 1000 + 1e-6).astype(dtype)
    g.eliminate_zeros()
    return g


def nearby(root, ids, pos):

    sel = ids[pos]
    row, col = np.divmod(sel, 2250)
    u, idx = np.unique(row, return_inverse=True)
    lat = -44 + (4 * u + 1.5) * 0.005
    lookup = np.full((1750, 2250), -1, dtype=np.int32)
    lookup.flat[ids] = np.arange(len(ids))
    ii = []
    jj = []
    for dr in range(-6, 7):
        for dc in range(-8, 9):
            ds = geo.geodesic_distance_m(lat, 0.0, lat + 0.02 * dr, 0.02 * dc)
            rr, cc = row + dr, col + dc
            src = np.flatnonzero(
                (ds[idx] <= 10000.000001)
                & (rr >= 0)
                & (cc >= 0)
                & (rr < 1750)
                & (cc < 2250)
            )
            near = lookup[rr[src], cc[src]]
            ok = near >= 0
            ii.append(src[ok])
            jj.append(near[ok])
    i, j = np.concatenate(ii), np.concatenate(jj)
    return csr_matrix(
        (np.ones(len(i), dtype=np.uint8), (i, j)), shape=(len(pos), len(ids))
    )


def geometry(ids):
    row, col = np.divmod(ids, 2250)
    unique, idx = np.unique(row, return_inverse=True)
    lat = -44 + (4 * unique + 1.5) * 0.005
    lookup = np.full((1750, 2250), -1, dtype=np.int32)
    lookup.flat[ids] = np.arange(len(ids))
    for dr in range(-8, 9):
        for dc in range(-11, 12):
            distances = geo.geodesic_distance_m(lat, 0.0, lat + 0.02 * dr, 0.02 * dc)
            rr, cc = (row + dr, col + dc)
            src = np.flatnonzero(
                (distances[idx] <= 15000.000001)
                & (rr >= 0)
                & (cc >= 0)
                & (rr < 1750)
                & (cc < 2250)
            )
            near = lookup[rr[src], cc[src]]
            ok = near >= 0
            yield (src[ok], near[ok], distances[idx[src[ok]]])


def distances(ids):
    rows, cols, values = zip(*geometry(ids))
    return csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(ids), len(ids)),
    )


def prune(p, c, g, scale, r):
    from .july import peel

    exact = np.rint(1e7 * np.clip(p, 0, 1)).astype("i8")
    mass = scale * np.rint(1e5 * np.clip(c, 0, 1)).astype("i8")
    n = len(p)
    limit = {2: n // 10, 3: n // 50, 4: n // 50, 6: 35 * n // 100}[r]
    return np.flatnonzero(peel(g, exact, mass, limit))


def first(p, src, raw, order, pos, ids):
    from .august_first import Panel, trajectory, unpack

    raw_columns = src.fields(raw, order, True)
    panel = Panel()
    panel.n = len(pos)
    panel.full = (1 << len(pos)) - 1
    panel.raw = {k: v[pos].astype(float) for k, v in raw_columns.items()}
    state = trajectory(panel, p["sequence"])[-1]
    return ids[pos[unpack(state, len(pos))]]


def select(r, y, ranking, master, settings, archive=None):
    from importlib import import_module

    root = STORE / "8"
    d = root / f"R{r:02}"
    p = read(d / "rule.json")
    raw, order, ids = ranking.logits, ranking.order, ranking.ids
    pos = order[: len(ranking.candidates)]
    if r in (23, 25, 26, 30):
        need(len(pos) < 50, "No approved large-pool filter for this region")
    if len(pos) == 0 or (r >= 4 and len(pos) < 50):
        return ids[pos]
    if archive and r == 1:
        from .august_first import Panel, trajectory, unpack

        with np.load(archive / f"inputs/panel_{y}.npz", allow_pickle=False) as a:
            need(np.array_equal(ids[pos], a["pool"]), "Different August 1 pool")
            p1 = Panel()
            p1.n = len(pos)
            p1.full = (1 << len(pos)) - 1
            p1.raw = {k: a[k] for k in a.files if a[k].shape == (len(pos),)}
            return ids[pos[unpack(trajectory(p1, p["sequence"])[-1], len(pos))]]
    src = Source(receipt(master, 8, y), ids, y) if not archive else None
    if r == 1:
        return first(p, src, raw, order, pos, ids)
    if r not in (2, 3, 4, 6):
        s = import_module("." + p["selector"], __package__)
    if r == 14:
        pct = p["keep_percent"].get(str(y))
        if pct is None:
            pct = settings["august_r14"]["keep_percent"]
    rule = p["rule"]
    if archive and r == 5:
        from scipy.sparse import load_npz

        with np.load(archive / f"forecast_{y}.npz", allow_pickle=False) as a:
            need(np.array_equal(ids[pos], a["pool"]), "Different August 5 pool")
            return ids[
                pos[s.select(dict(a), load_npz(archive / f"neighbors_{y}.npz"), rule)]
            ]
    if r in (5, 27):
        if archive:

            def grid(key):
                return np.load(archive / "inputs" / (key + ".npy"), allow_pickle=False)

            need(np.array_equal(grid("ids"), ids), "Different August 27 geometry")
            area = np.where(grid("member"), grid("area"), 0).sum(axis=1, dtype=float)
        else:
            area = src.members()[1].sum(axis=1, dtype=float)
        mass = area * expit(raw.astype(float))
        g = nearby(root, ids, pos)
        if r == 5:
            ix = np.unique(g.indices)
            vals = dict(
                pool=ids[pos], mass=mass[ix], area=area[ix], point_mass=mass[pos]
            )
            chosen = s.select(vals, g[:, ix].tocsr(), rule)
        else:
            chosen = s.select(rule, area, pos, mass, g)
        return ids[pos[chosen]]
    if r >= 7:
        G = distances(ids)
        if r == 17:
            return ids[
                pos[
                    s.select(
                        (pos, expit(raw.astype(float)), within(G[pos], 10, np.uint8)),
                        rule,
                    )
                ]
            ]
    if archive:
        with np.load(archive / f"forecast_{y}.npz", allow_pickle=False) as ar:
            need(np.array_equal(pos, ar["pos"]), "Different August candidate order")
            x, names = ar["X"], p["columns"]
    elif r >= 7:
        x, names = src.spatial(raw.astype(float), order, G)
    else:
        x, names = src.fields(raw, order)
    need(names == p["columns"], (r, "feature order", names))

    def predict(label, data):
        m = booster(d, label + ".txt")
        need(m.num_feature() == data.shape[1], (r, "features"))
        return m.predict(
            data, num_iteration=rule.get("trees") if r < 7 else None, num_threads=2
        )

    cp = predict("cover", x)
    if r == 12:
        graphs = {k: within(G[pos], k, float) for k in s.RADII}
        idx = s.select((x, pos, graphs, names), rule, cp)
    else:
        ep = x[pos, 0] if r in (21, 29) else predict("exact", x[pos])
        if r < 7:
            idx = prune(ep, cp, nearby(root, ids, pos), rule["coverage_scale"], r)
        elif r <= 11:
            idx = s.select(ep, cp, within(G[pos], 10), rule, *([y] if r == 9 else []))
        else:
            if r == 14:
                s.KEEP_PERCENT[y] = pct
            graphs = {k: within(G[pos], k, np.uint8) for k in (5, 8, 10, 12, 15)}
            idx = s.select(ep, cp, graphs, rule, *([y] if r == 14 else []))
    result = ids[pos[idx]]
    need(len(np.unique(result)) == len(result), "Duplicate regional IDs")
    return result
