import json

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata

from .common import check, read, sha


def geometry(master):
    runtime = read(master / "RUNTIME_MMAP/RUNTIME_RECEIPT.json")
    records = {a["path"]: a for a in runtime["files"]}

    def array(name):
        rel = "RUNTIME_MMAP/" + name + ".npy"
        return np.load(check(master / rel, records[rel]), allow_pickle=False)

    dom, member = (array("global_block_ids"), array("member_mask"))
    rr, cc = divmod(dom, 2250)
    rr = rr - rr.min()
    cc = cc - cc.min()
    shape = (int(rr.max() + 1), int(cc.max() + 1))

    def raster(x):
        img = np.zeros(shape, dtype=float)
        img[rr, cc] = x
        return img

    def smooth(x, sigma, mask=None):
        ok = np.isfinite(x) if mask is None else mask
        den = gaussian_filter(raster(ok), sigma)
        return (
            gaussian_filter(raster(np.where(ok, x, 0)), sigma) / np.maximum(den, 1e-12)
        )[rr, cc]

    return (dom, member, rr, cc, shape, smooth, array)


def features(MASTER, geometry, y, pos, scores):
    M = MASTER / "RUNTIME_MMAP"
    dom, member, rr, cc, shape, smooth, array = geometry
    runtime = read(M / "RUNTIME_RECEIPT.json")
    pins = {r["path"]: r for r in runtime["target_files"]}
    historical = {}

    def load_historical(y):
        rel = f"HISTORICAL_TARGET_STORE/monthly/{y}06.npz"
        assert sha(MASTER / rel) == pins[rel]["sha256"]
        with np.load(MASTER / rel) as z:
            historical[y] = z["strict_label"]

    fieldfiles = read(MASTER / "MASTER_DATA_MANIFEST.json")["authoritative_files"]
    import h5py

    fields = [
        "awra_s0",
        "awra_sd",
        "kndvi",
        "precipitation",
        "tsf",
        "tmax",
        "vp3pm",
        "awra_e0",
        "cape_dmax",
    ]
    stat = array("numeric_statics")
    valid = array("numeric_valid")

    def aggregate(vals, ok):
        w = np.where(ok & member, native, 0)
        return np.sum(w * np.where(ok, vals, 0.0), axis=1) / np.maximum(
            np.sum(w, axis=1), 1e-12
        )

    native = array("area_km2")
    static = [aggregate(stat[:, :, i], valid[:, :, i]) for i in range(stat.shape[-1])]
    for previous in range(2004, y):
        load_historical(previous)
    ranks = rankdata(scores) / len(dom)
    mask = np.zeros(len(dom), bool)
    mask[pos] = True
    cols = [scores, ranks] + static
    for sigma in [1.5, 4, 10]:
        neigh = smooth(ranks, sigma)
        cols.extend([neigh, ranks - neigh, smooth(mask.astype(float), sigma)])
    for window in [1, 3, 7, 30]:
        past = np.stack([historical[t] for t in range(max(2004, y - window), y)])
        know = (past >= 0).sum(axis=0)
        prob = (past == 1).sum(axis=0) / np.maximum(know, 1)
        cols.extend([prob, smooth(prob, 2, know > 0), smooth(prob, 6, know > 0)])
    for field in fields:
        p = MASTER / f"DELIVERED_FEATURE_PARTITIONS/{field}/{y}.h5"
        rec = next(
            (r for r in fieldfiles if r["path"] == p.relative_to(MASTER).as_posix())
        )
        check(p, rec)
        with h5py.File(p) as h:
            months = json.loads(h.attrs["months"])
            values = []
            for mo in (1, 3):
                i = months.index(100 * y + mo)
                v = h["values"][i]
                ok = h["valid"][i].astype(bool)
                values.append(aggregate(v, ok))
            cols.extend([values[1], values[1] - values[0]])
    X = np.column_stack([v[pos] for v in cols]).astype("float32")
    assert np.isfinite(X).all()
    return X
