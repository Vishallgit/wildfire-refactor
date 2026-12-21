import json
from types import SimpleNamespace

import h5py
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .common import check, read, sha

fields = ("tsf", "kndvi", "precipitation", "awra_s0", "tmax", "awra_sd")


def configure(master, geom):
    global t, past_pins, field_pins, native
    t = SimpleNamespace(
        MASTER=master,
        M=master / "RUNTIME_MMAP",
        dom=geom[0],
        member=geom[1],
        smooth=geom[5],
        sha=sha,
    )
    rt = read(master / "MASTER_DATA_MANIFEST.json")["runtime_receipt"]
    past_pins = {
        r["path"]: r for r in read(check(master / rt["path"], rt))["target_files"]
    }
    field_pins = {
        r["path"]: r
        for r in read(master / "MASTER_DATA_MANIFEST.json")["authoritative_files"]
    }
    native = geom[-1]("area_km2")


def past(year):
    rel = f"HISTORICAL_TARGET_STORE/monthly/{year}06.npz"
    assert t.sha(t.MASTER / rel) == past_pins[rel]["sha256"]
    with np.load(t.MASTER / rel) as z:
        lab = z["strict_label"]
        if "global_block_ids" in z:
            assert np.array_equal(z["global_block_ids"], t.dom)
        assert lab.shape == t.dom.shape and np.isin(lab, [-1, 0, 1]).all()
        return lab


def aggregate(a, valid):
    weights = np.where(valid & t.member, native, 0)
    return np.sum(weights * np.where(valid, a, 0.0), axis=1) / np.maximum(
        weights.sum(axis=1), 1e-09
    )


def fixed():
    data = np.load(t.M / "numeric_statics.npy", mmap_mode="r")
    mask = np.load(t.M / "numeric_valid.npy", mmap_mode="r")
    return [aggregate(data[:, :, j], mask[:, :, j]) for j in range(data.shape[-1])]


def build(year, history, static):
    assert max(history) < year
    cols = list(static)
    for width in (1, 3, 7, 20):
        a = np.stack([history[z] for z in range(max(2004, year - width), year)])
        known = (a >= 0).sum(axis=0)
        prob = (a == 1).sum(axis=0) / np.maximum(known, 1)
        cols.extend([prob, t.smooth(prob, 2, known > 0), t.smooth(prob, 6, known > 0)])
    for field in fields:
        rel = f"DELIVERED_FEATURE_PARTITIONS/{field}/{year}.h5"
        path = t.MASTER / rel
        check(path, field_pins[rel])
        with h5py.File(path) as f:
            months = json.loads(f.attrs["months"])
            cols_field = []
            for mo in (1, 3):
                i = months.index(year * 100 + mo)
                cols_field.append(aggregate(f["values"][i], f["valid"][i].astype(bool)))
            cols.extend([cols_field[1], cols_field[1] - cols_field[0]])
    X = np.column_stack(cols).astype(np.float32)
    assert np.isfinite(X).all()
    return X


def risk_model(x, lab):
    m = HistGradientBoostingClassifier(
        max_iter=125,
        learning_rate=0.075,
        max_leaf_nodes=31,
        min_samples_leaf=90,
        l2_regularization=12,
        early_stopping=False,
        random_state=644,
    )
    keep = lab >= 0
    return m.fit(x[keep], lab[keep], sample_weight=np.where(lab[keep] == 1, 8.0, 1.0))
