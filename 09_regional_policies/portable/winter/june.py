import geodesic as geo
import numpy as np
from scipy.ndimage import gaussian_filter

from . import june_scores as sc
from .common import read


def coordinates(ids):
    rows, columns = np.divmod(ids, 2250)
    return (-44 + (4 * rows + 1.5) * 0.005, 110 + (4 * columns + 1.5) * 0.005)


def distances_to(lat, lon, centre):
    return geo.geodesic_distance_m(
        lat, lon, np.full_like(lat, centre[0]), np.full_like(lon, centre[1])
    )


def choose(pool, rule):
    cap = len(pool) // 100
    if cap == 0 or rule == "spatial_rank":
        return pool[:cap]
    lat, lon = coordinates(pool)
    nearby = np.vstack(
        [distances_to(lat, lon, centre) <= 10000 + 1e-06 for centre in zip(lat, lon)]
    )
    assert nearby.diagonal().all()
    weights = (
        np.arange(len(pool), 0, -1, dtype=np.int64)
        if rule == "rank_weighted_nearby_coverage"
        else np.ones(len(pool), dtype=np.int64)
    )
    retained = np.zeros(len(pool), dtype=bool)
    for _ in range(cap):
        gain = nearby @ weights
        gain[retained] = -1
        best = int(np.argmax(gain))
        retained[best] = True
        weights[nearby[best]] = 0
    return pool[retained]


def policy_context(master, geom, year, pos, X, r):
    t = SimpleNamespace()
    t.dom, t.member, t.rr, t.cc, t.shape, t.smooth, _ = geom
    t.cap = lambda y, n: int(n * annual_percent(r, y) // 100)

    def adjust(scores, pos, penalty):
        if not penalty:
            return scores
        img = np.zeros(t.shape)
        img[t.rr[pos], t.cc[pos]] = scores
        local = gaussian_filter(img, 2)[t.rr[pos], t.cc[pos]]
        return scores / (0.1 + local) ** penalty

    t.adjust = adjust
    return t


def paired(year, pos, orig, models):
    history = {k: sc.past(k) for k in range(2004, year)}
    x = sc.build(year, history, sc.fixed())
    p = models[0].predict_proba(x)[:, 1]
    q = np.maximum(models[1].predict(x), 0)
    recur = sc.t.smooth(
        np.mean(
            np.stack([history[h] == 1 for h in range(max(2004, year - 7), year)]),
            axis=0,
        ),
        2,
    )
    return (
        np.column_stack([orig, p[pos], q[pos]]).astype(np.float32),
        p[pos],
        q[pos],
        recur[pos],
    )


from pathlib import Path
from types import SimpleNamespace

from scipy.stats import rankdata

from .common import STORE, need
from .june_features import features, geometry
from .numeric import FrozenTrees


def annual_percent(r, year):
    return {
        1: 40,
        2: 5 if year == 2021 else 12,
        3: 2,
        4: 1,
        5: 15,
        6: 5,
        7: 5,
        8: 1,
        9: 2,
        10: 2,
        11: 10,
        12: 1,
        13: 3,
        14: 4,
        15: 1,
        16: 3,
        17: 3,
        21: 1,
        22: 1,
        23: 0.5,
    }.get(r, 100)


def rolling(frame, p, r, year, settings):
    """Apply fixed earlier vintages. Recompute later rolling scores from prior issues only."""
    folder = STORE / "6" / f"R{r:02}"
    if year <= 2025:
        if year == 2021 or (r == 15 and year < 2025) or (r == 17 and year == 2022):
            return p
        return FrozenTrees(folder / f"rolling_{year}.npz").predict_proba(frame)[:, 1]
    # Prior issue rows are predictor values, not part of the fitted release.
    # Keep them locally after each forecast for the next rolling update.
    history = []
    labels = []
    for old in range(2021, year):
        directory = settings.get("prior_runs", {}).get(str(old))
        if not directory:
            raise ValueError(f"June {r} requires the {old} scoring context")
        record = Path(directory) / f"R{r:02}_{old}.npz"
        with np.load(record, allow_pickle=False) as ar:
            ix = ar["pos"]
            if (
                ar["year"].item() != old
                or ar["region"].item() != r
                or ix.ndim != 1
                or ix.dtype.kind not in "iu"
                or np.any(ix < 0)
                or np.any(ix >= len(sc.t.dom))
                or len(np.unique(ix)) != len(ix)
                or not np.array_equal(ar["ids"], sc.t.dom[ix])
                or ar["paired"].shape != (len(ix), frame.shape[1])
            ):
                raise ValueError(f"Incompatible June scoring context for {r}/{old}")
            history.append(ar["paired"])
            labels.append(sc.past(old)[ix])
    lab = np.concatenate(labels)
    if not np.any(lab == 1):
        return p
    return sc.risk_model(np.concatenate(history), lab).predict_proba(frame)[:, 1]


def risk(year, r, master, g, pos, X, settings):
    try:
        return _risk(year, r, master, g, pos, X, settings)
    finally:
        sc.t = sc.native = None


def _risk(year, r, master, g, pos, X, settings):
    sc.configure(master, g)
    folder = STORE / "6" / f"R{r:02}"
    frame, p, q, recur = paired(
        year, pos, X, [FrozenTrees(folder / k) for k in ("risk.npz", "reach.npz")]
    )
    if settings.get("save_context"):
        path = Path(settings["save_context"]) / f"R{r:02}_{year}.npz"
        with path.open("xb") as dest:
            np.savez_compressed(
                dest, year=year, region=r, ids=g[0][pos], pos=pos, paired=frame
            )
    adjustment = rolling(frame, p, r, year, settings)
    cols = np.column_stack([X[:, 1], p, q, adjustment, recur]).astype(np.float64)
    return np.column_stack([rankdata(v) / len(v) for v in cols.T])


def bands(r, pool, X, cap, settings, t=None, signals=None):
    """Apply the released filters to rank and risk columns in candidate order."""
    from . import june_branches as b

    if not cap:
        return pool[:0]
    if r in (22, 23):
        ranks = np.column_stack([(rankdata(col) - 0.5) / len(pool) for col in X.T])
        if r == 22:
            need(
                settings["RULE"]["parts"]
                == [{"terms": [[19, 1], [38, -1]], "share": 100}],
                "Region 22 rule",
            )
            score = np.round(ranks[:, 19] * (1 - ranks[:, 38]), 12)
            return pool[
                score > np.partition(score, len(pool) - cap - 1)[len(pool) - cap - 1]
            ]
        from . import june_bands

        return june_bands.select(
            dict(x=ranks, ids=pool, cap=cap), settings["RULE"]["parts"]
        )
    data = dict(
        ids=pool,
        x=np.column_stack([signals] + [rankdata(col) / len(pool) for col in X.T]),
        cap=cap,
    )
    if r == 13:
        rule = settings["DUAL_RULE"]
        return b.rule_list(data, rule["specs"], rule["shares"])
    if r == 14:
        baseline = settings["BENCHMARK_3PCT_RULE"]
        rule = settings["CORE_RULE"]
        basecap = len(pool) * 3 // 100
        core = b.rule_list(
            dict(data, cap=basecap), baseline["specs"], baseline["shares"]
        )
        need(rule["near_pref"] == "neutral", "Region 14 benchmark")
        data.update(core=np.flatnonzero(np.isin(pool, core)), extra=cap - basecap)
        return pool[b.select(data, rule["extra_spec"], rule["near_pref"])]
    if r == 15:
        from . import june_portfolio

        return june_portfolio.select(data, settings["PORTFOLIO_RULE"]["parts"])
    from . import june_patch

    rule = settings["TUNED_RULE" if r == 16 else "AUG_RULE"]
    return june_patch.select(june_patch.features(t, {r: data})[r], rule["parts"])


def select(r, year, ranking, master, settings):
    from . import june_gates

    folder = STORE / "6" / f"R{r:02}"
    cfg = read(folder / "rule.json")
    pool = ranking.candidates
    if r in (18, 19, 20, 24, 25):
        return pool
    if r == 21:
        return pool[: len(pool) // 100]
    if r in (8, 12):
        return choose(pool, cfg["selection"])
    if r == 1:
        from . import june_first

        if not len(pool):
            return pool
        return june_first.select(ranking, master, year, cfg["RULE"])
    pos = ranking.order[: len(pool)]
    cap = int(len(pool) * annual_percent(r, year) // 100)
    if not cap and not (13 <= r <= 17 and settings.get("save_context")):
        return pool[:0]
    g = geometry(master)
    need(np.array_equal(ranking.ids, g[0]), "Wrong June region")
    X = features(master, g, year, pos, ranking.logits)
    t = policy_context(master, g, year, pos, X, r)
    if r in (2, 3, 4, 5, 6, 7, 9, 10, 11):
        rule = cfg["DUAL_RULE"]
        exact = FrozenTrees(folder / "filter.npz")
        model = FrozenTrees(folder / "coverage.npz")
        x, anchors, _ = june_gates.build_anchor_inputs(
            t, {year: (pos, X)}, exact, rule["share"]
        )
        kept = june_gates.select(
            t,
            pos,
            anchors[year],
            np.maximum(0, model.predict(x[year])),
            rule["weight"],
            rule["radius"],
            cap * (100 - rule["share"]) // 100,
        )
        return kept
    signals = risk(year, r, master, g, pos, X, settings) if 13 <= r <= 17 else None
    return bands(r, pool, X, cap, cfg, t, signals)
