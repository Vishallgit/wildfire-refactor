"""March region 2. Match analogous prior seasons before the final filters."""

import numpy as np
import geodesic as geo
from scipy.ndimage import gaussian_filter
from .march_inputs import (
    extra_context,
    extra_environment,
    extra_percentile,
    feature_orders,
    load_source_history,
    within,
    neighborhoods,
)


def features(p):
    pool = p["pool"]
    root, manifest, runtime = extra_context(p)
    weather = extra_environment(p, root, manifest, runtime)
    history, history_sources = feature_orders(p)
    inside = within(p["graph"], 10)[:, pool].tocsr()
    count = np.diff(inside.indptr)
    dense = extra_percentile(count)
    march = history["march_recent_sigma1_prior10_spatial0"] / 100
    season = history["feb_mar_apr_recent_sigma3_prior10_spatial0"] / 100
    p["history_sources"] = history_sources
    return dict(
        spatial=1 - (np.arange(len(pool)) + 0.5) / len(pool),
        march=march,
        season=season,
        weather=(
            weather["warm_dry"]
            + weather["antecedent_fuel_then_dry"]
            + weather["dry_lightning_potential"]
        )
        / 3,
        dense=dense,
        spread=1 - dense,
        spread_history=(march + 1 - dense) / 2,
    )


def analogue_features(p):
    history, sources = load_source_history(p)
    labels = dict(history)
    year = p["year"]
    assert max(labels) <= 100 * (year - 1) + 12
    row, col = np.divmod(p["ids"], 2250)
    row, col = (row - row.min(), col - col.min())
    zone = 3 * (3 * row // (row.max() + 1)) + 3 * col // (col.max() + 1)
    windows = [
        tuple((m for m in window if 100 * (year - 1) + m in labels))
        for window in ((7, 8, 9), (10, 11, 12))
    ]
    windows = [w for w in windows if w]
    if not windows:
        available = [m for m in range(1, 7) if 100 * (year - 1) + m in labels]
        assert available
        windows = [tuple(available[-3:])]
    months = [m for w in windows for m in w]
    p["reference_months"] = months

    def signature(y):
        parts = []
        for window in windows:
            values = [labels[100 * (y - 1) + m] for m in window]
            fires = np.bincount(
                zone, weights=np.sum([v == 1 for v in values], axis=0), minlength=9
            )
            support = np.bincount(
                zone, weights=np.sum([v >= 0 for v in values], axis=0), minlength=9
            )
            parts.extend(np.sqrt((fires + 0.5) / (support + 1)))
        return np.asarray(parts)

    years = sorted(
        (
            y
            for y, m in map(lambda s: divmod(s, 100), labels)
            if m == 3
            and y < year
            and all((100 * (y - 1) + i in labels for i in months))
        )
    )
    assert len(years) >= 6
    reference = signature(year)
    distances = [np.square(signature(y) - reference).sum() for y in years]
    nearest = [years[i] for i in np.argsort(distances, kind="stable")[:6]]
    pool = p["pool"]

    def smooth(values, sigma):
        grid = np.zeros((row.max() + 1, col.max() + 1))
        grid[row, col] = values
        return gaussian_filter(grid, sigma=sigma, mode="constant")[row[pool], col[pool]]

    def rate(sample, sigma):
        hit = np.sum([v == 1 for v in sample], axis=0)
        known = np.sum([v >= 0 for v in sample], axis=0)
        prior = hit.sum() / max(known.sum(), 1)
        return extra_percentile(
            (smooth(hit, sigma) + 0.5 * prior) / (smooth(known, sigma) + 0.5)
        )

    six = [labels[100 * y + 3] for y in nearest]
    recent = [v for s, v in history if (year - 2) * 100 + 12 < s]
    p["donors"] = nearest
    p["latest_input"] = max(sources)
    return dict(analog=rate(six[:3], 1), broad=rate(six, 4), recent=rate(recent, 2))


FIELDS = ("awra_s0", "tmax", "precipitation", "kndvi", "cape_dmax")


def forecast_columns(archive):
    values = {name: archive[name] for name in archive if name != "ids"}
    for f in FIELDS:
        old = np.mean([values[f"{f}_{m}"] for m in (7, 8, 9)], axis=0)
        late = np.mean([values[f"{f}_{m}"] for m in (10, 11, 12)], axis=0)
        values[f + "_early"] = old
        values[f + "_late"] = late
        values[f + "_change"] = late - old
    values["model_history"] = (values["spatial"] + 3 * values["march"]) / 4
    values["model_analog"] = (
        2 * values["spatial"] + values["analog"] + values["broad"]
    ) / 4
    return values


def entry_columns(values, ids, ix):
    cols = {k: v[ix] for k, v in values.items()}
    r, c = np.divmod(ids[ix], 2250)
    for width in (4, 7):
        tiles = r // width * 2250 + c // width
        order = np.lexsort((ix, -cols["model_history"], tiles))
        starts = np.r_[True, np.diff(tiles[order]) != 0]
        i = np.arange(len(ix))
        rank = np.empty_like(i)
        rank[order] = i - np.maximum.accumulate(np.where(starts, i, 0))
        cols["nearby_" + str(width)] = 1 / (1 + rank) + 0.35 * cols["model_history"]
    return cols


def predicate(x, tail):
    finite = np.isfinite(x)
    sample = x[finite]
    if sample.size < 2 or sample.max() == sample.min():
        return np.zeros(len(x), bool)
    cut = np.percentile(sample, tail if tail > 0 else 100 + tail, method="linear")
    return finite & (x <= cut if tail > 0 else x >= cut)


def remove_rule(cols, rule):
    masks = [predicate(cols[name], tail) for name, tail in rule["conditions"]]
    joint = np.logical_and.reduce(masks)
    guard = rule["max_remove_pct"]
    if guard and 100 * joint.sum() > 100 * ((guard * len(joint) + 99) // 100):
        joint[:] = False
    return joint


def execute(ids, values, rules):
    current = np.arange(len(ids), dtype=np.int32)
    yield current
    for rule in rules:
        if len(current) and len(ids) >= 50:
            current = current[~remove_rule(entry_columns(values, ids, current), rule)]
        yield current


def apply(panel, plan):
    year = panel["year"]
    ids = panel["ids"][panel["pool"]]
    if len(ids) < 50:
        return ids
    panel["graph"] = neighborhoods(ids, panel["ids"], 15, geo)
    columns = features(panel)
    columns.update(analogue_features(panel))
    columns.update(panel["signals"])
    assert (
        panel["latest_input"] <= (year - 1) * 100 + 12 and max(panel["donors"]) < year
    )
    stages = execute(ids, forecast_columns(columns), plan["rules"])
    next(stages)
    for kept in stages:
        pass
    return ids[kept]
