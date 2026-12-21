"""March region 3. Apply the released tree and interval filters."""

import numpy as np
import geodesic as geo
from scipy.ndimage import gaussian_filter
from .march_inputs import stage_inputs, extra_percentile, load_source_history


def disk(ids):
    rr, cc = np.divmod(ids, 2250)
    dense = np.full(
        (int(rr.max() - rr.min()) + 25, int(cc.max() - cc.min()) + 25),
        len(ids),
        np.int32,
    )
    rr0 = rr - rr.min() + 12
    cc0 = cc - cc.min() + 12
    dense[rr0, cc0] = np.arange(len(ids))
    lat = -44 + (np.arange(rr.min(), rr.max() + 1) * 4 + 1.5) * 0.005
    cols = []
    for dr in range(-5, 6):
        for dc in range(-6, 7):
            d = geo.geodesic_distance_m(
                lat, 0.0 * lat, lat + dr * 0.02, 0.0 * lat + dc * 0.02
            )
            if min(d) > 10000.000001:
                continue
            idx = dense[rr0 + dr, cc0 + dc].copy()
            idx[d[rr - rr.min()] > 10000.000001] = len(ids)
            cols.append(idx)
    return np.column_stack(cols)


def pct_rank(x):
    valid = np.isfinite(x)
    out = np.full(len(x), 0.5)
    if valid.any():
        _, inv, cnt = np.unique(x[valid], return_inverse=True, return_counts=True)
        out[valid] = ((np.cumsum(cnt) - 0.5 * cnt) / cnt.sum())[inv]
    return out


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


def codes(x, tree):
    groups = np.zeros(len(x), np.int32)

    def walk(ix, node):
        if not isinstance(node, list):
            groups[ix] = node
            return
        f, q, left, right = node
        lo = x[ix, f] <= q
        walk(ix[lo], left)
        walk(ix[~lo], right)

    walk(np.arange(len(x), dtype=np.int32), tree)
    return groups


def risk_layers(p):
    records, hashes = load_source_history(p)
    series = dict(records)
    years = sorted((stamp // 100 for stamp in series if stamp % 100 == 3))
    ids = p["ids"]
    rr, cc = np.divmod(ids, 2250)
    rr = rr - rr.min()
    cc = cc - cc.min()
    shape = (rr.max() + 1, cc.max() + 1)
    valid = np.zeros(shape)
    valid[rr, cc] = 1
    weights = {
        s: gaussian_filter(valid, s, mode="constant")[rr, cc] for s in (1.5, 5, 12)
    }

    def sm(x, s):
        if s == 0:
            return x
        grid = np.zeros(shape)
        grid[rr, cc] = x
        return gaussian_filter(grid, s, mode="constant")[rr, cc] / weights[s]

    def frequencies(stamps, w):
        w = np.asarray(w)
        pos = np.zeros(len(ids))
        seen = np.zeros(len(ids))
        for k, t in zip(w, stamps):
            pos += k * (series[t] == 1)
            seen += k * (series[t] >= 0)
        return (pos + 0.5 * pos.sum() / max(1, seen.sum())) / (seen + 0.5)

    groups = [(0, 1, 2), (2, 3, 4), (3, 5, 6), (4, 7, 8), (1, 6, 8), (0, 5, 7)]
    bins = 6
    exposure = np.zeros((len(groups), bins**3))
    positives = np.zeros_like(exposure)
    use = [y for y in years if y < p["year"] and y >= years[0] + 5]
    assert use and max(use) < p["year"]
    for y in use + [p["year"]]:
        past = [z for z in years if z < y]
        assert past
        march = frequencies(
            [100 * z + 3 for z in past], [2 ** ((z - (y - 1)) / 4) for z in past]
        )
        recent = [
            stamp
            for stamp in series
            if (y - 3) * 100 + 12 < stamp <= (y - 1) * 100 + 12
        ]
        wet = [
            stamp
            for stamp in series
            if stamp // 100 < y and stamp % 100 in (1, 2, 3, 4, 12)
        ]
        seasonal = frequencies(wet, [2 ** ((s // 100 - (y - 1)) / 5) for s in wet])
        recurrent = frequencies(recent, [1.0] * len(recent))
        values = [
            march,
            sm(march, 1.5),
            sm(march, 5),
            sm(march, 12),
            sm(seasonal, 5),
            recurrent,
            sm(recurrent, 1.5),
            sm(recurrent, 12),
            sm(seasonal, 1.5),
        ]
        b = [
            np.minimum((extra_percentile(a) * bins).astype(int), bins - 1)
            for a in values
        ]
        index = [(b[i] * bins + b[j]) * bins + b[k] for i, j, k in groups]
        if y == p["year"]:
            break
        obs = series[100 * y + 3]
        known = obs >= 0
        fire = obs == 1
        if not fire.any():
            continue
        for gi, idx in enumerate(index):
            w = 2 ** ((y - p["year"]) / 8)
            exposure[gi] += w * np.bincount(idx[known], minlength=bins**3) / known.sum()
            positives[gi] += w * np.bincount(idx[fire], minlength=bins**3) / fire.sum()
    ratio = (positives + 0.004) / (exposure + 0.004)
    models = np.stack([ratio[g, idx] for g, idx in enumerate(index)])
    return (
        np.stack(
            [
                np.exp(np.log(models).mean(0)),
                np.exp(np.log(models[:3]).mean(0)),
                np.exp(np.log(models[3:]).mean(0)),
            ]
        ).astype(np.float32),
        hashes,
        use,
    )


def alert_limit(size, year, policy):
    if size < 0:
        raise ValueError("Pool size must be nonnegative")
    budget = policy["budget"]
    if size < budget["keep_all_below"]:
        return size
    percent = budget["historical_exceptions"].get(str(year), budget["future_percent"])
    return size * percent // 100


def forecast_fields(panel, pool):
    n = len(pool)
    fields = {
        name: pct_rank(values[:n].astype(np.float32))
        for name, values in stage_inputs(panel).items()
    }
    fields["spatial"] = 1 - (np.arange(n) + 0.5) / n
    layers, _, donors = risk_layers(panel)
    if max(donors) >= panel["year"]:
        raise ValueError("Historical donor reaches the forecast year")
    for name, layer in zip(("posterior", "fine", "recent"), layers, strict=True):
        fields[name] = pct_rank(layer[pool])
    fields["model_history"] = (
        fields["spatial"] + 2 * fields["march_history"] + fields["season_history"]
    ) / 4
    fields["weather"] = (
        fields["tmax"]
        + 1
        - fields["precipitation"]
        + 1
        - fields["awra_s0"]
        + fields["kndvi"]
    ) / 4
    neighbours = disk(panel["ids"])[pool]
    member = np.zeros(len(panel["ids"]) + 1, dtype=bool)
    member[pool] = True
    counts = member[neighbours].sum(axis=1)
    fields["density"] = pct_rank(counts)
    for name in ("posterior", "model_history"):
        lattice = np.zeros(len(member))
        lattice[pool] = fields[name]
        fields[name + "_near_mean"] = pct_rank(
            lattice[neighbours].sum(axis=1) / np.maximum(1, counts)
        )
    return fields


def add_context(fields, pool, adj, domain):
    member = np.zeros(domain + 1, dtype=bool)
    member[pool] = True
    count = member[adj].sum(axis=1)
    for name in (
        "kndvi",
        "tmax",
        "precipitation",
        "awra_s0",
        "tsf",
        "spatial",
        "march_history",
        "recent",
        "posterior",
    ):
        lattice = np.zeros(domain + 1)
        lattice[pool] = fields[name]
        neighbours = lattice[adj]
        mean = neighbours.sum(axis=1) / count
        fields[name + "_local_contrast"] = pct_rank(fields[name] - mean)
        fields[name + "_local_variability"] = pct_rank(
            np.maximum(0, (neighbours * neighbours).sum(axis=1) / count - mean**2)
        )
    for left, right in (
        ("march_history", "spatial"),
        ("fine", "recent"),
        ("tmax", "awra_s0"),
        ("kndvi", "awra_ss"),
        ("precipitation_change", "awra_s0_change"),
    ):
        fields[left + "_minus_" + right] = pct_rank(fields[left] - fields[right])


def tree_keep(columns, group, stage, quantiles, size):
    bins = np.full((size, len(group["fields"])), 255, dtype=np.uint8)
    for j, name in enumerate(group["fields"]):
        values = columns[name]
        valid = np.isfinite(values)
        if valid.any() and np.ptp(values[valid]) > 0:
            cuts = np.percentile(values[valid], quantiles)
            bins[valid, j] = np.searchsorted(cuts, values[valid], side="left")
    return ~np.isin(codes(bins, stage["tree"]), stage["remove"])


def interval_keep(columns, clauses, size):
    remove = np.zeros(size, dtype=bool)
    cuts = {}
    for clause in clauses:
        match = np.ones(size, dtype=bool)
        for name, lo, hi in clause:
            values = columns[name]
            if name not in cuts:
                valid = values[np.isfinite(values)]
                cuts[name] = (
                    np.percentile(valid, np.arange(0, 101, 10))
                    if len(valid) and np.ptp(valid) > 0
                    else None
                )
            if cuts[name] is None:
                match[:] = False
                break
            match &= np.isfinite(values) & (values <= cuts[name][hi])
            if lo:
                match &= values > cuts[name][lo]
        remove |= match
    return ~remove


def apply(panel, policy):
    year = panel["year"]
    pool = panel["pool"]
    ids = panel["ids"][pool]
    cap = alert_limit(len(pool), year, policy)
    if len(pool) <= cap:
        return ids
    domain = len(panel["ids"])
    adj = disk(panel["ids"])[pool]
    fields = forecast_fields(panel, pool)
    add_context(fields, pool, adj, domain)
    current = np.arange(len(pool), dtype=np.int32)
    for group in policy["groups"]:
        limit = len(pool) * group["percent"] // 100
        for stage in group["stages"]:
            if len(current) <= limit:
                break
            cols = entry_columns(fields, ids, current)
            if group["type"] == "intervals":
                current = current[interval_keep(cols, stage, len(current))]
                continue
            if group["coverage_features"]:
                neighbours = adj[current]
                degree = np.bincount(neighbours.ravel(), minlength=domain + 1)
                degree[-1] = 2**30
                multiple = degree[neighbours]
                cols["exclusive_10km"] = (multiple == 1).sum(axis=1)
                cols["shared_10km"] = (1 / multiple).sum(axis=1)
            keep = tree_keep(cols, group, stage, policy["quantiles"], len(current))
            if keep.sum() >= limit * (policy["cap_guard_percent"] / 100):
                current = current[keep]
    if len(current) > cap:
        raise ValueError(
            f"Rules left {len(current)} alerts above the cap of {cap}. Review this forecast before issuing alerts."
        )
    return ids[current]
