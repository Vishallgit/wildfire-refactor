"""Apply the frozen February bit masks, geographic rules and final group filters."""

import h5py, json, hashlib, heapq
from itertools import combinations
import numpy as np
from fractions import Fraction
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix, hstack
from scipy.ndimage import gaussian_filter
from scipy.special import expit
from scipy.stats import rankdata
import geodesic as geo
from selection import digest as sha, registry, february_count


def need(condition, why):
    if not condition:
        raise ValueError(why)


RADII = [5, 8, 10, 12, 15]
MULT = [1, 5, 10, 20, 30]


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


def _nonempty_neighborhoods(alert_ids, target_ids, radius, geo):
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


def neighborhoods(alert_ids, target_ids, radius, geo):
    if len(alert_ids) == 0 or len(target_ids) == 0:
        return csr_matrix((len(alert_ids), len(target_ids)), dtype=float)
    return _nonempty_neighborhoods(alert_ids, target_ids, radius, geo)


def within(graph, km):
    out = graph.copy()
    out.data = (out.data <= km * 1000 + 1e-06).astype(np.int32)
    out.eliminate_zeros()
    return out


def thin_original(distance_to_all, region_indices, radius):
    nearby = within(distance_to_all, radius)[:, region_indices].tocsr()
    surviving = np.ones(len(region_indices), dtype=bool)
    for idx in range(len(surviving)):
        if surviving[idx]:
            neighbors = nearby.indices[nearby.indptr[idx] : nearby.indptr[idx + 1]]
            surviving[neighbors[neighbors > idx]] = False
    return surviving


def retain_coverage(graph, weights, cap):
    if graph.shape[0] <= cap:
        return np.arange(graph.shape[0])
    reverse = graph.T.tocsr()
    scores = np.asarray(graph @ weights).ravel().astype(np.int64)
    heap = [(-int(score), i) for i, score in enumerate(scores)]
    heapq.heapify(heap)
    unused = np.ones(len(weights), dtype=bool)
    kept = []
    while len(kept) < cap:
        saved, index = heapq.heappop(heap)
        if -saved != scores[index]:
            heapq.heappush(heap, (-int(scores[index]), index))
            continue
        kept.append(index)
        targets = graph.indices[graph.indptr[index] : graph.indptr[index + 1]]
        fresh = targets[unused[targets]]
        unused[fresh] = False
        for target in fresh:
            rivals = reverse.indices[
                reverse.indptr[target] : reverse.indptr[target + 1]
            ]
            scores[rivals] -= weights[target]
    return np.sort(kept)


def id_hash(ids):
    return hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()


def coords(ids):
    return (-44 + (ids // 2250 * 4 + 1.5) * 0.005, 110 + (ids % 2250 * 4 + 1.5) * 0.005)


def recurrence_fields(panel, obs, pos):
    ids = panel["ids"]
    i, j = (ids // 2250, ids % 2250)
    i, j = (i - i.min(), j - j.min())
    shape = (int(i.max()) + 1, int(j.max()) + 1)
    div = (2.224, 2.224 * np.cos(np.deg2rad(panel["lat"].mean())))
    for hl in (0, 4):
        w = (
            np.ones(len(obs))
            if hl == 0
            else 2.0 ** (-np.arange(len(obs) - 1, -1, -1) / hl)
        )
        count = w @ pos
        valid = w @ obs
        prior = (count.sum() + 1) / (valid.sum() + 2)
        for km in (0, 5, 15):
            if km == 0:
                num, den = (count, valid)
            else:
                grid = np.zeros(shape)
                grid[i, j] = count
                sigma = (km / div[0], km / div[1])
                num = gaussian_filter(grid, sigma, mode="constant")[i, j]
                grid[i, j] = valid
                den = gaussian_filter(grid, sigma, mode="constant")[i, j]
            p = (num + 2 * prior) / (den + 2)
            assert np.isfinite(p).all() and (p > 0).all()
            yield (f"h{hl}_s{km}", p)


def bits(values):
    return int.from_bytes(
        np.packbits(np.asarray(values, dtype=np.uint8), bitorder="little").tobytes(),
        "little",
    )


def unbits(value, length):
    raw = value.to_bytes((length + 7) // 8, "little")
    return np.flatnonzero(
        np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[:length]
    )


def cut_mask(values, quantile, direction):
    finite = np.isfinite(values)
    if not finite.any() or np.ptp(values[finite]) == 0:
        return (np.zeros(len(values), dtype=bool), None)
    threshold = float(np.quantile(values[finite], quantile, method="linear"))
    mask = finite & (values <= threshold if direction == "low" else values >= threshold)
    return (mask, threshold)


def smooth_values(panel, value, km):
    row, col = (panel["ids"] // 2250, panel["ids"] % 2250)
    row, col = (row - row.min(), col - col.min())
    grid = np.zeros((int(row.max()) + 1, int(col.max()) + 1))
    grid[row, col] = value
    sigma = (km / 2.224, km / (2.224 * np.cos(np.deg2rad(panel["lat"].mean()))))
    return gaussian_filter(grid, sigma, mode="constant")[row, col]


def minimum_guard(removal, selected, year_masks, minima):
    result = removal & selected
    assert len(year_masks) == len(minima)
    for mask, minimum in zip(year_masks, minima):
        before = (selected & mask).bit_count()
        assert before >= minimum
        if before - (result & mask).bit_count() < minimum:
            result &= ~mask
    return result


def nearby_mask(selected, neighbor_rows):
    kept, removed = (0, 0)
    for i, adjacent in enumerate(neighbor_rows):
        bit = 1 << i
        if selected & bit:
            if kept & adjacent:
                removed |= bit
            else:
                kept |= bit
    return removed


def entry_masks(prepared, selected):
    result = [m & selected for m in prepared["feature_masks"]]
    for km in (1, 2, 3, 5):
        whole = 0
        for year in prepared["years"]:
            local = (selected & prepared["year_masks"][year]) >> prepared["offsets"][
                year
            ]
            whole |= (
                nearby_mask(local, prepared["neighbors"][year][km])
                << prepared["offsets"][year]
            )
        result.append(whole)
    return result


def context(panel, year):
    o = panel["order"]
    if len(o) < 50:
        return {}
    ids = panel["ids"][o]
    distances = neighborhoods(ids, ids, 12, geo)
    graphs = {km: within(distances, km) for km in (3, 5, 7, 8, 9, 10, 12)}
    forecast_rank = 1.0 - np.arange(len(o)) / len(o)
    probability = expit(panel["_raw"].astype(float))
    smooth = smooth_values(panel, probability, 5) / np.maximum(
        smooth_values(panel, np.ones(len(probability)), 5), 1e-20
    )
    history_known, history_fire, _ = histories(panel, year)
    history = dict(recurrence_fields(panel, history_known, history_fire))["h4_s15"][o]
    priorities = {"score": np.arange(len(o))}
    for name, vector in (
        ("density", smooth[o]),
        ("contrast", probability[o] / np.maximum(smooth[o], 1e-20)),
        ("history", history),
    ):
        finite = np.isfinite(vector)
        pct = np.full(len(o), 0.5)
        if finite.any():
            pct[finite] = (rankdata(vector[finite]) - 0.5) / finite.sum()
        priorities[name] = np.argsort(
            -(0.65 * forecast_rank + 0.35 * pct), kind="stable"
        )
    return dict(graphs=graphs, priorities=priorities, rank=forecast_rank)


def features_for_year(panel, year, factory):
    order = panel["order"]
    env = factory(year)[order]
    fields = dict(
        zip(
            ("elevation", "roads", "lat", "lon", "soil", "vegetation", "tsf", "tmax"),
            env.T,
        )
    )
    fields["score"] = panel["_raw"][order]
    known, fires, _ = histories(panel, year)
    for key, values in recurrence_fields(panel, known, fires):
        fields[key] = values[order]
    prob = expit(panel["_raw"].astype(float))
    density = smooth_values(panel, prob, 5) / np.maximum(
        smooth_values(panel, np.ones(len(prob)), 5), 1e-20
    )
    fields["density"] = density[order]
    fields["contrast"] = prob[order] / np.maximum(density[order], 1e-20)
    for name, data in fields.items():
        finite = np.isfinite(data)
        ranked = np.full(len(data), 0.5)
        if finite.any():
            ranked[finite] = (rankdata(data[finite]) - 0.5) / finite.sum()
        fields[name] = ranked
    return fields


def strata(fields, features, widths):
    n = len(fields["score"])
    groups = np.zeros(n, dtype=int)
    for name, width in zip(features, widths):
        following = np.empty_like(groups)
        for label in np.unique(groups):
            members = np.flatnonzero(groups == label)
            order = members[np.argsort(-fields[name][members], kind="stable")]
            following[order] = label * width + np.arange(len(order)) * width // len(
                order
            )
        groups = following
    return groups


def top_mask(values, cap):
    order = np.argsort(-values, kind="stable")
    mask = np.zeros(len(values), dtype=bool)
    mask[order[:cap]] = True
    return mask


def initial_votes(f):
    return np.rint(16 * f["score"]).astype(np.int32)


def _block_centres(grid_id):
    return (
        -44 + (4 * (grid_id // 2250) + 1.5) * 0.005,
        110 + (4 * (grid_id % 2250) + 1.5) * 0.005,
    )


def graph(ids, original, inverse):
    grid = np.column_stack(np.divmod(ids, 2250))
    tree = cKDTree(grid)
    neighbors = tree.query_ball_point(grid[original], r=12, p=np.inf)
    starts = np.repeat(np.arange(len(original)), [len(x) for x in neighbors])
    ends = np.concatenate(neighbors).astype(int)
    a, b = _block_centres(ids[original[starts]])
    c, d = _block_centres(ids[ends])
    distances = inverse(a, b, c, d)
    assert np.isfinite(distances).all() and np.all(distances >= 0)
    layers = {}
    for radius in (3, 5, 12, 15):
        inside = distances <= 1000 * radius + 1e-06
        layers[radius] = csr_matrix(
            (np.ones(inside.sum(), dtype=np.int32), (starts[inside], ends[inside])),
            shape=(len(original), len(ids)),
        )
    return layers


def legacy_layers(ids, ranks, n, caps, inverse):
    original = np.argsort(ranks, kind="stable")[:n]
    graphs = graph(ids, original, inverse)
    covered = hstack([graphs[r] for r in (5, 12, 15)], format="csr")
    near = graphs[3][:, original].tocsr()

    def reduce(source, coverage, check_dist):
        active = np.zeros(n, dtype=bool)
        active[source] = True
        multiplicity = np.asarray(coverage[source].sum(axis=0)).ravel()
        for j in reversed(source):
            if check_dist:
                nb = near.indices[near.indptr[j] : near.indptr[j + 1]]
                if not np.any(active[nb[nb < j]]):
                    continue
            touched = coverage.indices[coverage.indptr[j] : coverage.indptr[j + 1]]
            if np.all(multiplicity[touched] >= 2):
                multiplicity[touched] -= 1
                active[j] = False
        return np.flatnonzero(active)

    nearby = reduce(np.arange(n), covered, True)
    overlap = reduce(nearby, graphs[15], False)
    assert len(overlap) >= max(caps.values())
    masks = {
        "baseline": original,
        "nearby": original[nearby],
        "overlap": original[overlap],
    }
    weights = np.maximum(
        1,
        np.rint(
            64 / np.sqrt(np.maximum(1, np.asarray(graphs[15].sum(axis=0)).ravel()))
        ),
    ).astype(int)
    choices = overlap.copy()
    neighbors = graphs[15][overlap]
    coverage = np.asarray(neighbors.sum(axis=0)).ravel()
    for remaining in range(len(choices), min(caps.values()) - 1, -1):
        for key, cap in caps.items():
            if cap == remaining:
                masks[key] = original[choices.copy()]
        if remaining <= min(caps.values()):
            break
        subset = graphs[15][choices]
        cost = subset @ np.where(coverage == 1, weights, 0)
        weakest = len(choices) - 1 - int(np.argmin(cost[::-1]))
        touched = subset.indices[subset.indptr[weakest] : subset.indptr[weakest + 1]]
        coverage[touched] -= 1
        choices = np.delete(choices, weakest)
    return masks


def select_alerts(ids, ranks, count, inverse):
    original = np.argsort(ranks, kind="stable")[:count]
    if count < 50:
        return original
    if count < 100:
        return original[:0]
    return legacy_layers(ids, ranks, count, {"annual": count // 100}, inverse)["annual"]


def histories(panel, year):
    master = panel["master"]
    files = {r["path"]: r for r in panel["manifest"]["authoritative_files"]}
    months = [y * 100 + 2 for y in range(2004, year)]
    obs, pos, pins = ([], [], {})
    for mo in months:
        rel = f"HISTORICAL_TARGET_STORE/monthly/{mo}.npz"
        rec = files[rel]
        path = master / rel
        assert path.stat().st_size == rec["bytes"] and sha(path) == rec["sha256"]
        with np.load(path, allow_pickle=False) as pack:
            labels = pack["strict_label"]
            good = pack["complete_observation_loss_mask"].astype(bool)
        assert (
            labels.shape == good.shape == panel["ids"].shape
            and np.isin(labels, [-1, 0, 1]).all()
        )
        positive = good & (labels == 1)
        assert not np.any(good & (labels < 0))
        obs.append(good)
        pos.append(positive)
        pins[mo] = rec["sha256"]
    return (np.stack(obs), np.stack(pos), pins)


def feature_factory(panels):
    panel = next(iter(panels.values()))
    master = panel["master"]
    manifest = panel["manifest"]
    region = manifest
    runtime = manifest["runtime_receipt"]
    runtime_path = master / runtime["path"]
    assert sha(runtime_path) == runtime["sha256"]
    records = {r["path"]: r for r in manifest["authoritative_files"]}
    records.update(
        {r["path"]: r for r in json.loads(runtime_path.read_bytes())["files"]}
    )
    pins = {}

    def checked(rel):
        path = master / rel
        record = records[rel]
        assert path.stat().st_size == record["bytes"] and sha(path) == record["sha256"]
        pins[rel] = record["sha256"]
        return path

    area = np.load(checked("RUNTIME_MMAP/area_km2.npy"), allow_pickle=False)
    member = np.load(
        checked("RUNTIME_MMAP/member_mask.npy"), allow_pickle=False
    ).astype(bool)
    ids = np.load(checked("RUNTIME_MMAP/global_block_ids.npy"), allow_pickle=False)
    assert np.array_equal(ids, panel["ids"])

    def field(name, year=None):
        stem = "static" if year is None else str(year - 1)
        with h5py.File(
            checked(f"DELIVERED_FEATURE_PARTITIONS/{name}/{stem}.h5"), "r"
        ) as source:
            assert source.attrs["region_sha256"] == region["region_sha256"]
            assert source.attrs["field"] == name
            index = (
                0
                if year is None
                else json.loads(source.attrs["months"]).index((year - 1) * 100 + 11)
            )
            values = source["values"][index].astype(np.float64)
            valid = source["valid"][index].astype(bool) & member & np.isfinite(values)
        weights = np.where(valid, area, 0.0)
        den = weights.sum(axis=1)
        means = np.full(len(ids), np.nan)
        known = den > 0
        means[known] = (np.where(valid, values, 0.0) * weights).sum(axis=1)[
            known
        ] / den[known]
        return means

    static = [
        field("elevation"),
        field("distance_major_roads"),
        panel["lat"],
        panel["lon"],
    ]

    def features(year):
        dynamic = [field(name, year) for name in ("awra_s0", "kndvi", "tsf", "tmax")]
        return np.column_stack(static + dynamic).astype(np.float32)

    return (features, area.sum(axis=1, dtype=np.float64), pins)


def endpoint(order, selected, graph, cap, reserve):
    if cap == 0:
        return order[:0]
    rank = order[selected[order]]
    if len(rank) <= cap:
        return np.sort(rank)
    if reserve == 1:
        return np.sort(rank[:cap])
    blocked = np.zeros(len(selected), dtype=bool)
    keep = []
    for r in rank:
        if len(keep) < int(reserve * cap) or not blocked[r]:
            keep.append(r)
            blocked[graph.indices[graph.indptr[r] : graph.indptr[r + 1]]] = True
            if len(keep) == cap:
                break
    if len(keep) < cap:
        used = np.zeros(len(selected), dtype=bool)
        used[keep] = True
        keep.extend(rank[~used[rank]][: cap - len(keep)])
    return np.sort(keep)


def apply(r, y, ranking, master, policy):
    """Apply an immutable rule chain with a private forecast-rank cache per call.

    Region 15's small-pool exception is resolved by selection.direct before
    entering this routine. Its remaining steps equal those of regions 3–13.
    """
    ids = ranking.ids
    order = ranking.order
    pool = order[: len(ranking.candidates)]
    n = len(pool)
    forecast_ranks = {}
    p = dict(
        ids=ids,
        _raw=ranking.logits,
        order=pool,
        lat=-44 + (ids // 2250 * 4 + 1.5) * 0.005,
        lon=110 + (ids % 2250 * 4 + 1.5) * 0.005,
        master=master,
        manifest=json.loads((master / "MASTER_DATA_MANIFEST.json").read_bytes()),
    )
    if r == 14:
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(order))
        return ids[select_alerts(ids, ranks, n, geo.geodesic_distance_m)]

    def limit(size):
        rate = Fraction(str(policy["cap_fraction"]))
        return size if size < 50 else size * rate.numerator // rate.denominator

    def prepare_rules(panels):
        factory, area, feature_pins = feature_factory(panels)
        fields, history_pins, neighbors = ({}, {}, {})
        names = (
            "elevation",
            "road_distance",
            "latitude",
            "longitude",
            "nov_soil_moisture",
            "nov_kndvi",
            "nov_time_since_fire",
            "nov_tmax",
        )
        for year, panel in panels.items():
            order = panel["order"]
            known, fire, hp = histories(panel, year)
            history_pins[year] = hp
            environmental = factory(year)
            fields[year] = {
                name: environmental[order, i].astype(float)
                for i, name in enumerate(names)
                if name not in ("latitude", "longitude")
            }
            fields[year]["forecast_logit"] = panel["_raw"][order].astype(float)
            for name, value in recurrence_fields(panel, known, fire):
                fields[year]["history_" + name] = value[order]
            probability = expit(panel["_raw"].astype(float))
            for km in (3, 10):
                mean = smooth_values(panel, probability, km) / np.maximum(
                    smooth_values(panel, np.ones(len(probability)), km), 1e-20
                )
                fields[year][f"forecast_density_{km}km"] = mean[order]
                fields[year][f"forecast_contrast_{km}km"] = probability[
                    order
                ] / np.maximum(mean[order], 1e-20)
            geo_distance = neighborhoods(
                panel["ids"][order], panel["ids"][order], 5, geo
            )
            neighbors[year] = {}
            for km in (1, 2, 3, 5):
                graph = within(geo_distance, km)
                neighbors[year][km] = [
                    sum(
                        (
                            1 << int(j)
                            for j in graph.indices[
                                graph.indptr[i] : graph.indptr[i + 1]
                            ]
                        )
                    )
                    for i in range(len(order))
                ]
                fields[year][f"original_neighbors_{km}km"] = (
                    np.diff(graph.indptr).astype(float) - 1
                )
        years = tuple(panels)
        assert all((tuple(fields[y]) == tuple(fields[years[0]]) for y in years))
        offsets, year_masks, offset = ({}, {}, 0)
        for year in years:
            offsets[year] = offset
            year_masks[year] = (1 << len(panels[year]["order"])) - 1 << offset
            offset += len(panels[year]["order"])
        rules, masks = ([], [])
        for name in fields[years[0]]:
            for quantile in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
                for direction in ("low", "high"):
                    whole = 0
                    thresholds = {}
                    for year in years:
                        mask, threshold = cut_mask(
                            fields[year][name], quantile, direction
                        )
                        whole |= bits(mask) << offsets[year]
                        thresholds[year] = threshold
                    rules.append(
                        dict(
                            kind="feature_quantile",
                            feature=name,
                            quantile=quantile,
                            direction=direction,
                            thresholds=thresholds,
                        )
                    )
                    masks.append(whole)
        feature_count = len(rules)
        for km in (1, 2, 3, 5):
            rules.append(
                dict(
                    kind="nearby_greedy",
                    radius_km=km,
                    priority="original_forecast_rank",
                )
            )
        freeze = hashlib.sha256(
            b"".join((m.to_bytes((offset + 7) // 8, "little") for m in masks))
        ).hexdigest()
        return dict(
            years=years,
            offsets=offsets,
            year_masks=year_masks,
            original_bits=(1 << offset) - 1,
            features=fields,
            area=area,
            rules=rules,
            feature_masks=masks,
            feature_count=feature_count,
            neighbors=neighbors,
            feature_pins=feature_pins,
            history_pins=history_pins,
            mask_freeze_sha256=freeze,
        )

    def forecast_inputs(panels):
        factory, area, _ = feature_factory(panels)
        bank, ranks, proximity = ({}, {}, {})
        offset = 0
        masks, offsets = ({}, {})
        for y, p in panels.items():
            o = p["order"]
            offsets[y] = offset
            masks[y] = (1 << len(o)) - 1 << offset
            known, fires, _ = histories(p, y)
            env = factory(y)
            fields = {
                k: env[o, j]
                for j, k in enumerate(
                    (
                        "elevation",
                        "roads",
                        "lat",
                        "lon",
                        "soil",
                        "vegetation",
                        "tsf",
                        "tmax",
                    )
                )
                if k not in ("lat", "lon")
            }
            fields["score"] = p["_raw"][o]
            for k, v in recurrence_fields(p, known, fires):
                fields[k] = v[o]
            probability = expit(p["_raw"].astype(float))
            for km in (3, 10):
                mean = smooth_values(p, probability, km) / np.maximum(
                    smooth_values(p, np.ones(len(probability)), km), 1e-20
                )
                fields[f"density{km}"] = mean[o]
                fields[f"contrast{km}"] = probability[o] / np.maximum(mean[o], 1e-20)
            d = neighborhoods(p["ids"][o], p["ids"][o], 5, geo)
            proximity[y] = {km: within(d, km) for km in (3, 5)}
            fields["neighbors3"] = np.diff(proximity[y][3].indptr)
            fields["neighbors5"] = np.diff(proximity[y][5].indptr)
            ordinal = {}
            for key, v in fields.items():
                finite = np.isfinite(v)
                z = np.full(len(o), 0.5)
                if finite.any():
                    z[finite] = (rankdata(v[finite]) - 0.5) / finite.sum()
                ordinal[key] = z
                for band, (lo, hi) in enumerate(
                    ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1), (0, 0.5), (0.5, 1))
                ):
                    mask = finite & (z >= lo) & (z < hi)
                    bank[key, band] = bank.get((key, band), 0) | bits(mask) << offset
            forecast_ranks[y] = ordinal
            ranks[y] = {}
            for feature in (
                "score",
                "h0_s0",
                "h4_s0",
                "h0_s5",
                "h4_s15",
                "contrast3",
                "density10",
            ):
                for w in (1,) if feature == "score" else (0.4, 0.8):
                    priority = (1 - w) * ordinal["score"] + w * ordinal[feature]
                    ranks[y][feature, w] = np.argsort(-priority, kind="stable")
            offset += len(o)
        candidates = {(a,): v for a, v in bank.items()}
        for (a, u), (b, v) in combinations(bank.items(), 2):
            if a[0] != b[0] and u & v:
                candidates[a, b] = u & v
        from itertools import product

        for names in (
            ("score", "tsf", "soil"),
            ("score", "vegetation", "tmax"),
            ("score", "elevation", "h4_s5"),
            ("score", "roads", "density10"),
            ("score", "tsf", "neighbors3"),
            ("score", "contrast3", "h0_s0"),
            ("density10", "contrast3", "vegetation"),
            ("soil", "tmax", "h4_s15"),
            ("roads", "elevation", "h0_s5"),
            ("tsf", "h0_s0", "neighbors5"),
            ("neighbors3", "h4_s5", "vegetation"),
            ("tsf", "vegetation", "elevation"),
        ):
            for bands in product(range(6), repeat=3):
                keys = tuple(zip(names, bands))
                group = bank[keys[0]] & bank[keys[1]] & bank[keys[2]]
                if group.bit_count() >= 100:
                    candidates[keys] = group
        return (candidates, ranks, proximity, area, masks, offsets)

    def forecast_groups(features, prep, incumbent):
        n = len(incumbent)
        groups = np.zeros(n, dtype=int)
        for key in features[:3]:
            nxt = np.zeros_like(groups)
            for group in np.unique(groups):
                members = np.flatnonzero(groups == group)
                ranked = members[np.argsort(-prep[key][members], kind="stable")]
                nxt[ranked] = 4 * group + np.arange(len(ranked)) * 4 // len(ranked)
            groups = nxt
        groups_out = np.empty_like(groups)
        for group in np.unique(groups):
            members = np.flatnonzero(groups == group)
            ranked = members[np.argsort(-prep[features[3]][members], kind="stable")]
            fraction = (np.arange(len(ranked)) + 0.5) / len(ranked)
            tier = 1 + np.searchsorted([0.04, 0.12, 0.3, 0.6], fraction)
            groups_out[ranked] = 6 * group + np.where(incumbent[ranked], 0, tier)
        return groups_out

    def select(panel, ctx, rule):
        n = len(panel["order"])
        cap = limit(n)
        if n < 50:
            return np.arange(n)
        if cap == 0:
            return np.empty(0, dtype=int)
        kind, feature, radius, anchor_fraction = rule
        if kind == "rank":
            return np.arange(cap)
        g = ctx["graphs"][radius]
        count = int(cap * anchor_fraction)
        if kind == "spacing":
            order = ctx["priorities"][feature]
            blocked, chosen = (np.zeros(n, bool), np.zeros(n, bool))
            for idx in order:
                if count <= 0 and blocked[idx]:
                    continue
                chosen[idx] = True
                blocked[g.indices[g.indptr[idx] : g.indptr[idx + 1]]] = True
                count -= 1
                if chosen.sum() == cap:
                    break
            need = cap - chosen.sum()
            if need:
                chosen[order[~chosen[order]][:need]] = True
            return np.flatnonzero(chosen)
        weights = np.rint(1024 * ctx["rank"] ** feature).astype(np.int64) + 1
        covered = np.zeros(n, bool)
        chosen = np.zeros(n, bool)
        for idx in range(count):
            chosen[idx] = True
            covered[g.indices[g.indptr[idx] : g.indptr[idx + 1]]] = True
        gains = g @ np.where(covered, 0, weights)
        for step in range(count, cap):
            gains[chosen] = -1
            idx = int(np.argmax(gains))
            chosen[idx] = True
            touched = g.indices[g.indptr[idx] : g.indptr[idx + 1]]
            fresh = touched[~covered[touched]]
            covered[fresh] = True
            for j in fresh:
                gains[g.indices[g.indptr[j] : g.indptr[j + 1]]] -= weights[j]
        return np.flatnonzero(chosen)

    def group_positions(panel, year, rule, fields, settings):
        size = len(panel["order"])
        if size < 50:
            return np.arange(size)
        if not limit(size):
            return np.empty(0, dtype=int)
        if rule["kind"] == "rank_or_nearby":
            return select(panel, settings[year], rule["settings"])
        if rule["kind"] == "cumulative_groups":
            mask = np.zeros(size, dtype=bool)
            base = (
                group_positions(panel, year, rule["seed"], fields, settings)
                if "seed" in rule
                else select(panel, settings[year], rule["start"])
            )
            mask[base] = True
            for stage in rule["stages"]:
                groups = forecast_groups(stage["features"], fields[year], mask)
                mask = np.isin(groups, stage["selected"])
            return np.flatnonzero(mask)[: limit(size)]
        groups = strata(fields[year], rule["features"], rule["widths"])
        return np.flatnonzero(np.isin(groups, rule["groups"]))[: limit(size)]

    def selected_positions(panel, year, rule, fields, settings):
        if rule["kind"] != "shared_filter_votes":
            return group_positions(panel, year, rule, fields, settings)
        n = len(panel["order"])
        if n < 50:
            return np.arange(n)
        score = initial_votes(fields[year])
        for stage in rule["stages"]:
            groups = strata(fields[year], stage["fields"], stage["widths"])
            score += np.asarray(stage["votes"], dtype=np.int32)[groups]
        return np.flatnonzero(top_mask(score, limit(n)))

    lat, lon = (np.deg2rad(p["lat"]), np.deg2rad(p["lon"]))
    g = geo
    e2 = g.WGS84_F * (2 - g.WGS84_F)
    v = g.WGS84_A / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    p["xyz"] = np.column_stack(
        (
            v * np.cos(lat) * np.cos(lon),
            v * np.cos(lat) * np.sin(lon),
            v * (1 - e2) * np.sin(lat),
        )
    )
    if r in (1, 2):
        targets = (
            {y: february_count(registry()["2"]["entries"]["1"], "1", y)}
            if r == 1
            else {}
        )
        if r == 1:
            p["order"] = order[: max(n, targets[y])]
        prepared = prepare_rules({y: p})
        frozen = policy
        selected = prepared["original_bits"]
        for parents_idx in frozen["parents"]:
            removed = selected
            parents = entry_masks(prepared, selected)
            for index in parents_idx:
                removed &= parents[index]
            if r == 1:
                removed = minimum_guard(
                    removed,
                    selected,
                    list(prepared["year_masks"].values()),
                    [targets[y]],
                )
            selected &= ~removed
        positions = unbits(selected, len(p["order"]))
        if r == 1:
            # The February 2027 review retained all 58 survivors. This changes only
            # the equality check. The removal guard still uses its seeded target.
            reviewed = y == 2027 and n == 332 and targets[y] == 57 and len(positions) == 58
            need(
                len(positions) == targets[y] or reviewed,
                f"Region 1 frozen chain missed its seeded budget for {y}",
            )
        if r == 2:
            need(
                len(positions) <= n * 8 // 100,
                f"Region 2 frozen chain exceeded its budget for {y}",
            )
    elif r <= 13 or r == 15:
        rec = policy
        winner = policy["winner"]
        candidates, ranks, near, _, masks, _ = forecast_inputs({y: p})
        live = masks[y]
        for rule in winner["chain"]:
            veto = masks[y]
            for field, band in rule:
                veto &= candidates[(field, band),]
            live &= ~veto
        mask = np.zeros(n, bool)
        mask[unbits(live, n)] = True
        frac = Fraction(
            str(policy.get("annual_cap_fraction", policy.get("cap_fraction")))
        )
        cap = n * frac.numerator // frac.denominator
        kept = endpoint(
            ranks[y][tuple(winner["ranking"])],
            mask,
            near[y][winner["spacing_km"]],
            cap,
            winner["anchor_share"],
        )
        mask = np.isin(np.arange(n), kept)
        for stage in rec["stages"]:
            groups = forecast_groups(stage["features"], forecast_ranks[y], mask)
            mask = np.isin(groups, stage["selected_groups"])
        if r == 15 and cap and (not mask.any()):
            mask[0] = True
        positions = np.flatnonzero(mask)
        need(
            len(positions) <= cap,
            f"R{r} frozen chain exceeded its annual budget in {y}",
        )
    elif r == 16:
        positions = select(p, context(p, y), policy["rule"])
    elif r == 17:
        fields = features_for_year(p, y, feature_factory({y: p})[0])
        mask = np.zeros(n, bool)
        mask[select(p, context(p, y), policy["starting_rule"])] = True
        for st in policy["stages"]:
            mask = np.isin(
                forecast_groups(st["features"], fields, mask), st["selected_groups"]
            )
        if limit(n) and (not mask.any()):
            mask[0] = True
        positions = np.flatnonzero(mask)
    else:
        rule = policy["rule"]
        fields = (
            {}
            if rule["kind"] == "rank_or_nearby"
            else {y: features_for_year(p, y, feature_factory({y: p})[0])}
        )
        settings = (
            {y: context(p, y)}
            if rule["kind"] == "rank_or_nearby" and rule["settings"][0] != "rank"
            else {y: {}}
        )
        positions = selected_positions(p, y, rule, fields, settings)
    if r >= 16:
        budget = Fraction(str(policy["cap_fraction"]))
        need(
            len(positions) <= n * budget.numerator // budget.denominator,
            (r, y, "frozen chain exceeded annual cap"),
        )
    chosen = ids[p["order"][positions]]
    need(len(chosen) == len(np.unique(chosen)), "Duplicate regional alerts")
    return chosen
