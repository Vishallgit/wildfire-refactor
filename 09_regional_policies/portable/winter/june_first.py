import geodesic as geo
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

from .common import check, need, read, receipt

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
CATEGORIES = ("vegetation", "iwashashi", "pyroregion")


def stats(x, v, m, a):
    ok = v & m[..., None] & np.isfinite(x)
    w = np.where(ok, a[..., None], 0.0)
    den = w.sum(axis=-2, dtype=np.float64)
    value = np.divide(
        (w * np.where(ok, x, 0)).sum(axis=-2, dtype=np.float64),
        den,
        out=np.full(den.shape, np.nan),
        where=den > 0,
    )
    sd = np.sqrt(
        np.divide(
            (w * np.where(ok, x - value[..., None, :], 0) ** 2).sum(
                axis=-2, dtype=np.float64
            ),
            den,
            out=np.full(den.shape, np.nan),
            where=den > 0,
        )
    )
    total = np.where(m, a, 0).sum(-1, dtype=np.float64)[..., None]
    return value, sd, den / total


def mean(x):
    ok = np.isfinite(x)
    n = ok.sum(1)
    return np.divide(
        np.where(ok, x, 0).sum(1), n, out=np.full(n.shape, np.nan), where=n > 0
    )


def frequency(labels):
    known = (labels >= 0).sum(axis=0)
    positives = (labels == 1).sum(axis=0)
    freq = np.divide(
        positives, known, out=np.full(known.shape, np.nan), where=known > 0
    )
    return freq, known, positives


def select_features(MASTER, ranking, year):
    fr = receipt(MASTER, 6, year)
    manifest = read(check(MASTER / "MASTER_DATA_MANIFEST.json", fr["source_identity"]))
    runtime = read(
        check(MASTER / manifest["runtime_receipt"]["path"], manifest["runtime_receipt"])
    )
    records = {r["path"]: r for r in runtime["files"]}

    def load(name):
        rel = f"RUNTIME_MMAP/{name}.npy"
        return np.load(
            check(MASTER / rel, records[rel]), mmap_mode="r", allow_pickle=False
        )

    ids = load("global_block_ids")
    member = load("member_mask")
    area = load("area_km2")
    numeric = load("numeric_statics")
    nv = load("numeric_valid")
    cat = load("categorical_statics")
    cv = load("categorical_valid")
    assert len(ids) == 67674 and member.shape == area.shape == (67674, 16)
    total = np.where(member, area, 0).sum(1)
    assert np.isfinite(total).all() and (total > 0).all()
    static, sd, nfrac = stats(numeric, nv, member, area)
    static_names = [f"{n}__mean" for n in NUMERIC] + [
        f"{n}__native_sd" for n in NUMERIC
    ]
    static_list = [static, sd]
    vocab = {}
    for j, name in enumerate(CATEGORIES):
        ok = cv[:, :, j] & member
        w = np.where(ok, area, 0)
        den = w.sum(1)
        codes = np.unique(cat[:, :, j][ok])
        vocab[name] = codes.tolist()
        f = np.column_stack(
            [
                np.divide(
                    (w * (cat[:, :, j] == v)).sum(1),
                    den,
                    out=np.full(len(ids), np.nan),
                    where=den > 0,
                )
                for v in codes
            ]
        )
        mode = np.where(
            den > 0, codes[np.argmax(np.nan_to_num(f, nan=-1), axis=1)], np.nan
        )
        entropy = -np.nansum(
            np.where(f > 0, f * np.log(np.where(f > 0, f, 1)), 0), axis=1
        )
        entropy[den == 0] = np.nan
        static_list.extend([mode[:, None], entropy[:, None], f])
        static_names.extend(
            [name + "__native_mode", name + "__entropy"]
            + [name + f"__frac_{int(c)}" for c in codes]
        )
    staticX = np.concatenate(static_list, axis=1)
    cache = {}
    scores = ranking.logits
    assert np.array_equal(ranking.ids, ids) and np.isfinite(scores).all()
    k = len(ranking.candidates)
    order = ranking.order[:k]
    months = fr["fold"]["forecast_sources"]

    raw = np.empty((k, 24, 22), float)
    support = np.empty(raw.shape, np.float32)
    for sy in sorted(set(m // 100 for m in months)):
        if sy not in cache:
            cache[sy] = (load(f"values_{sy}"), load(f"validity_{sy}"))
    for start in range(0, k, 1024):
        stop = min(k, start + 1024)
        ix = order[start:stop]
        mm = np.asarray(member[ix])
        aa = np.asarray(area[ix])
        for t, month in enumerate(months):
            sy = month // 100
            ti = runtime["year_months"][str(sy)].index(month)
            va, bits = cache[sy]
            x = np.asarray(va[ix, ti])
            packed = np.asarray(bits[ix, ti])
            valid = (packed[:, :, None] >> np.arange(22, dtype=np.uint32) & 1).astype(
                bool
            )
            assert np.array_equal(valid, np.isfinite(x)) and not np.any(
                valid & ~mm[:, :, None]
            )
            raw[start:stop, t], _, support[start:stop, t] = stats(x, valid, mm, aa)
    chunks = [staticX[order]]
    fn = list(static_names)
    for j, name in enumerate(MONTHLY):
        a = raw[:, :, j]
        s = support[:, :, j]
        chunks.append(a[:, ::-1])
        fn.extend([name + f"__raw_lag{i:02d}" for i in range(24)])
        summaries = np.column_stack(
            [
                mean(a[:, :12]),
                mean(a[:, 12:]),
                mean(a[:, 21:]),
                mean(a[:, 18:21]),
                mean(a[:, 21:]) - mean(a[:, 18:21]),
                a[:, 23] - a[:, 11],
                mean(a[:, 18:]),
                mean(a),
            ]
        )
        chunks.append(summaries)
        fn.extend(
            [
                name + "__" + n
                for n in (
                    "older12_mean",
                    "latest12_mean",
                    "latest3_mean",
                    "previous3_mean",
                    "latest3_minus_previous3",
                    "latest_minus_previous_year",
                    "last6_mean",
                    "last24_mean",
                )
            ]
        )
        strict = np.column_stack(
            [
                np.where(s[:, 23] >= 0.9, a[:, 23], np.nan),
                np.where(np.all(s[:, 21:] >= 0.9, axis=1), mean(a[:, 21:]), np.nan),
                np.where(np.all(s[:, 12:] >= 0.9, axis=1), mean(a[:, 12:]), np.nan),
                np.where(
                    np.all(s[:, 21:] >= 0.9, axis=1)
                    & np.all(s[:, 9:12] >= 0.9, axis=1),
                    mean(a[:, 21:]) - mean(a[:, 9:12]),
                    np.nan,
                ),
            ]
        )
        chunks.append(strict)
        fn.extend(
            [
                "prior90complete__" + name + "__" + n
                for n in ("latest", "recent3", "annual12", "recent3_yoy")
            ]
        )
    chunks.extend(
        [
            scores[order, None],
            ((rankdata(scores, method="average") - 0.5) / len(ids))[order, None],
        ]
    )
    fn.extend(["model_C__raw_logit", "model_C__full_G_percentile_rank"])
    X = np.concatenate(chunks, axis=1).astype(np.float32)
    hist_names = [
        "history_june__known_count",
        "history_june__positive_count",
        "history_june__frequency",
        "history_june__known_fraction",
        "history_june__recent3_frequency",
        "history_june__recent3_known_count",
        "history_june__recent5_frequency",
        "history_june__recent5_known_count",
        "history_june__recent10_frequency",
        "history_june__recent10_known_count",
        "history_june__previous_year_fire",
        "history_june__ever_positive",
        "history_june__years_since_last_positive",
        "history_june__recent3_minus_previous3_frequency",
    ]
    domain = ids
    ids = domain[order]
    y = year
    pos = order
    authoritative = {r["path"]: r for r in manifest["authoritative_files"]}
    seasons = list(range(2004, y))
    rows = []
    for s in seasons:
        assert s * 100 + 6 < y * 100 + 3
        rel = f"HISTORICAL_TARGET_STORE/monthly/{s * 100 + 6}.npz"
        path = check(MASTER / rel, authoritative[rel])
        with np.load(path, allow_pickle=False) as pack:
            labels = pack["strict_label"]
            assert labels.shape == domain.shape and set(np.unique(labels)) <= {-1, 0, 1}
            rows.append(labels[pos])
    labels = np.stack(rows)
    freq, known, positives = frequency(labels)
    columns = [known, positives, freq, known / len(seasons)]
    for width in (3, 5, 10):
        f, k, _ = frequency(labels[-width:])
        columns.extend([f, k])
    previous = np.where(labels[-1] >= 0, labels[-1], np.nan)
    ever = np.where(known > 0, positives > 0, np.nan)
    last = np.max(np.where(labels == 1, np.asarray(seasons)[:, None], -1), axis=0)
    since = np.where(last >= 2004, y - last, np.nan)
    recent, _, _ = frequency(labels[-3:])
    prior, _, _ = frequency(labels[-6:-3])
    columns.extend([previous, ever, since, recent - prior])
    hx = np.column_stack(columns).astype(np.float32)
    return domain, ids, scores, np.column_stack((X, hx)), fn + hist_names


DYNAMIC_NAMES = (
    "dyn10__exclusive_model_locations",
    "dyn10__multi_covered_model_locations",
    "dyn10__multi_covered_fraction",
    "dyn10__surviving_alert_neighbors",
    "dyn10__stronger_survivor_count",
    "dyn10__has_stronger_survivor",
    "dyn10__local_priority_percentile",
    "dyn10__unique_coverage_fraction",
)
TYPE = "shared_feature_partition_v1"


def coords(ids):
    ids = np.asarray(ids)
    return (-44 + (ids // 2250 * 4 + 1.5) * 0.005, 110 + (ids % 2250 * 4 + 1.5) * 0.005)


class RedundancyIndex:
    """Sparse domain-to-original-candidate geometry, with no observed labels."""

    names = DYNAMIC_NAMES

    def __init__(self, domain_ids, candidate_ids, scores, coverage, metadata=None):
        self.domain_ids = np.asarray(domain_ids, dtype=np.int64)
        self.candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
        self.scores = np.asarray(scores, dtype=np.float64)
        if len(np.unique(self.domain_ids)) != len(self.domain_ids) or len(
            np.unique(self.candidate_ids)
        ) != len(self.candidate_ids):
            raise ValueError("Domain and candidate IDs must be unique")
        if (
            self.scores.shape != self.candidate_ids.shape
            or not np.isfinite(self.scores).all()
        ):
            raise ValueError("One finite frozen raw score is required per candidate")
        self.coverage = csr_matrix(coverage, dtype=np.int32)
        self.coverage.sum_duplicates()
        self.coverage.sort_indices()
        if self.coverage.shape != (
            len(self.domain_ids),
            len(self.candidate_ids),
        ) or not np.all(self.coverage.data == 1):
            raise ValueError("Coverage must be a binary domain-by-candidate matrix")
        order = np.argsort(self.domain_ids)
        pos = np.searchsorted(self.domain_ids[order], self.candidate_ids)
        if np.any(pos == len(order)) or not np.array_equal(
            self.domain_ids[order][pos], self.candidate_ids
        ):
            raise ValueError("Candidates must belong to frozen domain")
        self.candidate_domain_rows = order[pos]
        self.neighbors = self.coverage[self.candidate_domain_rows].tocsr()
        if not np.all(self.neighbors.diagonal() == 1):
            raise ValueError("Every original alert must cover its own centre")
        coo = self.neighbors.tocoo()
        stronger = (self.scores[coo.col] > self.scores[coo.row]) | (
            self.scores[coo.col] == self.scores[coo.row]
        ) & (self.candidate_ids[coo.col] < self.candidate_ids[coo.row])
        self.stronger = csr_matrix(
            (
                np.ones(int(stronger.sum()), dtype=np.int32),
                (coo.row[stronger], coo.col[stronger]),
            ),
            shape=self.neighbors.shape,
        )
        self.coverage_transpose = self.coverage.T.tocsr()
        self.coverable_counts = (
            np.asarray(self.coverage.sum(axis=0)).ravel().astype(np.int32)
        )
        self.metadata = dict(metadata or {})

    def _mask(self, survivors):
        mask = np.asarray(survivors)
        if mask.shape != self.candidate_ids.shape or mask.dtype.kind != "b":
            raise ValueError("Survivors must be an original-pool boolean vector")
        return mask

    def current_features(self, survivors):
        mask = self._mask(survivors)
        ix = np.flatnonzero(mask)
        active = mask.astype(np.int32)
        coverage_count = self.coverage @ active
        exclusive = (self.coverage_transpose @ (coverage_count == 1).astype(np.int32))[
            ix
        ]
        multi = (self.coverage_transpose @ (coverage_count >= 2).astype(np.int32))[ix]
        neighbors = (self.neighbors @ active)[ix]
        stronger = (self.stronger @ active)[ix]
        denominator = self.coverable_counts[ix]
        assert np.array_equal(exclusive + multi, denominator)
        local = np.ones(len(ix), dtype=np.float64)
        np.divide(stronger, neighbors - 1, out=local, where=neighbors > 1)
        local = np.where(neighbors > 1, 1 - local, 1)
        values = np.column_stack(
            (
                exclusive,
                multi,
                multi / denominator,
                neighbors,
                stronger,
                stronger > 0,
                local,
                exclusive / denominator,
            )
        ).astype(np.float32)
        return (ix, values)

    def model_coverage_loss(self, survivors, removal):
        """Joint group geometry diagnosis; no individual-redundancy shortcut."""
        current = self._mask(survivors)
        remove = self._mask(removal)
        if np.any(remove & ~current):
            raise ValueError("Removal must be a subset of current survivors")
        before = self.coverage @ current.astype(np.int32)
        after = self.coverage @ (current & ~remove).astype(np.int32)
        return int(((before > 0) & (after == 0)).sum())

    def stronger_after_group(self, survivors, removal):
        """Return removed original indices and their stronger remaining counts.

        This is an optional outcome-free group diagnostic, not an implicit
        policy guard; it never changes a proposed removal set.
        """
        current = self._mask(survivors)
        remove = self._mask(removal)
        if np.any(remove & ~current):
            raise ValueError("Removal must be a subset of current survivors")
        ix = np.flatnonzero(remove)
        return (ix, (self.stronger @ (current & ~remove).astype(np.int32))[ix])


def build_index(
    domain_ids,
    candidate_ids,
    scores,
    geodesic_function,
    radius_m=10000.0,
    metadata=None,
):
    domain = np.asarray(domain_ids, dtype=np.int64)
    ids = np.asarray(candidate_ids, dtype=np.int64)
    if radius_m != 10000.0:
        raise ValueError("Only the declared 10 km predictor is supported")
    if np.any(domain < 0) or np.any(domain >= 1750 * 2250):
        raise ValueError("Unexpected frozen grid ID")
    lookup = np.full(1750 * 2250, -1, dtype=np.int32)
    lookup[domain] = np.arange(len(domain), dtype=np.int32)
    dr_box, dc_box = np.mgrid[-7:8, -9:10].reshape(2, -1)
    all_rows, all_cols = ([], [])
    candidate_rows = ids // 2250
    for row in np.unique(candidate_rows):
        index = np.flatnonzero(candidate_rows == row)
        anchor = int(row) * 2250 + 1100
        nearby = (row + dr_box) * 2250 + 1100 + dc_box
        keep = geodesic_function(*coords(anchor), *coords(nearby)) <= radius_m + 1e-06
        dr, dc = (dr_box[keep], dc_box[keep])
        rr = row + dr[None, :]
        cc = ids[index, None] % 2250 + dc[None, :]
        good = (rr >= 0) & (rr < 1750) & (cc >= 0) & (cc < 2250)
        adjacent = rr * 2250 + cc
        hit = np.full(adjacent.shape, -1, dtype=np.int32)
        hit[good] = lookup[adjacent[good]]
        a, b = np.where(hit >= 0)
        all_rows.append(hit[a, b])
        all_cols.append(index[a].astype(np.int32))
    rows = np.concatenate(all_rows)
    cols = np.concatenate(all_cols)
    h = csr_matrix(
        (np.ones(len(rows), dtype=np.int32), (rows, cols)),
        shape=(len(domain), len(ids)),
    )
    return RedundancyIndex(domain, ids, scores, h, metadata)


def validate_policy(policy):
    if policy.get("policy_type") != TYPE:
        raise ValueError("Unexpected policy representation")
    if policy.get("feature_context") != "full_original_pool_once":
        raise ValueError("Features must be evaluated once on the full original pool")
    if policy.get("refill", False) or policy.get("terminal_score_cap") is not None:
        raise ValueError("Refill and terminal truncation are forbidden")
    names = policy["feature_names"]
    if (
        not names
        or len(names) != len(set(names))
        or (not all((isinstance(x, str) and x for x in names)))
    ):
        raise ValueError("Feature names must be unique strings")
    forbidden = {
        "lat",
        "lon",
        "latitude",
        "longitude",
        "year",
        "global_block_id",
        "block_id",
        "row",
        "col",
        "strict_label",
        "observed_fire",
    }
    if any((x.lower() in forbidden for x in names)):
        raise ValueError("IDs, year and target outcomes are not predictors")
    fills = np.asarray(policy["fill_values"], dtype=np.float32)
    if fills.shape != (len(names),) or not np.isfinite(fills).all():
        raise ValueError("Every feature needs one finite float32 fill value")
    tree = policy["tree"]
    required = {"feature_index", "threshold", "children_left", "children_right"}
    if set(tree) != required:
        raise ValueError("Tree schema must contain only the four declared arrays")
    feature = np.asarray(tree["feature_index"])
    left = np.asarray(tree["children_left"])
    right = np.asarray(tree["children_right"])
    threshold = np.asarray(tree["threshold"], dtype=np.float64)
    if (
        any((x.ndim != 1 for x in (feature, left, right, threshold)))
        or len({len(x) for x in (feature, left, right, threshold)}) != 1
        or (not len(feature))
    ):
        raise ValueError("Tree arrays must have equal nonzero length")
    if any((x.dtype.kind not in "iu" for x in (feature, left, right))):
        raise ValueError("Feature and child indices must be integers")
    count = len(feature)
    seen = set()
    leaves = set()
    stack = [(0, 0)]
    max_depth = 0
    while stack:
        node, depth = stack.pop()
        if node in seen or not 0 <= node < count:
            raise ValueError("Tree has a cycle, repeated child or invalid node")
        seen.add(node)
        max_depth = max(max_depth, depth)
        if depth > 64:
            raise ValueError("Unsupported tree depth")
        if left[node] == right[node] == -1:
            leaves.add(node)
        else:
            if (
                left[node] < 0
                or right[node] < 0
                or (not 0 <= feature[node] < len(names))
                or (not np.isfinite(threshold[node]))
            ):
                raise ValueError("Invalid internal tree node")
            stack.extend(((int(left[node]), depth + 1), (int(right[node]), depth + 1)))
    if len(seen) != count:
        raise ValueError("Unreachable tree node")
    chosen = policy["selected_leaf_ids"]
    if (
        any((isinstance(x, bool) or not isinstance(x, int) for x in chosen))
        or len(chosen) != len(set(chosen))
        or (not set(chosen) <= leaves)
    ):
        raise ValueError("Selected IDs must be unique actual leaf node IDs")
    return {
        "names": names,
        "fills": fills,
        "feature": feature.astype(np.int64),
        "left": left.astype(np.int64),
        "right": right.astype(np.int64),
        "threshold": threshold,
        "leaves": leaves,
        "selected": set(chosen),
        "max_depth": max_depth,
    }


def leaf_assignments(policy, matrix):
    """Manual vectorized tree traversal; no outcomes, IDs or model APIs."""
    model = validate_policy(policy)
    x = np.asarray(matrix, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(model["names"]):
        raise ValueError("Feature matrix width mismatch")
    x = np.where(np.isfinite(x), x, model["fills"][None, :]).astype(
        np.float32, copy=False
    )
    result = np.full(len(x), -1, dtype=np.int64)
    stack = [(0, np.arange(len(x), dtype=np.int64))]
    while stack:
        node, rows = stack.pop()
        if not len(rows):
            continue
        if node in model["leaves"]:
            result[rows] = node
            continue
        go_left = (
            x[rows, model["feature"][node]].astype(np.float64)
            <= model["threshold"][node]
        )
        stack.append((int(model["right"][node]), rows[~go_left]))
        stack.append((int(model["left"][node]), rows[go_left]))
    assert np.all(result >= 0)
    return result


def select_ids(policy, original_ids, matrix):
    ids = np.asarray(original_ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) != len(matrix)
        or (len(np.unique(ids)) != len(ids))
    ):
        raise ValueError("IDs must uniquely align with feature rows")
    leaf = leaf_assignments(policy, matrix)
    keep = np.isin(leaf, np.asarray(policy["selected_leaf_ids"], dtype=np.int64))
    return (ids[keep], leaf, keep)


def select(ranking, master, year, rule):
    domain, pool, scores, x, names = select_features(master, ranking, year)
    need(np.array_equal(pool, ranking.candidates), "June region 1 pool")
    index = build_index(
        domain, pool, scores[ranking.order[: len(pool)]], geo.geodesic_distance_m
    )
    ix, dyn = index.current_features(np.ones(len(pool), dtype=bool))
    need(
        np.array_equal(ix, np.arange(len(pool)))
        and names + list(DYNAMIC_NAMES) == rule["feature_names"],
        "June region 1 columns",
    )
    kept = select_ids(rule, pool, np.column_stack((x, dyn)))[0]
    need(len(kept) <= 2 * len(pool) // 5, "June region 1 exceeded the approved budget")
    return kept
