"""Build January–November national alert scores from pre-outcome regional runs."""

import math
import sys
from pathlib import Path

import numpy as np
from merge import merge
from scipy.spatial import cKDTree
from scipy.stats import rankdata

# February and March use the smaller production panel. Three further months
# assign exactly zero weight to both fields, including in the group split.
ACTIVITY_ONLY = (2, 3)
NEEDS_FEATURES = (1, 4, 6, 7, 10, 11)
WIDTH = 2250


def percentiles(raw):
    """Rank each continuous column over finite values in the whole national union."""
    values = np.asarray(raw, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] != 8
        or not np.isin(values[:, 7], (0, 1)).all()
    ):
        raise ValueError("Expected eight national columns ending in binary agreement")
    result = np.full(values.shape, 0.5, dtype=np.float64)
    for j, column in enumerate(values[:, :7].T):
        present = np.isfinite(column)
        n = present.sum()
        if n:
            result[present, j] = (rankdata(column[present], method="average") - 0.5) / n
    result[:, 7] = values[:, 7]
    return result


def _area_km2(latitude):
    """WGS84 strip integral in the original order of operations to preserve ties."""
    radius_m = 6378137.0
    flattening = 1 / 298.257223563
    e2 = flattening * (2 - flattening)
    e = np.sqrt(e2)

    def integral(lat):
        u = np.sin(np.deg2rad(lat))
        return u / (2 * (1 - e2 * u * u)) + np.arctanh(e * u) / (2 * e)

    scale = radius_m * radius_m * (1 - e2) * np.deg2rad(0.005)
    return scale * (integral(latitude + 0.0025) - integral(latitude - 0.0025)) / 1e6


def _weighted(values, valid, area):
    """The two fields can have different sets of observed member cells."""
    valid = valid & np.isfinite(values)
    weights = np.where(valid, area, 0.0)
    total = weights.sum(axis=1)
    return np.divide(
        (np.where(valid, values, 0.0) * weights).sum(axis=1),
        total,
        out=np.full(len(values), np.nan),
        where=total > 0,
    )


class _Fields:
    """Read only the required Step 5 dates and fragments of selected blocks."""

    def __init__(self, directory, month, year, labels):
        repo = Path(__file__).resolve().parents[1]
        for step in (
            "03_spatial_preparation",
            "06_feature_preprocessing",
            "09_regional_policies",
        ):
            folder = str(repo / step)
            if folder not in sys.path:
                sys.path.insert(0, folder)
        from definitions import GRID
        from forecast_inputs import regions
        from geometry import coordinates
        from preprocessing_inputs import FeatureRun

        run = self.run = FeatureRun(directory)
        if run.year != year or run.mode not in ("forecast", "both"):
            raise ValueError(
                "Expected Step 5 forecast or combined features for the same year"
            )
        if tuple(run.manifest["grid"]) != GRID:
            raise ValueError("Expected the national 500 m grid in Step 5")
        self.area = _area_km2(coordinates()[0])
        cutoff = run.window(month, year)[-1]
        t = run.manifest["dates"].index(cutoff)
        self.period = (slice(t, t + 1), [cutoff])
        self.regions = {r.label: r for r in run.select([month], None, "spatial")}
        reference = {r.label: r for r in regions(month)}
        for label in labels:
            r = self.regions.get(label)
            ref = reference.get(label)
            if (
                r is None
                or ref is None
                or r.index != ref.index
                or r.identity["map_sha256"] != ref.map_hash
            ):
                raise ValueError(f"Wrong Step 5 region layout for {label}")
        self.slope = month not in (1, 6) or (run.root / "features/slope.nc").is_file()

    def read(self, label, domain, take):
        from spatial_features import _SLOTS, _spans

        with self.run.reader(self.regions[label], self.run.year) as source:
            if not np.array_equal(source._ids, domain):
                raise ValueError(
                    f"Different forecast and Step 5 block IDs for region {label}"
                )
            ids = domain[take]
            member = (source._bits[take, None] & _SLOTS) != 0
            spans = tuple(_spans(source._positions[take]))
            rows = (ids[:, None] // WIDTH) * 4 + np.arange(16) // 4
            area = self.area[rows]
            fields = {f.name: f for f in source._fields}

            def extract(name, dtype, period):
                values = np.full((len(ids), 1, 16), np.nan, dtype=dtype)
                valid = np.empty(values.shape, dtype=bool)
                # The Step 5 reader intersects field validity with regional membership.
                source._read(
                    fields[name], spans, ids, member, values, valid, history=period
                )
                return _weighted(values[:, 0].astype(float), valid[:, 0], area)

            rain = extract("precipitation", np.float32, self.period)
            slope = (
                extract("slope", np.float64, None)
                if self.slope
                else np.full(len(ids), np.nan)
            )
            return -rain, slope


def _regional(month, year, label, forecast, selected, fields):
    ranking = forecast.ranking
    domain = np.asarray(ranking.ids)
    mean = float(ranking.mean)
    cutoff = (year - 1) * 100 + month + 9 if month < 4 else year * 100 + month - 3
    activity = forecast.activity
    if (
        activity["year"] != year
        or activity["input_cutoff"] != cutoff
        or activity["training_end"] != (year - 1) * 100 + month
        or activity["distribution"]["mean"] != mean
        or not np.isfinite(mean)
        or mean < 0
    ):
        raise ValueError(f"Incompatible activity forecast for region {label}")
    if domain.ndim != 1 or domain.dtype.kind not in "iu" or not len(domain):
        raise ValueError(f"Invalid forecast domain for region {label}")
    order = np.argsort(domain)
    ordered = domain[order]
    pos = np.searchsorted(ordered, selected)
    if (
        np.any(ordered[1:] == ordered[:-1])
        or np.any(pos >= len(domain))
        or not np.array_equal(ordered[pos], selected)
    ):
        raise ValueError(
            f"Selection outside forecast domain or repeated ID for region {label}"
        )
    take = order[pos]
    values = np.full((len(selected), 5), np.nan)
    strength = max(0.05, mean)
    if month in ACTIVITY_ONLY:
        values[:, 1] = np.log(strength / len(domain))
        return values

    logits = np.asarray(ranking.logits, dtype=np.float64)
    if logits.shape != domain.shape or not np.isfinite(logits).all():
        raise ValueError(f"Invalid spatial logits for region {label}")
    # Normalise on every regional fragment, even those absent from both alert lists.
    # The release clips the exponent in the denominator only.
    shifted = 0.65 * (logits - logits.max())
    values[:, 0] = (
        np.log(strength)
        + shifted[take]
        - np.log(np.exp(np.clip(shifted, -50, 0)).sum())
    )
    values[:, 1] = math.log(strength / len(domain))
    values[:, 2] = logits[take]
    if fields is not None:
        values[:, 3], values[:, 4] = fields.read(label, domain, take)
    return values


def build(month, year, branches, forecasts, features_dir=None):
    """Return (n, 8) float64 scores in ascending order of distinct global block IDs.

    Each external region label maps to its Step 9 (original, policy) ID arrays
    and to its validated Step 7/8 Forecast. Only a region actually contributing
    a block can supply its scores. National completeness is checked by the CLI.
    """
    if month not in range(1, 12) or not branches or set(branches) != set(forecasts):
        raise ValueError(
            "Expected matching regional branches and forecasts for January–November"
        )
    union = merge(branches)
    ids = union.ids
    if not len(ids):
        return np.empty((0, 8), dtype=np.float64)
    if features_dir is None and month in NEEDS_FEATURES:
        raise ValueError(f"Step 5 forecast features required for month {month}")
    fields = None
    if features_dir is not None and month not in ACTIVITY_ONLY:
        fields = _Fields(features_dir, month, year, branches)

    raw = np.full((len(ids), 8), np.nan)
    for label, (o, p) in branches.items():
        selected = np.union1d(
            np.asarray(o, dtype=np.int64), np.asarray(p, dtype=np.int64)
        )
        if not len(selected):
            continue
        loc = np.searchsorted(ids, selected)
        values = _regional(month, year, label, forecasts[label], selected, fields)
        # At a boundary the maxima may come from different contributing regions.
        raw[loc, :5] = np.fmax(raw[loc, :5], values)

    rc = np.column_stack(np.divmod(ids, WIDTH))
    for column, source in ((5, rc[union.policy]), (6, rc)):
        # Closed 5 x 5 window, including the centre when present in the source.
        raw[:, column] = cKDTree(source).query_ball_point(
            rc, 2, p=np.inf, return_length=True
        )
    raw[:, 7] = union.model & union.policy
    scores = percentiles(raw)
    if month in ACTIVITY_ONLY:
        scores[:, [0, 2, 3, 4]] = 0.0
    return scores
