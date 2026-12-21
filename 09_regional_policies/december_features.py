"""Build the December policy columns from a Step 5 forecast and its Step 6 spatial fit."""

from pathlib import Path
import sys

import numpy as np

from december_policy import _ids, required_features


def _areas(ids, width):
    """Preserve the December WGS84 integration order at native cell centres."""
    rows = (ids // (width // 4))[:, None] * 4 + np.arange(16)[None, :] // 4
    latitude = np.round(-44.0 + rows * 0.005, 3)
    a = 6378137.
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    e = np.sqrt(e2)

    def primitive(u):
        return u / (2 * (1 - e2 * u * u)) + np.arctanh(e * u) / (2 * e)

    lo = np.sin(np.deg2rad(latitude - 0.0025))
    hi = np.sin(np.deg2rad(latitude + 0.0025))
    return a * a * (1 - e2) * np.deg2rad(0.005) * (primitive(hi) - primitive(lo)) / 1e6


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(denominator.shape, np.nan),
                     where=denominator > 0)


def _stats(x, valid, area):
    """Reduce the native-slot dimension, preserving the original field layout."""
    valid = valid & np.isfinite(x)
    weights = np.where(valid, area[..., None], 0.)
    den = weights.sum(-2, dtype=np.float64)
    mean = _ratio((weights * np.where(valid, x, 0.)).sum(-2, dtype=np.float64), den)
    delta = np.where(valid, x - mean[..., None, :], 0.)
    variance = _ratio((weights * delta**2).sum(-2, dtype=np.float64), den)
    return mean, np.sqrt(np.maximum(variance, 0.)), den


def _average(a):
    ok = np.isfinite(a)
    return _ratio(np.where(ok, a, 0).sum(0, dtype=np.float64), ok.sum(0))


def _history(x, keep, kind):
    """The high-coverage summaries require every contributing month to qualify."""
    values = np.where(keep, x.astype(np.float32), np.float32(np.nan))

    def avg(start, end):
        return np.stack([values[:, t] for t in range(start, end)]).mean(0)

    if kind == "sep":
        return values[:, 23]
    if kind == "recent3":
        return avg(21, 24)
    if kind == "annual12":
        return avg(12, 24)
    if kind == "recent3_yoy":
        return avg(21, 24) - avg(9, 12)
    raise ValueError(f"Unexpected December high-coverage summary {kind}")


def _columns(label, names, fields, raw, spatial, areas, vocab):
    """Evaluate released policy inputs without observations from the target period."""
    monthly, numeric, categories = (list(fields[k]) for k in
                                    ("monthly", "numeric_static", "categorical_static"))
    member = raw["member_mask"]
    areas = np.where(member, areas, 0.)
    total = areas.sum(1)
    valid = raw["monthly_valid"] & member[:, None, :, None]
    x, _, den = _stats(raw["monthly"], valid, areas[:, None, :])
    absolute = _stats(spatial["absolute"], valid, areas[:, None, :])[0]
    anomaly = _stats(spatial["anomaly"], valid, areas[:, None, :])[0]
    numeric_valid = raw["numeric_valid"] & member[..., None]
    mean, sd, numeric_den = _stats(raw["numeric_static"], numeric_valid, areas)
    standard = _stats(spatial["numeric"], spatial["numeric_valid"], areas)[0]
    standard_names = numeric[:8] + ["aspect_degrees_sin", "aspect_degrees_cos"]

    # Compute these together over the original [time, fragment, field] layout.
    time = x.transpose(1, 0, 2)
    summaries = dict(older12_mean=_average(time[:12]), latest12_mean=_average(time[12:]),
                     JAS_mean=_average(time[21:]), JAS_minus_AMJ=_average(time[21:]) - _average(time[18:21]),
                     Sep_minus_previous_Sep=time[23] - time[11])
    result = {}
    for name in names:
        strict = name.startswith("prior90complete__")
        field, kind = name.removeprefix("prior90complete__").split("__")
        if field in monthly:
            j = monthly.index(field)
            if strict:
                value = _history(x[:, :, j], den[:, :, j] >= 0.9 * total[:, None], kind)
            elif kind in summaries:
                value = summaries[kind][:, j]
            elif kind in ("last6_mean", "last24_mean"):
                length = int(kind[4:-5])
                value = _average(x[:, -length:, j].T)
            else:
                source = {"raw_lag": x, "runtime_anomaly_lag": anomaly,
                          "runtime_absolute_lag": absolute}[kind[:-2]]
                value = source[:, 23 - int(kind[-2:]), j]
        elif kind == "runtime_standardized_mean":
            value = standard[:, standard_names.index(field)]
        elif field in numeric:
            j = numeric.index(field)
            value = (mean if kind == "mean" else sd)[:, j]
            if strict:
                value = np.where(numeric_den[:, j] >= 0.9 * total, value.astype(np.float32), np.nan)
            elif label == "10.1" and kind == "mean":
                # The archived middle area reduced each static field separately.
                w = np.where(numeric_valid[:, :, j], areas, 0.)
                v = np.where(numeric_valid[:, :, j], raw["numeric_static"][:, :, j], 0.)
                value = _ratio((w * v).sum(1, dtype=np.float64), w.sum(1, dtype=np.float64))
        else:
            j = categories.index(field)
            codes = raw["categorical_static"][:, :, j]
            weights = np.where(raw["categorical_valid"][:, :, j], areas, 0.)
            area = weights.sum(1)
            if kind.startswith("frac_"):
                value = _ratio((weights * (codes == int(kind[5:]))).sum(1), area)
            else:
                values = np.asarray(vocab[field], dtype=np.int64)
                value = np.full(len(area), np.nan)
                ok = area > 0
                if ok.any():
                    if not values.size:
                        raise ValueError(f"No fitted December codes for {field}")
                    fractions = np.column_stack([_ratio((weights * (codes == k)).sum(1), area)
                                                 for k in values])[ok]
                    if kind == "entropy":
                        value[ok] = -(fractions * np.log(np.where(fractions > 0, fractions, 1))).sum(1)
                    elif kind == "native_mode":
                        value[ok] = values[np.argmax(fractions, axis=1)]
                    else:
                        raise ValueError(f"Unexpected December category {kind}")
            if strict:
                value = np.where(area >= 0.9 * total, value.astype(np.float32), np.nan)
        result[name] = np.asarray(value, dtype=np.float64)
    return result


def build(features_dir, fit_dir, label, year, pool_ids, *, full_ids):
    """Return a column dictionary aligned to the requested spatial candidate IDs."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "06_feature_preprocessing"))
    from preprocess_features import FrozenFit
    from preprocessing_inputs import FeatureRun
    from spatial_preprocessing import spatial_transform

    run = FeatureRun(features_dir)
    if run.year != year or run.mode == "train":
        raise ValueError("Use the Step 5 forecast window for the requested December year")
    region, = run.select([12], label, "spatial")
    fit = FrozenFit(fit_dir, run)
    receipt = fit.verify(region, spatial_only=True)
    ids, candidates = _ids(full_ids), _ids(pool_ids)
    if np.any(ids[:-1] >= ids[1:]) or not np.isin(candidates, ids).all():
        raise ValueError("Use Step 8 ID order and select only regional candidates")
    positions = np.searchsorted(ids, candidates)
    names = required_features(label)
    out = {name: np.empty(len(candidates), dtype=np.float64) for name in names}
    with spatial_transform(run, region, year, fit.root / region.folder, receipt) as reader:
        if not np.array_equal(ids, reader.source._ids):
            raise ValueError("Step 5 and Step 8 December block identities differ")
        width = region.identity["grid"][1]
        for start in range(0, len(ids), 1024):
            stop = min(start + 1024, len(ids))
            rows = np.flatnonzero((positions >= start) & (positions < stop))
            if not rows.size or not names:
                continue
            raw = reader.source.batch(start, stop)
            ix = positions[rows] - start
            raw = {k: v if k == "months" else v[ix] for k, v in raw.items()}
            spatial = reader.transform_batch(raw, reader.ds["seasonal_mean"][start:stop][ix],
                                             reader.ds["seasonal_scale"][start:stop][ix])
            areas = _areas(candidates[rows], width)
            values = _columns(label, names, run.names, raw, spatial, areas, reader.vocabularies)
            for name in names:
                out[name][rows] = values[name]
    return out
