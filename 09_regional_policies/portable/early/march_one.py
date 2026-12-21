"""March region 1. Apply the finite-quantile filters to the 24-month window."""

import numpy as np
from selection import read
from .march_inputs import extra_member, extra_context


def apply(panel, plan, seasonal):
    ids, pool, year = (panel["ids"], panel["pool"], panel["year"])
    selected = ids[pool]
    if len(selected) < 50:
        return selected
    master, manifest, runtime = extra_context(panel)
    monthly = read(extra_member(master, manifest["config"]))["monthly_fields"]
    records = {r["path"]: r for r in runtime["files"]}

    def array(name):
        return np.load(
            extra_member(master, records[f"RUNTIME_MMAP/{name}.npy"]), mmap_mode="r"
        )

    member = array("member_mask")[pool].astype(bool)
    area = array("area_km2")[pool].astype(np.float64)
    expected = panel["freeze"]["fold"]["forecast_sources"]
    seasonal_mean = np.load(seasonal / "seasonal_mean.npy", mmap_mode="r")
    seasonal_scale = np.load(seasonal / "seasonal_scale.npy", mmap_mode="r")
    names = sorted(
        {p["feature"] for rule in plan["rule"] for p in rule.get("predicates", [rule])}
    )
    raw = np.full((len(pool), 24, len(monthly)), np.nan, dtype=np.float64)
    anomaly = np.full_like(raw, np.nan)
    for source_year in (year - 2, year - 1):
        values = array(f"values_{source_year}")[pool]
        validity = array(f"validity_{source_year}")[pool]
        for calendar_month in range(1, 13):
            date = 100 * source_year + calendar_month
            t = expected.index(date)
            ti = runtime["year_months"][str(source_year)].index(date)
            x = values[:, ti].astype(np.float32)
            valid = (
                validity[:, ti, :, None] >> np.arange(len(monthly), dtype=np.uint32) & 1
            ).astype(bool)
            assert np.array_equal(valid, np.isfinite(x)) and (
                not np.any(valid & ~member[:, :, None])
            )
            center = seasonal_mean[pool, calendar_month - 1]
            scale = seasonal_scale[pool, calendar_month - 1]
            assert np.isfinite(center[valid]).all() and np.all(
                np.isfinite(scale[valid]) & (scale[valid] > 0)
            )
            anom = np.full_like(x, np.nan)
            np.divide(x - center, scale, out=anom, where=valid)
            weights = np.where(valid & member[:, :, None], area[:, :, None], 0)
            denom = weights.sum(axis=1, dtype=np.float64)
            for out, data in ((raw, x), (anomaly, anom)):
                out[:, t] = np.divide(
                    (weights * np.where(valid, data, 0)).sum(axis=1, dtype=np.float64),
                    denom,
                    out=np.full_like(denom, np.nan),
                    where=denom > 0,
                )
        del values, validity
    cols = {}
    for name in names:
        field, transform = name.split("__")
        j = monthly.index(field)
        if transform.startswith("runtime_anomaly_lag"):
            cols[name] = anomaly[
                :, -1 - int(transform.removeprefix("runtime_anomaly_lag")), j
            ]
        elif transform.startswith("raw_lag"):
            cols[name] = raw[:, -1 - int(transform.removeprefix("raw_lag")), j]
        elif transform == "older12":
            cols[name] = temporal_mean(raw, range(12))[:, j]
        elif transform == "last24_sd":
            cols[name] = np.std(raw, axis=1, ddof=0)[:, j]
        else:
            raise ValueError(transform)
    return select_alerts(selected, cols, plan["rule"])


def select_alerts(ranked_ids, feature_columns, rules):
    ids = np.asarray(ranked_ids)
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError("Expected unique ranked regional fragment IDs")
    if len(ids) < 50:
        return ids.copy()
    cap = 2 * len(ids) // 100
    keep = np.ones(len(ids), dtype=bool)
    for rule in rules:
        if keep.sum() <= cap:
            break
        remove = keep.copy()
        for predicate in rule.get("predicates", [rule]):
            values = np.asarray(feature_columns[predicate["feature"]], dtype=np.float64)
            if values.shape != ids.shape:
                raise ValueError(
                    "Forecast feature has a different shape from the ranked pool"
                )
            finite = keep & np.isfinite(values)
            sample = values[finite]
            if not len(sample) or sample.min() == sample.max():
                remove[:] = False
                break
            cut = np.percentile(sample, predicate["percentile"], method="linear")
            side = predicate["side"]
            if side not in ("low", "high"):
                raise ValueError(side)
            remove &= finite & (values <= cut if side == "low" else values >= cut)
        keep &= ~remove
    if keep.sum() > cap:
        raise ValueError("Accepted filters exceed the annual cap on these inputs")
    return ids[keep]


def temporal_mean(x, indices):
    part = x[:, list(indices)]
    finite = np.isfinite(part)
    count = finite.sum(axis=1)
    return np.divide(
        np.where(finite, part, 0).sum(axis=1),
        count,
        out=np.full((len(x), x.shape[2]), np.nan),
        where=count == part.shape[1],
    )
