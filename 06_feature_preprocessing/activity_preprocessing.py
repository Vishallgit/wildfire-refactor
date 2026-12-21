"""Training-only normalisation of regional Step 5 statistics for activity models."""

import csv
import gzip
import json
from math import isfinite
from pathlib import Path

import numpy as np


_SUPPORTS = ("full_region", "S_initial")
_STATS = ("mean", "std", "valid_area_fraction")


def _number(value):
    if value == "":
        return np.nan
    x = float(value)
    if not isfinite(x):
        raise ValueError("Nonfinite activity statistic. Missing CSV values must be blank")
    return x


def _static(row, stats):
    mean, std, coverage = stats
    if row["field"] == "aspect_degrees":
        angle = np.deg2rad(_number(row["circular_mean_degrees"]))
        return np.sin(angle), np.cos(angle), _number(row["circular_resultant_length"]), coverage
    return np.sign(mean) * np.log1p(abs(mean)), np.log1p(std), coverage


def _moments(values, default_mean, default_scale):
    """Per-column population moments over finite source observations."""
    valid = np.isfinite(values)
    n = valid.sum(axis=0)
    mean = np.divide(np.where(valid, values, 0).sum(axis=0), n,
                     out=default_mean.copy(), where=n > 0)
    variance = np.divide(np.where(valid, (values - mean) ** 2, 0).sum(axis=0), n,
                         out=default_scale ** 2, where=n > 0)
    return mean, np.sqrt(variance)


def _fit(values, calendar):
    width = values.shape[1]
    mu, sd = _moments(values, np.zeros(width), np.ones(width))
    sd = np.maximum(sd, 1e-6 * np.maximum(1, abs(mu)))
    seasonal_mean, seasonal_scale = [], []
    for cm in range(12):
        mean, scale = _moments(values[calendar == cm], mu, sd)
        seasonal_mean.append(mean)
        seasonal_scale.append(np.maximum(scale, 0.1 * sd + 1e-6))
    return dict(absolute_mean=mu, absolute_scale=sd,
                seasonal_mean=np.array(seasonal_mean), seasonal_scale=np.array(seasonal_scale))


class ActivityIndex:
    """Read Step 5 summaries once, retaining only selected models and regions.

    The dense part uses 132 float64 values and 44 presence flags per region and
    source month. A blank observation differs from a missing summary record.
    """

    def __init__(self, run_dir: Path, selections: set[tuple[int, str]], monthly: list[str],
                 numeric: list[str], categorical: list[str]):
        root = Path(run_dir)
        dates = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["dates"]
        self._dates = {d: i for i, d in enumerate(dates)}
        self._regions = {key: i for i, key in enumerate(sorted(selections))}
        self._columns = [(support, f) for support in _SUPPORTS for f in monthly]
        self._names = [f"{s}:{f}:{stat}" for s, f in self._columns for stat in _STATS]
        self._statics = [(s, f) for s in _SUPPORTS for f in numeric]
        self._categories = {(s, f) for s in _SUPPORTS for f in categorical}
        if (not self._regions or len(set(self._columns)) != 44 or len(set(self._statics)) != 18
                or len(self._categories) != 6 or len(dates) != len(self._dates)):
            raise ValueError("Invalid activity selection, date index or field register")
        shape = (len(self._regions), len(dates), len(self._columns))
        self._data = np.empty(shape + (3,), dtype=np.float64)
        self._seen = np.zeros(shape, dtype=bool)
        self._numeric = [{} for _ in selections]
        self._composition = [{} for _ in selections]
        self._read_numeric(root / "activity" / "numeric.csv.gz")
        self._read_categories(root / "activity" / "categories.jsonl")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._data = self._seen = None
        self._numeric.clear()
        self._composition.clear()

    def _read_numeric(self, path):
        columns = {key: j for j, key in enumerate(self._columns)}
        with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                i = self._regions.get((int(row["model_month"]), row["region_label"]))
                if i is None:
                    continue
                key = (row["support"], row["field"])
                stats = tuple(_number(row[k]) for k in _STATS)
                mean, std, coverage = stats
                if (std < 0 or coverage < 0 or coverage > 1 + 1e-12
                        or isfinite(mean) != isfinite(std)
                        or row["availability"] != ("OBSERVED" if isfinite(mean) else "UNAVAILABLE")):
                    raise ValueError(f"Invalid numeric activity summary for {key}")
                if row["month"] == "":
                    if key not in self._statics or key in self._numeric[i]:
                        raise ValueError(f"Duplicate or unexpected activity static {key}")
                    self._numeric[i][key] = _static(row, stats)
                else:
                    t = self._dates.get(int(row["month"]))
                    j = columns.get(key)
                    if t is None or j is None or self._seen[i, t, j]:
                        raise ValueError(f"Duplicate or unexpected monthly activity row for {key}")
                    self._data[i, t, j] = stats
                    self._seen[i, t, j] = True

    def _read_categories(self, path):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                i = self._regions.get((row["model_month"], row["region_label"]))
                if i is None:
                    continue
                key = (row["support"], row["field"])
                if (row["month"] is not None or key not in self._categories
                        or key in self._composition[i]):
                    raise ValueError(f"Duplicate or unexpected category summary for {key}")
                codes, counts = row["codes"], row["counts"]
                if (any(type(c) is not int for c in codes) or codes != sorted(set(codes))
                        or len(codes) != len(counts) or any(type(n) is not int or n <= 0 for n in counts)
                        or sum(counts) != row["valid_native_count"]):
                    raise ValueError(f"Invalid category composition for {key}")
                self._composition[i][key] = (codes, counts)

    def _context(self, i):
        values, names = [], []
        for support, field in self._statics:
            stats = self._numeric[i][support, field]
            values.extend(stats)
            names.extend(f"{support}:{field}:context{k}" for k in range(len(stats)))
        # Keep the delivered record order and use observed counts, not km².
        for (support, field), (codes, counts) in self._composition[i].items():
            total = sum(counts)
            values.extend(n / total for n in counts)
            names.extend(f"{support}:{field}:code{c}" for c in codes)
        return np.nan_to_num(np.array(values, dtype=np.float32)), names

    def _select(self, month, label, dates):
        if self._data is None:
            raise ValueError("Activity index is closed")
        i = self._regions.get((month, label))
        if i is None:
            raise ValueError("Unknown activity region")
        if len(self._numeric[i]) != len(self._statics) or self._composition[i].keys() != self._categories:
            raise ValueError(f"Incomplete static summaries for month {month}, region {label}. "
                             "Include both full_region and S_initial in Step 5")
        if (len(dates) == 0 or list(dates) != sorted(set(dates))
                or any(d not in self._dates or not 1 <= d % 100 <= 12 for d in dates)):
            raise ValueError("Expected ordered, distinct activity dates from Step 5")
        ix = [self._dates[d] for d in dates]
        missing = np.argwhere(~self._seen[i, ix])
        if missing.size:
            t, j = missing[0]
            raise ValueError(f"Missing activity summary for {month}/{label}, {dates[t]}, {self._columns[j]}")
        return i, self._data[i, ix].reshape(len(dates), -1), np.asarray(dates) % 100 - 1

    def fit(self, month: int, label: str, dates: list[int], directory: Path):
        """Fit only the caller's deduplicated training-source months."""
        i, x, cm = self._select(month, label, dates)
        context, context_names = self._context(i)
        with np.errstate(over="raise", invalid="raise"):
            arrays = _fit(x, cm)
        receipt = dict(model_month=month, region_label=label, source_months=dates,
                       feature_names=self._names, static_context_names=context_names)
        with (directory / "preprocessing.npz").open("xb") as output:
            np.savez(output, static_context=context, **arrays)
        with (directory / "PREPROCESSING_RECEIPT.json").open("x", encoding="utf-8") as output:
            json.dump(receipt, output, indent=2, allow_nan=False)
            output.write("\n")

    def transform(self, month: int, label: str, dates: list[int], directory: Path):
        """Apply frozen training statistics to a 24-month sequence."""
        if len(dates) != 24:
            raise ValueError("Activity transformation requires 24 source months")
        _, x, cm = self._select(month, label, dates)
        receipt = json.loads((directory / "PREPROCESSING_RECEIPT.json").read_text(encoding="utf-8"))
        if (receipt["model_month"] != month or receipt["region_label"] != label
                or receipt["feature_names"] != self._names):
            raise ValueError("Activity preprocessing does not match this region or feature order")
        with np.load(directory / "preprocessing.npz", allow_pickle=False) as fitted:
            mu, sd = fitted["absolute_mean"], fitted["absolute_scale"]
            sm, ss = fitted["seasonal_mean"], fitted["seasonal_scale"]
            context = fitted["static_context"]
        if (mu.shape != sd.shape or mu.shape != (132,) or sm.shape != ss.shape
                or sm.shape != (12, 132) or context.shape != (len(receipt["static_context_names"]),)
                or not all(np.isfinite(a).all() for a in (mu, sd, sm, ss, context))
                or np.any(sd <= 0) or np.any(ss <= 0)):
            raise ValueError("Invalid fitted activity statistics")
        valid = np.isfinite(x)
        with np.errstate(over="raise", invalid="raise"):
            absolute = np.where(valid, (x - mu) / sd, 0)
            anomaly = np.where(valid, (x - sm[cm]) / ss[cm], 0)
            activity = np.concatenate([absolute, anomaly, valid], axis=1).astype(np.float32)
        return dict(activity=activity, static_context=context)
