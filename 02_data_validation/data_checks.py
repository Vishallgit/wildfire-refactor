"""Stream NetCDF strips. Compute one result per required month or static layer."""

from collections import Counter
from contextlib import ExitStack
from math import sqrt

import netCDF4
import numpy as np

from file_checks import TEMPERATURES
from temporal_checks import format_month

NONNEGATIVE = {"ignitions", "precipitation", "era5_msl", "vp9am", "vp3pm", "time_since_peak"}
REVIEW_LIMITS = {
    "aspect_sin": (-1, 1), "aspect_cos": (-1, 1), "slope": (0, 90), "kndvi": (0, 1),
    "distance_major_roads": (0, None), "distance_transmission": (0, None),
    "distance_railway": (0, None), "population": (0, None), "tsf": (0, None),
}
MAX_CODES = 256


def cell_areas(nrows):
    """WGS84 surface area in square kilometres per cell, indexed south to north."""
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    e = sqrt(e2)
    edges = np.deg2rad(-44 + (np.arange(nrows + 1) - 0.5) * 0.005)
    u = np.sin(edges)
    primitive = u / (2 * (1 - e2 * u * u)) + np.arctanh(e * u) / (2 * e)
    return 6378.137 ** 2 * (1 - e2) * np.deg2rad(0.005) * np.diff(primitive)


class Layer:
    def __init__(self, spec):
        self.spec = spec
        self.valid = self.total = self.nonfinite = 0
        self.minimum = self.maximum = None
        self.area = self.mean = self.m2 = 0.0
        self.codes = Counter()
        self.errors = set()
        self.warnings = set()

    def add(self, array, weights):
        data = np.ma.getdata(array)
        finite = np.isfinite(data)
        present = ~np.ma.getmaskarray(array)
        self.nonfinite += int(np.count_nonzero(present & ~finite))
        valid = finite & present
        self.total += data.size
        if self.spec.role == "target":
            if np.any(valid & (data != -1) & (data != 0) & (data != 1)):
                self.errors.add("Invalid unmasked burned_area value. Expected -1, 0 or 1")
            valid &= (data == 0) | (data == 1)
        z = data[valid]
        if not z.size:
            return data, valid
        self.valid += z.size
        lo, hi = float(z.min()), float(z.max())
        self.minimum = lo if self.minimum is None else min(self.minimum, lo)
        self.maximum = hi if self.maximum is None else max(self.maximum, hi)
        self.check_values(z, lo, hi)
        if self.spec.role in ("categorical_static", "target"):
            if len(self.codes) <= MAX_CODES:
                codes, counts = np.unique(z, return_counts=True)
                self.codes.update({str(int(k)): int(n) for k, n in zip(
                    codes[:MAX_CODES + 1], counts[:MAX_CODES + 1])})
            self.area += float(weights @ valid.sum(axis=1))
        else:
            # Merge weighted moments without subtracting two nearly equal squares.
            w = np.broadcast_to(weights[:, None], data.shape)[valid]
            mass = float(w.sum())
            x = z.astype(np.float64, copy=False)
            mean = float(np.sum(x * w) / mass)
            offset = mean - self.mean
            self.m2 += float(np.sum((x - mean) ** 2 * w)) + offset**2 * self.area * mass / (self.area + mass)
            self.area += mass
            self.mean += offset * mass / self.area
        return data, valid

    def check_values(self, z, lo, hi):
        name = self.spec.name
        if self.spec.role == "categorical_static":
            if lo <= -(2**63) or hi >= 2**63 or np.any(z != np.rint(z)):
                self.errors.add("Fractional, reserved or out-of-range categorical code")
        if name in NONNEGATIVE and lo < -1e-6:
            self.errors.add("Negative value below the permitted tolerance of -0.000001")
        if name == "aspect_degrees" and (lo < 0 or hi >= 360):
            self.warnings.add("Aspect outside [0, 360) degrees")
        if name in REVIEW_LIMITS:
            lower, upper = REVIEW_LIMITS[name]
            if lo < lower or (upper is not None and hi > upper):
                self.warnings.add("Outside the expected physical range. Review the source")
        if lo <= -999 and (np.any(z == -9999) or np.any(z == -999)):
            self.warnings.add("Unmasked -9999 or -999 detected. Check missing-value metadata")
        unusual = {"tmin", "tmean", "tmax", "era5_u10", "era5_v10", "vp9am", "vp3pm",
                   "slope", "aspect_degrees", "aspect_sin", "aspect_cos", "kndvi"}
        if hi >= 9999 and name in unusual and np.any(z == 9999):
            self.warnings.add("Unmasked +9999 detected. Check missing-value metadata")
        if name in {"vegetation", "ignitions"} and lo <= -(2**31) and np.any(z == -(2**31)):
            self.warnings.add("Unmasked int32 fill code detected. Check missing-value metadata")
        types = [np.dtype(self.spec.dtype)]
        if self.spec.role == "monthly" and name == "ignitions":
            types.append(np.dtype("float32"))
        for dtype in types:
            if z.dtype != dtype:
                with np.errstate(invalid="ignore", over="ignore"):
                    restored = z.astype(dtype).astype(z.dtype)
                outside = dtype.kind == "i" and (lo < np.iinfo(dtype).min or hi > np.iinfo(dtype).max)
                if outside or not np.array_equal(z, restored):
                    self.errors.add(f"Values cannot be stored as {dtype} without loss")

    def finish(self, month, total_area, max_missing_pct):
        missing = 100.0 * (self.total - self.valid) / self.total
        if not self.valid:
            self.errors.add("No valid observations in layer")
        elif self.minimum == self.maximum and self.spec.role != "target":
            self.warnings.add("Constant predictor layer")
        if max_missing_pct is not None and missing > max_missing_pct:
            self.errors.add(f"Missing {missing:.3f}% exceeds {max_missing_pct}% limit")
        if self.nonfinite:
            self.warnings.add("Unmasked nonfinite values excluded")
        stats = dict(month=format_month(month) if month else None, valid=self.valid,
                     cells=self.total, missing_pct=missing, unmasked_nonfinite=self.nonfinite,
                     valid_area_km2=self.area, valid_area_pct=100 * self.area / total_area,
                     minimum=self.minimum, maximum=self.maximum)
        if self.spec.role in ("categorical_static", "target"):
            if len(self.codes) <= MAX_CODES:
                stats["counts"] = dict(self.codes)
            else:
                self.warnings.add(f"More than {MAX_CODES} category codes. Histogram omitted")
        elif self.valid:
            if np.isfinite(self.mean) and np.isfinite(self.m2):
                stats.update(area_weighted_mean=self.mean, area_weighted_std=sqrt(self.m2 / self.area))
            else:
                self.errors.add("Numeric overflow in area-weighted statistics")
        stats["warnings"] = sorted(self.warnings)
        stats["errors"] = sorted(self.errors)
        return stats


def read_strip(var, result, index, start, stop):
    """Orient a strip to the standard grid without changing the file."""
    n = var.shape[-2]
    reverse = result["reverse_lat"]
    rows = slice(n - stop, n - start) if reverse else slice(start, stop)
    a = var[rows, :] if index is None else var[index, rows, :]
    if reverse:
        a = a[::-1, :]
    if result["reverse_lon"]:
        a = a[:, ::-1]
    return a


def record_layer(result, stats):
    result["layers"].append(stats)
    for key in ("warnings", "errors"):
        for msg in stats[key]:
            if msg not in result[key]:
                result[key].append(msg)


def scan_time_chunks(var, spec, result, indices, requested, areas, total_area, max_missing_pct):
    """Visit all selected months of a compressed tile while it is in the NetCDF cache."""
    depth, height, width = var.chunking()
    strip_rows = max(1, 2_000_000 // width)
    _, nrows, ncols = var.shape
    groups = {}
    for month in requested:
        groups.setdefault(indices[month] // depth, []).append(month)
    # Single-field summaries only need latitude weights in file order.
    weights = areas[::-1] if result["reverse_lat"] else areas
    completed = {}
    for months in groups.values():
        layers = {month: Layer(spec) for month in months}
        for row in range(0, nrows, height):
            for col in range(0, ncols, width):
                cols = slice(col, min(ncols, col + width))
                end = min(row + height, nrows)
                for start in range(row, end, strip_rows):
                    rows = slice(start, min(start + strip_rows, end))
                    for month, layer in layers.items():
                        layer.add(var[indices[month], rows, cols], weights[rows])
        for month, layer in layers.items():
            completed[month] = layer.finish(month, total_area, max_missing_pct)
    for month in requested:
        record_layer(result, completed[month])


def scan_group(root, specs, results, indices, requested, shape, max_missing_pct):
    """Scan a single field or the three temperature fields in geographic lockstep."""
    nrows, ncols = shape
    areas = cell_areas(nrows)
    total_area = float(areas.sum() * ncols)
    names = [s.name for s in specs]
    with ExitStack() as stack:
        variables = {}
        for spec in specs:
            ds = stack.enter_context(netCDF4.Dataset(str(root / spec.path), "r"))
            var = variables[spec.name] = ds[spec.key]
            chunks = var.chunking()
            if isinstance(chunks, list):
                # Several source files use a full Australia-wide month as a single chunk.
                size = int(np.prod(chunks)) * np.dtype(var.dtype).itemsize
                var.set_var_chunk_cache(size=min(256 << 20, max(16 << 20, size)), nelems=1009)
                if len(specs) == 1 and len(chunks) == 3 and chunks[0] > 1:
                    scan_time_chunks(var, spec, results[spec.name], indices[spec.name],
                                     requested, areas, total_area, max_missing_pct)
                    return
        for month in requested or [None]:
            layers = {s.name: Layer(s) for s in specs}
            overlap = violations = 0
            for start in range(0, nrows, 256):
                stop = min(nrows, start + 256)
                strips = {}
                for name in names:
                    index = indices[name][month] if month is not None else None
                    data = read_strip(variables[name], results[name], index, start, stop)
                    strips[name] = layers[name].add(data, areas[start:stop])
                if len(names) == 3:
                    (low, a), (mid, b), (high, c) = (strips[n] for n in TEMPERATURES)
                    mask = a & b & c
                    overlap += int(mask.sum())
                    with np.errstate(invalid="ignore"):
                        mean = mid.astype(np.float64)
                        violations += int((mask & ((low > mean + 1e-4) | (high < mean - 1e-4))).sum())
            if len(names) == 3:
                if not overlap:
                    layers["tmean"].errors.add("Temperature fields have no common valid cells")
                elif violations * 10000 > overlap:
                    layers["tmean"].errors.add("Temperature order violations exceed 0.01% of common cells")
            for name, layer in layers.items():
                stats = layer.finish(month, total_area, max_missing_pct)
                if name == "tmean":
                    stats.update(temperature_overlap=overlap, temperature_violations=violations)
                record_layer(results[name], stats)
