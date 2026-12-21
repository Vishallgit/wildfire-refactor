"""Fit one field at a time and transform only the requested 500 m cells."""

from contextlib import contextmanager

import netCDF4
import numpy as np

from seasonal_normalisation import SeasonalFit
from static_preprocessing import StaticFit, transform_static


LAYERS = {"seasonal_mean": "f4", "seasonal_scale": "f4",
          "support_years": "u1", "fallback_flags": "u1"}
BYTES_PER_BLOCK = 12 * 16 * 22 * sum(np.dtype(v).itemsize for v in LAYERS.values())


def _create(ds, n):
    dims = dict(block=n, calendar_month=12, slot=16, field=22)
    for name, size in dims.items():
        ds.createDimension(name, size)
    # Store one predictor per chunk so a fit never has to rewrite earlier fields.
    for name, dtype in LAYERS.items():
        ds.createVariable(name, dtype, tuple(dims), chunksizes=(min(n, 256), 12, 16, 1),
                          fill_value=False, zlib=True, complevel=1, shuffle=True, fletcher32=True)
    ds.set_auto_maskandscale(False)


def fit_spatial(run, region, dates, directory, batch_size):
    """Stream each distinct training month once, excluding newer forecast-only dates."""
    absolute = []
    regional = []
    counters = []
    statics = StaticFit(run.names["categorical_static"])
    with run.reader(region, 2004) as source:
        for start in range(0, region.size, batch_size):
            statics.add(source.batch(start, min(start + batch_size, region.size), static_only=True))
        numeric_mean, numeric_scale, vocabularies = statics.finish()
        with netCDF4.Dataset(str(directory / "seasonal.nc"), "w") as output:
            _create(output, region.size)
            for j, field in enumerate(run.names["monthly"]):
                fit = SeasonalFit(region.size, dates)
                try:
                    for start, timeline, values, valid in source.training_batches(field, batch_size):
                        if timeline != dates:
                            raise ValueError("Inconsistent fit calendar")
                        fit.add(start, values, valid)
                    result = fit.finish()
                except (ValueError, ArithmeticError) as exc:
                    raise ValueError(f"{field} in {region.folder}: {exc}") from exc
                absolute.append((result["absolute_mean"], result["absolute_scale"]))
                regional.append(result["regional"])
                for key in LAYERS:
                    output[key][:, :, :, j] = result[key]
                counters.append(np.bincount(result["fallback_flags"].ravel(), minlength=8).tolist())
                del fit, result
    absolute = np.asarray(absolute, dtype=np.float32)
    if not np.isfinite(absolute).all() or np.any(absolute[:, 1] <= 0):
        raise ValueError("Invalid absolute statistics")
    for name, x in (("absolute_mean", absolute[:, 0]), ("absolute_scale", absolute[:, 1]),
                    ("numeric_mean", numeric_mean), ("numeric_scale", numeric_scale),
                    ("regional_statistics", np.stack(regional))):
        np.save(directory / f"{name}.npy", x, allow_pickle=False)
    return dict(vocabularies=vocabularies, fallback_histograms=counters,
                minimum_local_years=6, local_sd="sample", absolute_sd="population",
                regional_fallback="equal weight per observed year, by calendar month",
                scale_floor="0.1 * regional_sd + epsilon",
                epsilon="1e-6 * max(1, abs(absolute_mean), population_sd)")


class _SpatialTransform:
    def __init__(self, directory, receipt, source, dataset, month, dates, categories):
        self.source = source
        self.ds = dataset
        self.month = month
        self.dates = dates
        self.categories = categories
        self.vocabularies = receipt["spatial"]["vocabularies"]
        self.block_count = source.block_count
        dataset.set_auto_maskandscale(False)
        for name, dtype in LAYERS.items():
            layer = dataset[name]
            if layer.shape != (self.block_count, 12, 16, 22) or layer.dtype != np.dtype(dtype):
                raise ValueError(f"Incompatible fitted layer {name}")
        for name in ("absolute_mean", "absolute_scale", "numeric_mean", "numeric_scale"):
            a = np.load(directory / (name + ".npy"), allow_pickle=False)
            width = 22 if name.startswith("absolute") else 10
            if (a.shape != (width,) or a.dtype != np.float32 or not np.isfinite(a).all()
                    or (name.endswith("scale") and np.any(a <= 0))):
                raise ValueError(f"Invalid fitted {name}")
            setattr(self, name, a)

    def batch(self, start, stop):
        """Return a regional training or prediction batch in the original slot order."""
        b = self.source.batch(start, stop)
        if b["months"].tolist() != self.dates:
            raise ValueError("Spatial input dates disagree with the selected window")
        return self.transform_batch(b, self.ds["seasonal_mean"][start:stop],
                                    self.ds["seasonal_scale"][start:stop])

    def transform_batch(self, b, seasonal_mean, seasonal_scale):
        """Normalise selected cells, from a contiguous Step 6 read or a Step 8 tile."""
        calendar = b["months"].astype(np.int64) % 100 - 1
        member = b["member_mask"]
        valid = b["monthly_valid"] & member[:, None, :, None]
        x = np.where(valid, b["monthly"], np.float32(0))
        means = seasonal_mean[:, calendar]
        scales = seasonal_scale[:, calendar]
        if not np.isfinite(means).all() or not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("Invalid seasonal statistics")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            absolute = np.where(valid, (x - self.absolute_mean) / self.absolute_scale, 0)
            anomaly = np.where(valid, (x - means) / scales, 0)
            static = transform_static(b, self.numeric_mean, self.numeric_scale,
                                      self.vocabularies, self.categories)
        return dict(absolute=absolute, anomaly=anomaly, valid=valid, member=member,
                    calendar=calendar, target=np.int64(self.month - 1),
                    months=b["months"], global_block_id=b["global_block_id"], **static)


@contextmanager
def spatial_transform(run, region, target_year, directory, receipt):
    dates = run.window(region.month, target_year)
    with run.reader(region, target_year) as source, netCDF4.Dataset(str(directory / "seasonal.nc")) as ds:
        yield _SpatialTransform(directory, receipt, source, ds, region.month, dates,
                                run.names["categorical_static"])
