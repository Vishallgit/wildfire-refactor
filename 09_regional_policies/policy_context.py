"""Prepare seasonal arrays and input calendars for independent policy application."""

import json

import numpy as np
from forecast_inputs import dates
from selection import check_file, digest, read


def write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, allow_nan=False, indent=2)
        stream.write("\n")


def record(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))


def fold(month, year, geometry):
    start = dates(month, 2004)[0]
    end = dates(month, year - 1)[-1]
    periods = range(start // 100 * 12 + start % 100 - 1, end // 100 * 12 + end % 100)
    return dict(
        year=year,
        forecast_month=100 * year + month,
        region_sha256=geometry,
        train_targets=[100 * v + month for v in range(2004, year)],
        source_months=[v // 12 * 100 + v % 12 + 1 for v in periods],
        forecast_sources=dates(month, year),
    )


def seasonal(fit_dir, region, year, forecast, directory):
    """Recreate the exact contiguous seasonal arrays from the matching Step 6 fit."""
    import netCDF4

    folder = fit_dir / region.folder
    receipt = read(check_file(folder / "FIT_RECEIPT.json", forecast.fit_sha))
    vintage = receipt["region"]
    sources = fold(region.month, year, None)["source_months"]
    if (
        vintage["month"] != region.month
        or vintage["forecast_year"] != year
        or vintage["label"] != region.label
        or vintage["index"] != region.index
        or vintage["map_sha256"] != region.map_hash
        or receipt["source_months"] != sources
    ):
        raise ValueError("Step 6 fit uses a different region or training period")
    path = check_file(folder / "seasonal.nc", receipt["files"]["seasonal.nc"])
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    with netCDF4.Dataset(str(path)) as ds:
        ds.set_auto_maskandscale(False)
        for name in ("seasonal_mean", "seasonal_scale"):
            layer = ds[name]
            if (
                layer.shape != (len(forecast.ranking.ids), 12, 16, 22)
                or layer.dtype != np.float32
            ):
                raise ValueError(f"Invalid seasonal layer {name}")
            dest = directory / (name + ".npy")
            with dest.open("xb") as stream:
                np.lib.format.write_array_header_1_0(
                    stream, dict(descr="<f4", fortran_order=False, shape=layer.shape)
                )
                for i in range(0, layer.shape[0], 512):
                    values = layer[i : i + 512]
                    if not np.isfinite(values).all() or (
                        name == "seasonal_scale" and (values <= 0).any()
                    ):
                        raise ValueError("Invalid seasonal statistics")
                    stream.write(values.astype("<f4", copy=False).tobytes())
            files.append(record(dest))
    path = directory / "FIT_RECEIPT.json"
    write(
        path,
        dict(
            status="FITTED",
            forecast_vintage=year,
            source_months=sources,
            step6_receipt_sha256=forecast.fit_sha,
            files=files,
        ),
    )
    return files, record(path)
