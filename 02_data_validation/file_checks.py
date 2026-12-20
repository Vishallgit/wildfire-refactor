"""Read the shared field register and inspect NetCDF headers without loading raster data."""

import csv
from dataclasses import dataclass
from pathlib import Path
import re

import netCDF4
import numpy as np

from spatial_checks import check_grid
from temporal_checks import format_month, read_calendar


REGISTER = Path(__file__).resolve().parents[1] / "input_data" / "variables.csv"
GRID = (6800, 9000)
ROLES = ["monthly"] * 22 + ["numeric_static"] * 9 + ["categorical_static"] * 3 + ["target"]
TEMPERATURES = ("tmin", "tmean", "tmax")


@dataclass(frozen=True)
class Field:
    name: str
    role: str
    path: str
    key: str
    dims: tuple[str, ...]
    dtype: str


def fields(register=REGISTER):
    with register.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [r["role"] for r in rows] != ROLES or [r["input_order"] for r in rows] != [
        *map(str, range(1, 35)), ""
    ]:
        raise ValueError("Expected 34 ordered predictors in their original groups and one target")
    result = []
    for row in rows:
        path = Path(row["relative_path"])
        if path.is_absolute() or path.drive or ".." in path.parts or len(path.parts) != 2:
            raise ValueError(f"Invalid relative path in register: {path}")
        result.append(Field(row["name"], row["role"], row["relative_path"],
                            row["netcdf_variable"], tuple(row["dimensions"].split(",")), row["dtype"]))
    names = {f.name for f in result}
    if (len(names) != 35 or len({f.path for f in result}) != 35 or
            not set(TEMPERATURES) <= names or result[-1].name != "burned_area"):
        raise ValueError("Invalid or duplicate fields or paths in register")
    return result


def identity(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def check_units(name, units, warnings):
    """Compare only measurement units documented in the original delivery."""
    if name.startswith("awra_") or name == "precipitation":
        accepted = ("mm", "millimetre", "millimeter", "millimetres", "millimeters")
    elif name in TEMPERATURES:
        accepted = ("degc", "c", "°c", "degreecelsius", "degreescelsius", "degcelsius",
                    "degreec", "degreesc", "celsius")
    elif name in ("era5_u10", "era5_v10"):
        accepted = ("m/s", "ms-1", "ms^-1", "ms**-1")
    elif name in ("vp3pm", "vp9am"):
        accepted = ("hpa", "hectopascal", "hectopascals")
    elif name == "era5_msl":
        accepted = ("pa", "pascal", "pascals")
    elif name == "cape_dmax":
        accepted = ("j/kg", "jkg-1", "jkg^-1", "jkg**-1")
    elif name == "tsf":
        accepted = ("months", "month")
    elif name in ("slope", "aspect_degrees"):
        accepted = ("degrees", "degree", "deg", "°")
    elif name in ("aspect_sin", "aspect_cos"):
        accepted = ("dimensionless", "1", "unitless")
    else:
        return
    if not units.strip():
        warnings.append(f"Units absent. Confirm {accepted[0]} before use")
    elif re.sub(r"[\s_]", "", units.lower().split(",")[0]) not in accepted:
        raise ValueError(f"Expected {accepted[0]} units, found {units!r}. No automatic conversion")


def check_quality_flags(ds, var, spec, warnings):
    """Never silently ignore an additional quality rule on a delivered field."""
    if str(getattr(var, "ancillary_variables", "")).strip():
        raise ValueError("Ancillary variables require an approved quality flag rule")
    flag_attrs = {"flag_values", "flag_masks", "flag_meanings"}
    for key, candidate in ds.variables.items():
        attrs = set(candidate.ncattrs())
        if key == spec.key:
            if not (flag_attrs & attrs):
                continue
            if (spec.role in ("categorical_static", "target") and "flag_masks" not in attrs
                    and {"flag_values", "flag_meanings"} <= attrs):
                warnings.append("Check the supplied category legend against the trained codes")
                continue
        else:
            quality_name = re.search(r"(^|_)(qa|qc|quality|flags?)(_|$)", key, re.I)
            if not (flag_attrs & attrs or quality_name):
                continue
        raise ValueError(f"Quality flags on {key!r} require an approved decoding rule")


def check_target_metadata(var):
    """Both meaningful target codes must survive masking in the packed domain."""
    def numbers(attr, count=None):
        raw = np.asarray(var.getncattr(attr)).reshape(-1)
        if raw.dtype.kind not in "iuf" or not len(raw) or (count and len(raw) != count):
            raise ValueError(f"Invalid burned_area {attr}")
        if (attr not in ("scale_factor", "add_offset") and raw.dtype.kind == "i"
                and str(getattr(var, "_Unsigned", "")).lower() == "true"):
            raw = raw.view(raw.dtype.str.replace("i", "u"))
        return raw.astype(np.float64)

    attrs = set(var.ncattrs())
    scale = numbers("scale_factor", 1)[0] if "scale_factor" in attrs else 1.0
    offset = numbers("add_offset", 1)[0] if "add_offset" in attrs else 0.0
    if scale != 1 or offset != 0 or str(getattr(var, "_Unsigned", "")).lower() == "true":
        raise ValueError("Expected unscaled burned_area codes with unchanged sign")
    codes = np.array([0, 1])
    for attr in ("_FillValue", "missing_value"):
        if attr in attrs and np.isin(numbers(attr), codes).any():
            raise ValueError(f"{attr} hides a valid burned-area code (0 or 1)")
    lo, hi = float(codes.min()), float(codes.max())
    if "valid_range" in attrs:
        bounds = numbers("valid_range", 2)
        if not (bounds[0] <= lo and bounds[1] >= hi):
            raise ValueError("valid_range hides a valid burned-area code (0 or 1)")
    if "valid_min" in attrs and not numbers("valid_min", 1)[0] <= lo:
        raise ValueError("valid_min hides a valid burned-area code (0 or 1)")
    if "valid_max" in attrs and not numbers("valid_max", 1)[0] >= hi:
        raise ValueError("valid_max hides a valid burned-area code (0 or 1)")


def inspect_header(path, spec, requested, result, template, shape):
    with netCDF4.Dataset(str(path), "r") as ds:
        marker = str(getattr(ds, "placeholder", "")).lower().strip() in ("true", "1", "yes")
        result["placeholder"] = marker
        if marker and not template:
            raise ValueError("Dummy file. Supply the real NetCDF outside the Git checkout")
        if template and not marker:
            raise ValueError("Template check requires placeholder=true")
        if spec.key not in ds.variables:
            raise ValueError(f"Required NetCDF variable {spec.key!r} is absent")
        v = ds[spec.key]
        result.update(variable=spec.key, dimensions=list(v.dimensions), shape=list(v.shape),
                      dtype=str(v.dtype), units=str(getattr(v, "units", "")))
        if v.dimensions != spec.dims:
            raise ValueError(f"Expected dimensions {spec.dims}, found {v.dimensions}")
        if np.dtype(v.dtype).kind not in "iuf":
            raise ValueError("The data variable must be numeric")
        if np.dtype(v.dtype) != np.dtype(spec.dtype):
            if template:
                raise ValueError(f"Template type must be {spec.dtype}")
            result["warnings"].append(f"Stored type {v.dtype} differs from expected {spec.dtype}")
        check_quality_flags(ds, v, spec, result["warnings"])
        if spec.name == "burned_area":
            check_target_metadata(v)
        if not template or result["units"].strip():
            check_units(spec.name, result["units"], result["warnings"])
        lat_rev, lon_rev, notes = check_grid(ds, v, (2, 3) if template else shape)
        result.update(reverse_lat=lat_rev, reverse_lon=lon_rev)
        result["warnings"].extend(notes)
        if spec.role in ("monthly", "target"):
            dates = read_calendar(ds, spec.dims[0])
            if not dates or len(dates) != v.shape[0]:
                raise ValueError("Time coordinate does not cover the data axis")
            if template and dates != [200101]:
                raise ValueError("Expected the single illustrative month 2001-01")
            result.update(first=format_month(min(dates)), last=format_month(max(dates)),
                          available_months=len(dates))
            if dates != sorted(dates):
                result["warnings"].append("Dates out of order. Values are selected by month label")
            missing = sorted(set(requested).difference(dates))
            if missing:
                result["missing_months"] = [format_month(m) for m in missing]
                raise ValueError(f"{len(missing)} required month(s) missing, starting {format_month(missing[0])}")
            return {m: i for i, m in enumerate(dates)}
    return {}
