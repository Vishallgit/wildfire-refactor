from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

try:
    import h5py
except Exception:  # pragma: no cover - fallback handled at runtime.
    h5py = None


def _require_h5py() -> None:
    if h5py is None:
        raise RuntimeError("h5py is required for lightweight HDF5-backed NetCDF metadata inspection")


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "tolist"):
        try:
            return _decode(value.tolist())
        except Exception:
            return str(value)
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_decode(v) for v in value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def find_existing_path(relative_or_absolute: str | Path, search_roots: Iterable[str | Path]) -> Path | None:
    path = Path(relative_or_absolute)
    if path.is_absolute():
        return path if path.exists() else None
    for root in search_roots:
        candidate = Path(root) / path
        if candidate.exists():
            return candidate
    return None


def _dataset_names(path: str | Path) -> list[str]:
    _require_h5py()
    with h5py.File(path, "r") as f:
        return [name for name, value in f.items() if isinstance(value, h5py.Dataset)]


def list_netcdf_variables(path: str | Path) -> list[str]:
    return _dataset_names(path)


def _attrs_dict(var: Any) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    for key in var.attrs.keys():
        value = var.attrs[key]
        if key in {"DIMENSION_LIST", "REFERENCE_LIST"}:
            continue
        attrs[str(key)] = _decode(value)
    return attrs


def open_netcdf_metadata(path: str | Path) -> dict[str, Any]:
    _require_h5py()
    target = Path(path)
    with h5py.File(target, "r") as f:
        variables = {}
        for name, value in f.items():
            if isinstance(value, h5py.Dataset):
                variables[name] = {
                    "name": name,
                    "shape": tuple(int(x) for x in value.shape),
                    "dtype": str(value.dtype),
                    "attrs": _attrs_dict(value),
                }
        return {
            "path": str(target),
            "exists": target.exists(),
            "file_size_bytes": target.stat().st_size if target.exists() else None,
            "variables": variables,
            "attrs": {str(k): _decode(v) for k, v in f.attrs.items()},
        }


def inspect_netcdf_variable(path: str | Path, variable: str | None = None) -> dict[str, Any]:
    metadata = open_netcdf_metadata(path)
    if variable is None:
        return metadata
    variables = metadata["variables"]
    if variable not in variables:
        return {"path": str(path), "variable": variable, "exists": False, "available_variables": sorted(variables)}
    row = dict(variables[variable])
    row["path"] = str(path)
    row["variable"] = variable
    row["exists"] = True
    return row


def detect_time_axis(var: Any) -> str | None:
    shape = tuple(var.get("shape", ())) if isinstance(var, dict) else tuple(getattr(var, "shape", ()))
    if len(shape) >= 3:
        return "band_or_time"
    return None


def detect_lat_lon_axes(var: Any) -> tuple[int, int] | None:
    shape = tuple(var.get("shape", ())) if isinstance(var, dict) else tuple(getattr(var, "shape", ()))
    if len(shape) < 2:
        return None
    return (len(shape) - 2, len(shape) - 1)


def _read_coord_values(f: Any, coord_name: str) -> list[Any]:
    if coord_name not in f:
        return []
    values = f[coord_name][:]
    return [_decode(v) for v in values]


def _parse_yyyymm(value: Any) -> str | None:
    text = str(_decode(value))
    match = re.search(r"(\d{4})[_-](\d{2})(?:[_-]\d{2})?", text)
    if match:
        return f"{match.group(1)}-{match.group(2)}"
    return None


def _decode_numeric_days(values: Iterable[float], units: str) -> list[str]:
    match = re.search(r"days since (\d{4})-(\d{2})-(\d{2})", units)
    if not match:
        return []
    origin = datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    out = []
    for value in values:
        dt = origin + timedelta(days=float(value))
        out.append(f"{dt.year:04d}-{dt.month:02d}")
    return out


def decode_calendar_from_variable(ds: Any, time_var_or_band_var: str) -> list[str]:
    _require_h5py()
    if time_var_or_band_var not in ds:
        return []
    var = ds[time_var_or_band_var]
    values = var[:]
    if getattr(var.dtype, "kind", "") in {"O", "S", "U"}:
        months = [_parse_yyyymm(v) for v in values]
        return [m for m in months if m]
    units = _decode(var.attrs.get("units", ""))
    if getattr(var.dtype, "kind", "") in {"f", "i", "u"} and "days since" in str(units):
        return _decode_numeric_days(values, str(units))
    return []


def infer_calendar_month_range(path: str | Path, variable: str) -> dict[str, Any]:
    _require_h5py()
    with h5py.File(path, "r") as f:
        coord_name = None
        for candidate in ["time", "band"]:
            if candidate in f:
                coord_name = candidate
                break
        months = decode_calendar_from_variable(f, coord_name) if coord_name else []
    return {
        "path": str(path),
        "variable": variable,
        "calendar_axis": coord_name,
        "calendar_count": len(months),
        "start_yyyymm": months[0] if months else None,
        "end_yyyymm": months[-1] if months else None,
    }


def infer_calendar_months(path: str | Path) -> dict[str, Any]:
    """Read only the small time/band coordinate and return decoded YYYY-MM values."""
    _require_h5py()
    with h5py.File(path, "r") as f:
        coord_name = None
        for candidate in ["time", "band"]:
            if candidate in f:
                coord_name = candidate
                break
        months = decode_calendar_from_variable(f, coord_name) if coord_name else []
    return {
        "path": str(path),
        "calendar_axis": coord_name,
        "calendar_count": len(months),
        "months": months,
        "start_yyyymm": months[0] if months else None,
        "end_yyyymm": months[-1] if months else None,
    }


def extract_scale_offset_fill(var: Any) -> dict[str, Any]:
    attrs = var.get("attrs", {}) if isinstance(var, dict) else _attrs_dict(var)
    return {
        "scale_factor": attrs.get("scale_factor"),
        "add_offset": attrs.get("add_offset"),
        "fill_value": attrs.get("_FillValue"),
        "missing_value": attrs.get("missing_value"),
    }


def normalize_orientation_metadata(
    shape: Iterable[int],
    dims: Iterable[str] | None,
    expected_raw_shape: Iterable[int],
) -> dict[str, Any]:
    shape_tuple = tuple(int(x) for x in shape)
    expected = tuple(int(x) for x in expected_raw_shape)
    raw_shape = shape_tuple[-2:] if len(shape_tuple) >= 2 else shape_tuple
    transposed = raw_shape == tuple(reversed(expected))
    compatible = raw_shape == expected or transposed
    return {
        "shape": shape_tuple,
        "dims": list(dims or []),
        "raw_shape": raw_shape,
        "expected_raw_shape": expected,
        "orientation": "normal" if raw_shape == expected else "transposed" if transposed else "bad_shape",
        "compatible": compatible,
    }


def validate_grid_shape_from_var(
    path: str | Path,
    variable: str,
    expected_raw_shape: Iterable[int],
) -> dict[str, Any]:
    var = inspect_netcdf_variable(path, variable)
    if not var.get("exists"):
        return {
            "path": str(path),
            "variable": variable,
            "exists": False,
            "compatible": False,
            "orientation": "missing_variable",
        }
    result = normalize_orientation_metadata(var["shape"], None, expected_raw_shape)
    result.update({"path": str(path), "variable": variable, "exists": True})
    return result
