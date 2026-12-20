"""Validate the native Australian grid without reading or resampling raster values."""

import re

import numpy as np


def _check_crs(ds, var, warnings):
    """Check explicit geographic metadata. Older files may omit it entirely."""
    mapping = str(getattr(var, "grid_mapping", "")).strip()
    sources = [ds, var]
    if mapping:
        # Both "crs" and the CF extended notation "crs: lat lon" are used.
        name = mapping.split(":")[0].strip()
        if name in ds.variables:
            sources.append(ds.variables[name])
        elif re.search(r"mercator|lambert|stereographic|albers|rotated|projected|utm", name, re.I):
            raise ValueError(f"Projected or rotated grid_mapping {mapping!r}")
        elif name.lower() not in {"epsg", "latitude_longitude"}:
            warnings.append(f"Cannot resolve grid_mapping {mapping!r}. Check the source CRS.")
    else:
        sources.extend(ds.variables[k] for k in ("crs", "spatial_ref") if k in ds.variables)

    for source in sources:
        for key in source.ncattrs():
            attr = key.lower()
            if attr not in {"grid_mapping_name", "grid_mapping", "crs", "crs_wkt",
                            "spatial_ref", "epsg", "epsg_code"}:
                continue
            value = str(source.getncattr(key)).strip().upper()
            if attr == "grid_mapping_name" and value and value != "LATITUDE_LONGITUDE":
                raise ValueError(f"Incompatible grid_mapping_name {value!r}")
            if re.match(r"(?:PROJCS|PROJCRS|PROJECTEDCRS)\s*\[", value):
                raise ValueError("Projected CRS conflicts with the geographic lat,lon grid")
            code = re.fullmatch(r"(?:.*\bEPSG(?:[:/][\d.]*)?[:/ =]\s*)?(\d{4,6})", value)
            # Match only the outer WKT authority, never the ellipsoid or datum ID.
            if not code:
                code = re.search(r'(?:AUTHORITY|ID)\s*\[\s*"EPSG"\s*,\s*"?(\d+)"?\s*\]\s*\]$', value)
            if code and code[1] != "4326":
                raise ValueError(f"Expected EPSG:4326, found EPSG:{code[1]}")


def _axis_reversed(ds, name, length, origin, direction):
    axis = ds.variables.get(name)
    if axis is None or axis.dimensions != (name,) or axis.shape != (length,):
        raise ValueError(f"Expected a one-dimensional {name} coordinate of length {length}")
    units = str(getattr(axis, "units", "")).strip().lower()
    if units:
        token = re.sub(r"[\s_-]", "", units)
        if not re.fullmatch(rf"(?:degrees?|deg|°)(?:{direction}|{direction[0]})?", token):
            raise ValueError(f"{name} units {units!r} conflict with degrees_{direction}")
    raw = np.ma.asarray(axis[:])
    if raw.dtype.kind not in "iuf" or np.ma.is_masked(raw) or not np.isfinite(raw).all():
        raise ValueError(f"{name} has masked, nonnumeric or nonfinite coordinates")
    atol = 1e-5 if raw.dtype.kind == "f" and raw.dtype.itemsize == 4 else 1e-8
    observed = np.asarray(raw, dtype=np.float64)
    expected = origin + 0.005 * np.arange(length)
    if np.allclose(observed, expected, rtol=0, atol=atol):
        return False
    if np.allclose(observed[::-1], expected, rtol=0, atol=atol):
        return True
    raise ValueError(f"{name} does not match the 0.005-degree grid starting at {origin}")


def check_grid(ds, var, shape: tuple[int, int] = (6800, 9000)) -> tuple[bool, bool, list[str]]:
    """Return latitude and longitude reversal flags and warnings. Never change the file."""
    if var.dimensions[-2:] != ("lat", "lon"):
        raise ValueError("Expected final dimensions lat,lon in that order")
    if var.shape[-2:] != shape or min(shape) < 1:
        raise ValueError(f"Expected lat,lon shape {shape}, found {var.shape[-2:]}")
    warnings = []
    _check_crs(ds, var, warnings)
    lat = _axis_reversed(ds, "lat", shape[0], -44.0, "north")
    lon = _axis_reversed(ds, "lon", shape[1], 110.0, "east")
    for name, reverse in (("lat", lat), ("lon", lon)):
        if reverse:
            warnings.append(f"{name} is reversed. Reverse the matching data axis during extraction.")
    return lat, lon, warnings
