"""Monthly coverage rules and NetCDF time-coordinate decoding for source checks."""

from datetime import datetime
import re


_MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
_MONTH_LABEL = re.compile(r"([0-9]{4})[-_]([0-9]{2})")
_DATE_LABEL = re.compile(
    r"[0-9]{4}([-_])[0-9]{2}\1[0-9]{2}"
    r"(?:[Tt ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?"
    r"(?:Z|[+-](?:[01][0-9]|2[0-3]):?[0-5][0-9])?)?"
)


def parse_month(text: str) -> int:
    """Accept an English month name, three-letter abbreviation or number."""
    if isinstance(text, str):
        value = text.strip().casefold()
        for number, name in enumerate(_MONTHS, 1):
            if value in (name, name[:3], str(number), f"{number:02d}"):
                return number
    raise ValueError("Expected a month name or number from 1 to 12")


def format_month(yyyymm: int) -> str:
    """Format a valid integer year-month without losing leading zeroes."""
    year, month = divmod(yyyymm, 100)
    if not 1 <= year <= 9999 or not 1 <= month <= 12:
        raise ValueError(f"Invalid year-month {yyyymm!r}")
    return f"{year:04d}-{month:02d}"


def _span(first: int, last: int) -> list[int]:
    """Convert an inclusive range of zero-based month ordinals to YYYYMM."""
    return [i // 12 * 100 + i % 12 + 1 for i in range(first, last + 1)]


def required_months(month: int, year: int, mode: str, role: str) -> list[int]:
    """Return the complete monthly coverage expected for this file and task."""
    if type(month) is not int or not 1 <= month <= 12:
        raise ValueError("Month must be an integer from 1 to 12")
    if type(year) is not int or not 2021 <= year <= 9999:
        raise ValueError("Forecast year must be an integer from 2021 to 9999")
    if mode not in ("template", "forecast", "train", "evaluate"):
        raise ValueError(f"Unknown validation mode {mode!r}")
    if role not in ("monthly", "target", "numeric_static", "categorical_static"):
        raise ValueError(f"Unknown input role {role!r}")

    target = year * 12 + month - 1
    first_target = 2004 * 12 + month - 1
    if mode == "forecast" and role == "monthly":
        return _span(target - 26, target - 3)
    if mode == "train" and role == "monthly":
        return _span(first_target - 26, target - 15)
    if mode == "train" and role == "target":
        # Support calculations also need intervening months between annual fits.
        return _span(first_target, target - 12)
    if mode == "evaluate" and role == "target":
        return [year * 100 + month]
    return []


def _label_month(value) -> int:
    if isinstance(value, bytes):
        value = value.decode("ascii")
    if not isinstance(value, str):
        raise ValueError("Expected a string label")
    label = value.strip()
    match = _MONTH_LABEL.fullmatch(label)
    if match:
        return int(match[1]) * 100 + int(match[2])
    if not _DATE_LABEL.fullmatch(label):
        raise ValueError("Expected YYYY-MM, YYYY_MM or an ISO date or timestamp")
    stamp = datetime.fromisoformat(label.replace("_", "-").replace("Z", "+00:00"))
    return stamp.year * 100 + stamp.month


def read_calendar(ds, axis_name: str) -> list[int]:
    """Decode a time or band coordinate, preserving file order for the caller.

    Numeric coordinates must declare CF time units. Never infer a calendar from
    band numbers or sort labels, which would hide incorrectly ordered slices.
    """
    import numpy as np
    from netCDF4 import num2date

    if axis_name not in ds.variables:
        raise ValueError(f"Missing coordinate {axis_name!r}")
    axis = ds.variables[axis_name]
    if not axis.dimensions or axis.dimensions[0] != axis_name:
        raise ValueError(f"Coordinate {axis_name!r} is detached from its data dimension")
    if axis.ndim != 1 and not (axis.ndim == 2 and np.dtype(axis.dtype) == np.dtype("S1")):
        raise ValueError(f"{axis_name!r} must be one-dimensional or a character matrix")
    raw = np.ma.asarray(axis[:])
    if not raw.size:
        raise ValueError(f"Empty coordinate {axis_name!r}")
    values = np.ma.getdata(raw)
    mask = np.ma.getmaskarray(raw)
    if values.ndim == 2 and values.dtype == np.dtype("S1"):
        # NetCDF masks the NUL padding of short, fixed-width strings. Allow
        # trailing padding only. A blank row or missing character is invalid.
        if np.any(mask & (values != b"")):
            raise ValueError(f"Masked character in {axis_name!r}")
        values = np.array([row.tobytes().rstrip(b"\0") for row in values])
    elif values.ndim != 1:
        raise ValueError(f"{axis_name!r} must be one-dimensional or a character matrix")
    elif mask.any():
        raise ValueError(f"Missing or masked date on {axis_name!r}")

    numeric = values.dtype.kind in "iuf"
    if numeric:
        units = getattr(axis, "units", "")
        if "since" not in str(units).lower() or not np.isfinite(values).all():
            raise ValueError(f"{axis_name!r} requires finite numbers and CF time units")
        try:
            values = num2date(values, units, calendar=getattr(axis, "calendar", "standard"))
        except (ValueError, TypeError, OverflowError, IndexError) as exc:
            raise ValueError(f"Cannot decode CF time on {axis_name!r}: {exc}") from exc

    result = []
    seen = set()
    for index, value in enumerate(values):
        try:
            ym = value.year * 100 + value.month if numeric else _label_month(value)
            display = format_month(ym)
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid date at {axis_name}[{index}]: {exc}") from exc
        if ym in seen:
            raise ValueError(f"Duplicate month {display} at {axis_name}[{index}]")
        seen.add(ym)
        result.append(ym)
    return result
