"""Gather raw, region-masked native slots for one annual model at a time."""

import json
from hashlib import sha256
from pathlib import Path
import sys

import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for folder in ("02_data_validation", "03_spatial_preparation"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

from definitions import month_name, verify_december_model
from file_checks import fields
from temporal_windows import windows


_SLOTS = np.left_shift(np.uint16(1), np.arange(16, dtype=np.uint16))
_MISSING_CATEGORY = np.iinfo(np.int64).min
_GROUPS = {
    "monthly": ("monthly", "monthly_valid", np.float32),
    "numeric_static": ("numeric_static", "numeric_valid", np.float64),
    "categorical_static": ("categorical_static", "categorical_valid", np.int64),
}


def _unique(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"Duplicate manifest key {key!r}")
        record[key] = value
    return record


def _select(records, key, value):
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError(f"Invalid records for {key}")
    matches = [r for r in records if type(r.get(key)) is type(value) and r[key] == value]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one record for {key} {value!r}")
    return matches[0]


def _calendar(month, target_year):
    if type(target_year) is not int or not 2004 <= target_year <= 9999:
        raise ValueError("Target year must be between 2004 and 9999")
    # The earliest supported forecast vintage includes the 2004-2020 training rows.
    plan = (windows(month, 2021, "train") if target_year < 2021
            else windows(month, target_year, "forecast"))
    return plan[100 * target_year + month]


def _spans(positions):
    """Read each occupied 2048-block range once, skipping sparse gaps between ranges."""
    groups = positions // 2048
    start = 0
    boundaries = np.flatnonzero(groups[1:] != groups[:-1]) + 1
    for stop in (*boundaries, len(positions)):
        selected = positions[start:stop]
        physical = slice(int(selected[0]), int(selected[-1]) + 1)
        yield slice(start, stop), physical, selected - physical.start
        start = stop


class SpatialFeatures:
    """Read batches in regional fragment order. Each field is closed before the next."""

    def __init__(self, run_dir, month: int, region_label: str, target_year: int):
        expected = _calendar(month, target_year)
        self._root = Path(run_dir).expanduser().resolve()
        if self._root.suffix == ".partial" or Path(run_dir).suffix == ".partial":
            raise ValueError("A partial Step 5 run cannot supply model inputs")
        with (self._root / "manifest.json").open(encoding="utf-8") as stream:
            manifest = json.load(stream, object_pairs_hook=_unique)
        if not isinstance(manifest, dict) or manifest.get("status") != "COMPLETE":
            raise ValueError("A completed Step 5 run is required")

        self._fields = [f for f in fields() if f.role in _GROUPS]
        stored = manifest.get("fields")
        if (not isinstance(stored, list) or not all(isinstance(f, dict) for f in stored)
                or [(f.get("name"), f.get("role")) for f in stored] !=
                [(f.name, f.role) for f in self._fields]):
            raise ValueError("Step 5 field order differs from the Step 2 register")

        model = _select(manifest.get("models"), "month", month)
        verify_december_model(model)
        plans = model.get("windows")
        target = str(100 * target_year + month)
        if (not isinstance(plans, dict) or plans.get(target) != expected
                or not all(type(d) is int for d in plans[target])):
            raise ValueError(f"Missing or incorrect predictor window for {target}")
        dates = manifest.get("dates")
        if (not isinstance(dates, list)
                or any(type(d) is not int or not 1 <= d % 100 <= 12 or not 1 <= d // 100 <= 9999
                       for d in dates)
                or dates != sorted(set(dates)) or expected[0] not in dates):
            raise ValueError("Invalid or incomplete Step 5 date index")
        first = dates.index(expected[0])
        self._time = slice(first, first + 24)
        if dates[self._time] != expected:
            raise ValueError("Step 5 date index omits required predictor months")
        self._months = np.array(expected, dtype=np.int32)
        self._date_count = len(dates)
        self._manifest = manifest
        self._model = model

        if not isinstance(region_label, str) or not region_label:
            raise ValueError("Use an external region label as a string")
        region = _select(model.get("regions"), "label", region_label)
        index, count = region.get("index"), region.get("fragments")
        if type(index) is not int or index < 1 or type(count) is not int or count < 1:
            raise ValueError("Invalid region index or fragment count")
        _select(model["regions"], "index", index)
        path = self._root / "layout" / month_name(month) / f"R{index:02d}.npz"
        if sha256(path.read_bytes()).hexdigest() != region.get("layout_sha256"):
            raise ValueError("Regional layout differs from the completed extraction")
        with np.load(path, allow_pickle=False) as layout:
            def column(key, dtype):
                data = layout[key] if key in layout.files else None
                if data is None or data.dtype != dtype or data.shape != (count,):
                    raise ValueError(f"Invalid regional layout column {key}")
                return data
            self._positions = column("positions", np.int32)
            self._ids = column("global_block_id", np.int64)
            self._bits = column("member_bits", np.uint16)
        for vector in (self._positions, self._ids):
            if vector[0] < 0 or np.any(vector[1:] <= vector[:-1]):
                raise ValueError("Expected ascending unique block IDs and positions")
        if np.any(self._bits == 0):
            raise ValueError("A regional fragment cannot have empty membership")
        self.block_count = count
        self._closed = False

    def __enter__(self):
        if self._closed:
            raise ValueError("This selection is closed")
        return self

    def __exit__(self, *exc):
        self._closed = True

    def _read(self, field, spans, ids, members, values, valid, history=None):
        path = self._root / "features" / f"{field.name}.nc"
        monthly = field.role == "monthly"
        times = self._time if monthly else slice(0, 1)
        dates = self._months if monthly else [0]
        if history is not None:
            times, dates = history
        dtype = np.int32 if field.name == "ignitions" else values.dtype
        with netCDF4.Dataset(str(path), "r") as ds:
            ds.set_auto_maskandscale(False)
            if getattr(ds, "field", None) != field.name or getattr(ds, "role", field.role) != field.role:
                raise ValueError(f"Field mismatch in {path.name}")
            for key, dims, kind in (
                ("date", ("time",), np.int32),
                ("global_block_id", ("block",), np.int64),
                ("values", ("time", "block", "slot"), dtype),
                ("valid_bits", ("time", "block"), np.uint16),
            ):
                v = ds.variables.get(key)
                if v is None or v.dimensions != dims or v.dtype != kind:
                    raise ValueError(f"Invalid {key} schema in {path.name}")
            if (len(ds.dimensions["time"]) != (self._date_count if monthly else 1)
                    or not np.array_equal(ds["date"][times], dates)):
                raise ValueError(f"Incorrect predictor dates in {path.name}")
            if len(ds.dimensions["slot"]) != 16 or self._positions[-1] >= len(ds.dimensions["block"]):
                raise ValueError(f"Invalid spatial dimensions in {path.name}")
            for batch, physical, offsets in spans:
                if not np.array_equal(ds["global_block_id"][physical][offsets], ids[batch]):
                    raise ValueError(f"Global block ID mismatch in {path.name}")
                bits = ds["valid_bits"][times, physical][:, offsets].T
                active = ((bits[:, :, None] & _SLOTS) != 0) & members[batch, None, :]
                raw = ds["values"][times, physical, :][:, offsets, :].transpose(1, 0, 2)
                if field.role == "categorical_static":
                    if np.any(active & (raw == _MISSING_CATEGORY)):
                        raise ValueError(f"Reserved category marked valid in {path.name}")
                elif not np.isfinite(raw[active]).all():
                    raise ValueError(f"Nonfinite value marked valid in {path.name}")
                if field.name == "ignitions" and np.any(
                        active & ((raw < 0) | (raw.astype(np.float32) != raw))):
                    raise ValueError("Ignitions cannot be represented exactly as float32")
                valid[batch] = active
                np.copyto(values[batch], raw, where=active)

    def _selection(self, start, stop):
        if self._closed:
            raise ValueError("This selection is closed")
        if (any(not isinstance(x, (int, np.integer)) or isinstance(x, bool) for x in (start, stop))
                or not 0 <= start < stop <= self.block_count):
            raise ValueError("Expected 0 <= start < stop <= block_count")
        ids = self._ids[start:stop].copy()
        members = (self._bits[start:stop, None] & _SLOTS) != 0
        spans = tuple(_spans(self._positions[start:stop]))
        return spans, ids, members

    def training_batches(self, name, batch_size):
        """Stream a single predictor's chronological training prefix, counting shared months once."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Expected a positive training batch size")
        field = next((f for f in self._fields if f.name == name and f.role == "monthly"), None)
        if field is None:
            raise ValueError(f"Unknown monthly predictor {name}")
        train = windows(self._model["month"], self._manifest["year"], "train")
        if any(self._model["windows"].get(str(k)) != v for k, v in train.items()):
            raise ValueError("Missing historical training windows")
        dates = sorted({d for window in train.values() for d in window})
        timeline = self._manifest["dates"]
        first = timeline.index(dates[0])
        times = slice(first, first + len(dates))
        if timeline[times] != dates:
            raise ValueError("Incomplete training timeline")
        for start in range(0, self.block_count, batch_size):
            spans, ids, members = self._selection(start, min(start + batch_size, self.block_count))
            values = np.full((len(ids), len(dates), 16), np.nan, dtype=np.float32)
            valid = np.empty_like(values, dtype=bool)
            self._read(field, spans, ids, members, values, valid, history=(times, dates))
            yield start, dates, values, valid

    def batch(self, start, stop, *, static_only=False):
        """Gather [start, stop) for the target window or read only its static fields."""
        spans, ids, members = self._selection(start, stop)
        result = dict(global_block_id=ids, member_mask=members, months=self._months.copy())
        for role, (key, mask_key, dtype) in _GROUPS.items():
            if static_only and role == "monthly":
                continue
            group = [f for f in self._fields if f.role == role]
            monthly = role == "monthly"
            shape = (len(ids), 24 if monthly else 1, 16, len(group))
            fill = _MISSING_CATEGORY if role == "categorical_static" else np.nan
            values = np.full(shape, fill, dtype=dtype)
            valid = np.empty(shape, dtype=bool)
            for column, field in enumerate(group):
                self._read(field, spans, ids, members, values[..., column], valid[..., column])
            result[key] = values if monthly else values[:, 0]
            result[mask_key] = valid if monthly else valid[:, 0]
        return result
