"""Align verified regional fragments to one ordered union of global blocks."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

_SPATIAL = str(Path(__file__).resolve().parents[1] / "03_spatial_preparation")
if _SPATIAL not in sys.path:
    sys.path.insert(0, _SPATIAL)

from definitions import load_map, month_name, verify_region
from geometry import cell_area, coordinates, regions


@dataclass(frozen=True, slots=True)
class RegionView:
    """One regional subset in the same block order as its initial support."""

    month: int
    index: int
    label: str
    positions: np.ndarray
    member_bits: np.ndarray
    initial: np.ndarray | None


def _pack_members(mask):
    """Bit zero denotes the first of the sixteen row-major native slots."""
    packed = np.packbits(mask, axis=1, bitorder="little")
    return np.ascontiguousarray(packed).view("<u2").reshape(-1).astype(np.uint16, copy=False)


def _write_view(path, view, ids):
    arrays = dict(positions=view.positions, global_block_id=ids, member_bits=view.member_bits)
    if view.initial is not None:
        arrays["initial"] = view.initial
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(arrays):
            raise ValueError(f"Unexpected layout fields in {path}")
        for name, expected in arrays.items():
            actual = saved[name]
            if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
                raise ValueError(f"Regional layout readback failed for {path}, field {name}")


def build_layout(directory, plans, label, support):
    """Generate each monthly geometry once and share source reads across regions.

    A block can belong to several regions. Its union position is shared while
    its membership bits and optional historical support remain region-specific.
    """
    if not plans:
        raise ValueError("Select at least one model month")
    if label is not None and len(plans) != 1:
        raise ValueError("A region label belongs to one model month. Choose a single month")
    if any(type(m) is not int or not 1 <= m <= 12 for m in plans):
        raise ValueError("Model months must be integers from 1 to 12")

    pending = []
    models = []
    shape = None
    for month in sorted(plans):
        owner, info = load_map(month)
        labels = [str(value) for value in info["labels"]]
        if label is not None and label not in labels:
            raise ValueError(f"Unknown model label {label!r} in {month_name(month)}. Choose from {labels}")
        if shape is None:
            shape = owner.shape
            rows, cols = shape
            nblocks = (rows // 4) * (cols // 4)
            if nblocks > np.iinfo(np.int32).max:
                raise ValueError("Global block grid exceeds the compact layout capacity")
            present = np.zeros(nblocks, dtype=bool)
            lat, _ = coordinates(shape)
            row_areas = cell_area(lat)
        elif owner.shape != shape:
            raise ValueError("Monthly models must use a common native grid")

        map_hash = str(info["map_sha256"])
        records = []
        region_area = 0.0
        for index, arrays in regions(owner, lat, str(info["prefix"])):
            current = labels[index - 1]
            if label is not None and current != label:
                continue
            verify_region(index, arrays, info)
            ids = arrays["global_block_id"]
            if not ids.size or ids[0] < 0 or ids[-1] >= nblocks or np.any(ids[1:] <= ids[:-1]):
                raise ValueError(f"Invalid global block order in {month_name(month)}, region {current}")
            initial = None
            if support is not None:
                mask = support.load(month, index, current, map_hash, arrays)
                if np.ma.is_masked(mask) or np.shape(mask) != ids.shape or np.asarray(mask).dtype != np.bool_:
                    raise ValueError(f"Invalid initial support in {month_name(month)}, region {current}")
                initial = np.array(mask, copy=True)
                del mask
            region_area += float(arrays["effective_area_km2"].sum(dtype=np.float64))
            present[ids] = True
            bits = _pack_members(arrays["member_mask"])
            # Keep only compact block IDs and masks until all months have been seen.
            pending.append((month, index, current, ids.astype(np.int32), bits, initial))
            records.append(dict(index=index, label=current, fragments=int(ids.size)))
            del arrays, ids
            if label is not None:
                break

        if len(records) != (len(labels) if label is None else 1):
            raise ValueError(f"Incomplete region selection in {month_name(month)}")
        if label is None:
            grid_area = np.sum(np.count_nonzero(owner, axis=1) * row_areas, dtype=np.float64)
            if not np.isclose(region_area, grid_area, rtol=1e-9, atol=1e-7):
                raise ValueError(f"Regional fragments do not cover the assigned area in {month_name(month)}")
        models.append(dict(month=month, map_sha256=map_hash, windows=plans[month], regions=records))
        del owner

    blocks = np.flatnonzero(present).astype(np.int64, copy=False)
    rank = np.cumsum(present, dtype=np.int32)
    rank -= 1
    records = {(model["month"], row["index"]): row for model in models for row in model["regions"]}
    if directory is not None:
        layout = Path(directory) / "layout"
        for month in sorted(plans):
            (layout / month_name(month)).mkdir(parents=True, exist_ok=False)
    views = []
    for month, index, current, ids, bits, initial in pending:
        global_ids = ids.astype(np.int64)
        # Reuse the temporary int32 ID vector for its final union positions.
        ids[:] = rank[ids]
        if not np.array_equal(blocks[ids], global_ids):
            raise ValueError("Regional positions disagree with the global block union")
        view = RegionView(month, index, current, ids, bits, initial)
        if directory is not None:
            path = layout / month_name(month) / f"R{index:02d}.npz"
            _write_view(path, view, global_ids)
            records[month, index]["layout_sha256"] = sha256(path.read_bytes()).hexdigest()
        views.append(view)
    return blocks, models, views, shape
