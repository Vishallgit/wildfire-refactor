"""Decode the twelve final sets of cell assignments on the common native grid."""

from hashlib import sha256
from pathlib import Path
from io import BytesIO

import numpy as np


MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december")
REGION_COUNTS = (39, 38, 35, 33, 29, 25, 26, 30, 28, 28, 32, 40)
GRID = (6800, 9000)
DEFINITIONS = Path(__file__).resolve().parent / "regions"


def select_months(value):
    key = value.strip().lower()
    if key == "all":
        return list(range(1, 13))
    for i, name in enumerate(MONTHS, 1):
        if key in (name, name[:3], str(i), f"{i:02d}"):
            return [i]
    raise ValueError("Use a month name, abbreviation, number from 1 to 12 or all")


def month_name(month):
    if not 1 <= month <= 12:
        raise ValueError("Month must be between 1 and 12")
    return f"{month:02d}_{MONTHS[month-1]}"


def verify_december_model(model):
    """Reject a stored December selection from the previous, combined region 10."""
    if model["month"] != 12:
        return
    with np.load(DEFINITIONS / "12_december.npz", allow_pickle=False) as reference:
        labels = reference["labels"].tolist()
        checksum = str(reference["map_sha256"])
    if (len(labels) != 40 or labels[9] != "10.0" or labels[39] != "10.1"
            or model.get("map_sha256") != checksum):
        raise ValueError("December map mismatch. Regenerate December using regions 10.0 and 10.1")
    records = model.get("regions")
    if not isinstance(records, list) or not records:
        raise ValueError("Missing December region records")
    seen = set()
    for record in records:
        index = record.get("index") if isinstance(record, dict) else None
        if (type(index) is not int or not 1 <= index <= len(labels) or index in seen
                or record.get("label") != labels[index - 1]):
            raise ValueError("December region index and label must match the split map")
        seen.add(index)


def expand_spans(spans, shape, count):
    """Each row holds a latitude row, first column, exclusive stop and region index."""
    if spans.ndim != 2 or spans.shape[1] != 4 or spans.dtype.kind not in "ui" or not spans.size:
        raise ValueError("Expected four integer columns in the region definition")
    rows, starts, stops, indices = spans.astype(np.int64).T
    if (np.any(rows < 0) or np.any(rows >= shape[0]) or np.any(starts < 0)
            or np.any(starts >= stops) or np.any(stops > shape[1])
            or np.any(indices < 1) or np.any(indices > count) or count > 255):
        raise ValueError("Span outside the grid or invalid region index")
    if np.any(rows[:-1] > rows[1:]) or np.any((rows[:-1] == rows[1:]) & (stops[:-1] > starts[1:])):
        raise ValueError("Overlapping or unordered region spans")
    owner = np.zeros(shape, dtype=np.uint8)
    for row, start, stop, index in zip(rows, starts, stops, indices):
        owner[row, start:stop] = index
    return owner


def load_map(month):
    """Return the national grid of region indices and the month's reference values."""
    path = DEFINITIONS / (month_name(month) + ".npz")
    count = REGION_COUNTS[month-1]
    with np.load(path, allow_pickle=False) as archive:
        info = {name: archive[name] for name in archive.files}
    if int(info["month"]) != month:
        raise ValueError(f"Month mismatch in {path.name}")
    for key in ("labels", "cells", "fragments", "area_km2", "slots_sha256", "mask_sha256"):
        if info[key].shape != (count,):
            raise ValueError(f"Expected {count} entries for {key} in {path.name}")
    if len(set(info["labels"])) != count or np.any(info["cells"] <= 0):
        raise ValueError("Region labels must be unique and each region must contain cells")
    owner = expand_spans(info.pop("spans"), GRID, count)
    if sha256(owner).hexdigest() != str(info["map_sha256"]):
        raise ValueError(f"National cell assignments differ from {path.name}")
    if not np.array_equal(np.bincount(owner.ravel())[1:], info["cells"]):
        raise ValueError("Regional cell counts do not match")
    return owner, info


def array_hash(values):
    """Compare to the reference NumPy 1.0 file bytes, including dtype and shape."""
    stream = BytesIO()
    data = np.ascontiguousarray(values, dtype=values.dtype.newbyteorder("<"))
    np.lib.format.write_array(stream, data, version=(1, 0), allow_pickle=False)
    return sha256(stream.getbuffer()).hexdigest()


def verify_region(index, arrays, info):
    """Validate slot order, masks, counts and surface area for one region."""
    i = index - 1
    if len(arrays["global_block_id"]) != info["fragments"][i]:
        raise ValueError(f"Fragment count mismatch for region {index}")
    if arrays["member_count"].sum() != info["cells"][i]:
        raise ValueError(f"Cell count mismatch for region {index}")
    if not np.isclose(arrays["effective_area_km2"].sum(), info["area_km2"][i], rtol=1e-9, atol=1e-7):
        raise ValueError(f"Area mismatch for region {index}")
    for key, expected in (("native_cell_ids", "slots_sha256"), ("member_mask", "mask_sha256")):
        if array_hash(arrays[key]) != info[expected][i]:
            raise ValueError(f"Reference mismatch for {key} in region {index}")
