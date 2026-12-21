"""Read full-domain observed burns for retrospective national scoring."""

import csv
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "03_spatial_preparation"),
    str(ROOT / "04_target_preparation"),
]

from definitions import DEFINITIONS, GRID, REGION_COUNTS, month_name, verify_region
from labels import aggregate
from target_store import summary


def _membership(folder, index, label, info):
    """Rebuild Step 3's disjoint native IDs, including cross-region blocks."""
    with np.load(folder / "membership.npz", allow_pickle=False) as z:
        ids = z["global_block_id"]
        members = z["member_mask"]
        if (
            z["region_index"].item() != index
            or z["region_label"].item() != label
            or ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or np.any(ids < 0)
            or np.any(ids >= GRID[0] * GRID[1] // 16)
            or np.any(ids[1:] <= ids[:-1])
            or members.dtype != np.bool_
            or members.shape != (len(ids), 16)
            or not np.array_equal(z["eligible_count"], members.sum(axis=1))
        ):
            raise ValueError(f"Inconsistent Step 4 membership in {folder.name}")

        row, col = np.divmod(ids.astype(np.int64), GRID[1] // 4)
        slots = np.arange(16, dtype=np.int64)
        cells = (row * GRID[1] + col)[:, None] * 4 + (slots // 4 * GRID[1] + slots % 4)
        cells[~members] = -1
        # Both the complete slot-ID array and its membership mask must match
        # the released hashes, so shared blocks never double-count a cell.
        verify_region(
            index,
            {
                "global_block_id": ids,
                "member_count": z["eligible_count"],
                "member_mask": members,
                "native_cell_ids": cells,
                "effective_area_km2": z["area_km2"],
            },
            info,
        )
    return cells, members


def _decode(folder, date, members):
    """Preserve known burns even when a neighbour in the fragment is unknown."""
    directory = folder / "EVALUATION_ONLY_TARGETS" / str(date)
    with np.load(directory / f"{date}.npz", allow_pickle=False) as z:
        observed, burned = z["observed_mask"], z["burned_mask"]
        if any(
            a.shape != (len(members),) or a.dtype != np.uint16
            for a in (observed, burned)
        ):
            raise ValueError(f"Invalid observation masks for {date} in {folder.name}")
        bits = np.uint16(1) << np.arange(16, dtype=np.uint16)
        flags = (observed[:, None] & bits) != 0
        fire = (burned[:, None] & bits) != 0
        if np.any(fire & ~flags) or np.any(flags & ~members):
            raise ValueError(f"Invalid observation bits for {date} in {folder.name}")
        slots = np.where(flags, fire, -1).astype(np.int8)
        values = aggregate(slots, members)
        for name in (
            "observed_count",
            "burned_count",
            "unknown_count",
            "strict_label",
            "complete_observation_loss_mask",
        ):
            if not np.array_equal(z[name], values[name]):
                raise ValueError(f"Inconsistent {name} for {date} in {folder.name}")

    with (directory / "summary.csv").open(newline="", encoding="utf-8") as f:
        expected = {k: str(v) for k, v in summary(date, values).items()}
        if list(csv.DictReader(f)) != [expected]:
            raise ValueError(f"Step 4 summary mismatch for {date} in {folder.name}")
    return slots


def _step4_plane(source, model, date):
    month = date % 100
    name = month_name(month)
    with np.load(DEFINITIONS / f"{name}.npz", allow_pickle=False) as info:
        regions = model["regions"]
        count = REGION_COUNTS[month - 1]
        if (
            model["map_sha256"] != str(info["map_sha256"])
            or len(regions) != count
            or len(info["labels"]) != count
        ):
            raise ValueError(f"Expected complete Step 4 geometry for {name}")
        plane = np.full(GRID, -1, np.int8)
        for i, record in enumerate(regions, 1):
            label = str(info["labels"][i - 1])
            if (
                record["index"] != i
                or record["label"] != label
                or record["fragments"] != info["fragments"][i - 1]
            ):
                raise ValueError(f"Unexpected Step 4 region {i} for {name}")
            folder = source / name / f"R{i:02d}"
            cells, members = _membership(folder, i, label, info)
            slots = _decode(folder, date, members)
            plane.ravel()[cells[members]] = slots[members]
    return plane


def _models(folder, dates):
    doc = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (
        folder.name.endswith(".partial")
        or doc["status"] != "COMPLETE"
        or doc["mode"] not in ("evaluate", "both")
    ):
        raise ValueError("Supply a completed Step 4 evaluate or both run")
    models = {}
    for date in dates:
        year, month = divmod(date, 100)
        matches = [m for m in doc["models"] if m["model_month"] == month]
        if (
            doc["year"] != year
            or len(matches) != 1
            or matches[0]["target_year"] != year
            or matches[0]["evaluation"] != [date]
        ):
            raise ValueError(f"Expected one Step 4 evaluation for {date}")
        models[date] = matches[0]
    return models


@contextmanager
def open_observations(data_dir, targets_dir, dates):
    """Yield a reader returning sorted burned IDs and known modelled land count."""
    if (data_dir is None) == (targets_dir is None):
        raise ValueError("Supply exactly one of --data-dir and --targets-dir")
    dates = tuple(dates)
    if (
        not dates
        or len(set(dates)) != len(dates)
        or any(
            not isinstance(d, (int, np.integer))
            or not 1 <= d % 100 <= 12
            or not 2021 <= d // 100 <= 9999
            for d in dates
        )
    ):
        raise ValueError("Expected distinct evaluation dates in YYYYMM format")

    def read_month(date, eligible):
        if date not in dates or eligible.shape != GRID or eligible.dtype != np.bool_:
            raise ValueError(f"Unexpected observation date or grid for {date}")
        plane = load(date)
        known = int(np.count_nonzero(eligible & (plane >= 0)))
        if not known:
            raise ValueError(f"No observed land cells for {date}")
        return np.flatnonzero(eligible & (plane == 1)).astype(
            np.int64, copy=False
        ), known

    if targets_dir is not None:
        source = Path(targets_dir).resolve()
        models = _models(source, dates)

        def load(date):
            return _step4_plane(source, models[date], date)

        yield read_month
    else:
        from target_source import TargetSource

        with TargetSource(data_dir, dates, shape=GRID) as reader:
            load = reader.read
            yield read_month
