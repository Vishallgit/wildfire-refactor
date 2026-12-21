"""Validate paired national forecast runs before looking at observed fires."""

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STEP10 = Path(__file__).resolve().parents[1] / "10_national_forecast"
sys.path.insert(0, str(STEP10))
import cell_selection
import land_water
from definitions import GRID, REGION_COUNTS, month_name, select_months
from merge import id_hash
from selection import check_file, digest, read


@dataclass(frozen=True)
class Pair:
    land: Path
    cells: Path
    land_doc: dict
    cells_doc: dict
    cells_hash: str


def pair(land, cells, year, months):
    land = land.resolve()
    cells = cells.resolve()
    doc = cell_selection.manifest(land, months, year)
    selected = read(cells / "manifest.json")
    if (
        cells.name.endswith(".partial")
        or selected["status"] != "COMPLETE"
        or selected["stage"] != "10D"
        or selected["format"] != "wildfire-cells-v1"
        or selected["year"] != doc["year"]
        or selected["mask_metadata_sha256"] != land_water.METADATA_SHA
        or selected["land_manifest_sha256"] != digest(land / "manifest.json")
    ):
        raise ValueError(f"Expected a completed Step 10D run paired with {land}")
    expected = {month_name(m): n for m, n in enumerate(REGION_COUNTS, 1)}
    entries = selected["months"]
    if (
        any(month_name(m) not in entries for m in months)
        or any(
            k not in doc["months"] or v["regions"] != expected[k]
            for k, v in entries.items()
        )
        or selected["regions"] != sum(expected[k] for k in entries)
    ):
        raise ValueError(f"Incomplete or inconsistent Step 10D regions in {cells}")
    return Pair(land, cells, doc, selected, digest(cells / "manifest.json"))


def _batches(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if reader.fieldnames != ["year", "month", "land_dir", "cells_dir"]:
            raise ValueError("Expected runs CSV header year,month,land_dir,cells_dir")
        for row in reader:
            if None in row or not all(x and x.strip() for x in row.values()):
                raise ValueError(f"Invalid runs CSV row at line {reader.line_num}")
            yield (
                path.parent / row["land_dir"].strip(),
                path.parent / row["cells_dir"].strip(),
                int(row["year"]),
                select_months(row["month"]),
            )


def runs(args):
    if args.runs_csv:
        if any(
            x is not None
            for x in (args.land_dir, args.cells_dir, args.year, args.months)
        ):
            raise ValueError(
                "Put the year, month and both run directories in --runs-csv only"
            )
        batches = _batches(args.runs_csv)
    else:
        if not args.land_dir or not args.cells_dir:
            raise ValueError("Supply both --land-dir and --cells-dir, or --runs-csv")
        batches = [
            (
                args.land_dir,
                args.cells_dir,
                args.year,
                args.months or select_months("all"),
            )
        ]

    result = {}
    for land, cells, year, months in batches:
        forecast = pair(land, cells, year, months)
        for m in months:
            date = forecast.land_doc["year"] * 100 + m
            if date in result:
                raise ValueError(f"Duplicate evaluation month {date}")
            result[date] = forecast
    if not result:
        raise ValueError("No forecast runs supplied")
    return dict(sorted(result.items()))


def _selected(path, blocks, eligible):
    with np.load(path, allow_pickle=False) as z:
        ids = z["native_id"]
        if (
            ids.ndim != 1
            or ids.dtype != np.int64
            or np.any(ids < 0)
            or np.any(ids >= eligible.size)
            or np.any(ids[1:] <= ids[:-1])
            or not eligible.ravel()[ids].all()
            or bool(len(ids)) != bool(len(blocks))
        ):
            raise ValueError(f"Invalid or ineligible Step 10D alert IDs in {path}")
        r, c = np.divmod(ids, GRID[1])
        parent = r // 4 * (GRID[1] // 4) + c // 4
        helpers = ~np.isin(parent, blocks)
        if (
            not np.array_equal(z["fire"], np.ones(len(ids), np.int8))
            or not np.array_equal(z["global_block_id"], parent)
            or not np.array_equal(z["gap_helper"], helpers)
            or not np.array_equal(z["latitude"], -44 + r * 0.005)
            or not np.array_equal(z["longitude"], 110 + c * 0.005)
        ):
            raise ValueError(f"Step 10D cell geometry or fire flags differ in {path}")
    return ids, int(helpers.sum())


def locations(forecast, month, mask):
    """Keep block and cell predictions separate, including off-block gap helpers."""
    blocks, eligible, land = cell_selection.inputs(
        forecast.land, forecast.land_doc, month, mask
    )
    name = month_name(month)
    folder = forecast.cells / name
    entry = forecast.cells_doc["months"][name]
    report = read(check_file(folder / "summary.json", entry["summary_sha256"]))
    if (
        report["stage"] != "10D"
        or any(
            report[k] != land[k]
            for k in ("year", "month", "map_sha256", "version", "regions")
        )
        or report["land_summary_sha256"]
        != forecast.land_doc["months"][name]["summary_sha256"]
    ):
        raise ValueError(f"Step 10D source mismatch for {name}")

    for filename in ("selected_cells.npz", "selected_cells.csv", "verification.json"):
        check_file(folder / filename, report["files"][filename])
    ids, helpers = _selected(folder / "selected_cells.npz", blocks, eligible)
    qa = read(folder / "verification.json")
    expected = {"blocks": len(blocks), "selected": len(ids), "gap_helpers": helpers}
    if (
        any(report[k] != n or entry[k] != n for k, n in expected.items())
        or any(
            qa[k] != report[k]
            for k in ("month", "year", "selected", "selected_ids_sha256")
        )
        or qa["selected_gap_helpers"] != helpers
        or qa["missed_native"] != 0
        or qa["missed_blocks"] != 0
        or report["selected_ids_sha256"] != id_hash(ids)
    ):
        raise ValueError(f"Step 10D selection or coverage mismatch for {name}")
    return blocks, ids, eligible, land
