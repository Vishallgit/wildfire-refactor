"""Step 10D. Select and export representative 500 m fire alert locations."""

import argparse
import csv
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import land_water
import numpy as np
from definitions import GRID, REGION_COUNTS, load_map, month_name, select_months
from merge import id_hash
from policy_context import write
from selection import check_file, digest, read


def manifest(source, months, expected_year):
    """Accept only completed, corrected national forecasts from this grid."""
    record = read(source / "manifest.json")
    year = record["year"]
    if (
        source.name.endswith(".partial")
        or record["format"] != "wildfire-land-v1"
        or record["status"] != "COMPLETE"
        or record["stage"] != "10C"
        or record["land_mask_applied"] is not True
        or record["mask_metadata_sha256"] != land_water.METADATA_SHA
        or type(year) is not int
        or not 2021 <= year <= 9999
        or (expected_year is not None and year != expected_year)
    ):
        raise ValueError("Expected a complete Step 10C run for the requested year")
    entries = record["months"]
    counts = {month_name(m): n for m, n in enumerate(REGION_COUNTS, 1)}
    if any(month_name(m) not in entries for m in months):
        raise ValueError(
            "Step 10C run lacks a requested month. Select one with --month"
        )
    if any(
        k not in counts or v["regions"] != counts[k] for k, v in entries.items()
    ) or record["regions"] != sum(counts[k] for k in entries):
        raise ValueError("Incomplete Step 10C regional coverage")
    return record


def inputs(source, record, month, mask):
    """Check the Step 10C checksums and reproduce all land memberships."""
    year = record["year"]
    name = month_name(month)
    folder = source / name
    entry = record["months"][name]
    summary = read(check_file(folder / "summary.json", entry["summary_sha256"]))
    version = ("v6" if year <= 2025 else "v2") if month == 10 else None
    if (
        summary["stage"] != "10C"
        or summary["month"] != month
        or summary["year"] != year
        or summary["version"] != version
    ):
        raise ValueError(f"Expected the final Step 10C run for {name} {year}")
    for filename in ("blocks.npz", "blocks.csv", "removed.csv"):
        check_file(folder / filename, summary["files"][filename])
    with np.load(folder / "blocks.npz", allow_pickle=False) as data:
        ids = data["global_block_id"]
        removed = data["removed_global_block_id"]
        bits = data["modeled_land_slot_bits"]
        lat = data["centre_latitude"]
        lon = data["centre_longitude"]
    if (
        any(a.ndim != 1 or a.dtype != np.int64 for a in (ids, removed))
        or bits.dtype != np.uint16
    ):
        raise ValueError(f"Invalid Step 10C arrays for {name}")

    owner, info = load_map(month)
    before = np.sort(np.concatenate((ids, removed)))
    kept, rejected, words = land_water.correct(before, owner, mask)
    r, c = np.divmod(ids, land_water.BLOCK_COLS)
    if (
        summary["map_sha256"] != str(info["map_sha256"])
        or not np.array_equal(ids, kept)
        or not np.array_equal(removed, rejected)
        or not np.array_equal(bits, words)
        or not np.array_equal(lat, -44 + (r * 4 + 1.5) * 0.005)
        or not np.array_equal(lon, 110 + (c * 4 + 1.5) * 0.005)
    ):
        raise ValueError(f"Step 10C geometry mismatch for {name} {year}")

    counts = {
        "before": len(before),
        "kept": len(ids),
        "removed": len(removed),
        "eligible_cells": sum(int(x).bit_count() for x in bits),
        "regions": len(info["labels"]),
    }
    hashes = {
        "before": id_hash(before),
        "kept": id_hash(ids),
        "removed": id_hash(removed),
        "bits": sha256(bits.astype("<u2", copy=False).tobytes()).hexdigest(),
    }
    if hashes != summary["comparison_sha256"] or any(
        entry[k] != n or summary[k] != n for k, n in counts.items()
    ):
        raise ValueError(f"Step 10C counts or hashes differ for {name} {year}")
    return ids, (owner > 0) & mask, summary


def save_cells(folder, selected, blocks, eligible, full_grid):
    """A one denotes a selected alert location. Other modelled land gets zero."""
    if (
        selected.ndim != 1
        or selected.dtype.kind not in "iu"
        or np.any(selected < 0)
        or np.any(selected >= eligible.size)
        or np.any(selected[1:] <= selected[:-1])
        or not eligible.ravel()[selected].all()
        or bool(len(selected)) != bool(len(blocks))
    ):
        raise ValueError("Expected ascending unique selected IDs on modelled land")
    ids = selected.astype(np.int64, copy=False)
    rows, cols = np.divmod(ids, GRID[1])
    parent = rows // 4 * land_water.BLOCK_COLS + cols // 4
    helpers = ~np.isin(parent, blocks)
    latitude = -44 + np.arange(GRID[0]) * 0.005
    longitude = 110 + np.arange(GRID[1]) * 0.005
    fields = {
        "native_id": ids,
        "latitude": latitude[rows],
        "longitude": longitude[cols],
        "fire": np.ones(len(ids), dtype=np.int8),
        "global_block_id": parent,
        "gap_helper": helpers,
    }
    np.savez_compressed(folder / "selected_cells.npz", **fields)
    with (folder / "selected_cells.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for nid, lat, lon, fire, bid, helper in zip(*fields.values(), strict=True):
            writer.writerow([nid, f"{lat:.4f}", f"{lon:.4f}", fire, bid, int(helper)])
    if full_grid:
        fire = np.full(GRID, -1, dtype=np.int8)
        fire[eligible] = 0
        fire[rows, cols] = 1
        np.savez_compressed(
            folder / "full_grid.npz", fire=fire, latitude=latitude, longitude=longitude
        )
    return int(helpers.sum())


def process(args, record, month, mask, work):
    from cell_engine import select_cells

    name = month_name(month)
    year = record["year"]
    ids, eligible, summary = inputs(args.land_dir, record, month, mask)
    selected, report = select_cells(month, year, ids, eligible)
    folder = work / name
    folder.mkdir()
    helpers = save_cells(folder, selected, ids, eligible, args.full_grid)
    write(folder / "verification.json", report)
    counts = {
        "regions": summary["regions"],
        "blocks": len(ids),
        "selected": len(selected),
        "gap_helpers": helpers,
        "exact_match": report["exact_match"],
    }
    write(
        folder / "summary.json",
        {
            "stage": "10D",
            "year": year,
            "month": month,
            "version": summary["version"],
            **counts,
            "map_sha256": summary["map_sha256"],
            "land_summary_sha256": record["months"][name]["summary_sha256"],
            "selected_ids_sha256": id_hash(selected),
            "files": {f.name: digest(f) for f in sorted(folder.iterdir())},
        },
    )
    if args.compare and report["exact_match"] is not True:
        reason = (
            "no matching release for the year and Step 10C input IDs"
            if report["exact_match"] is None
            else "selected native IDs differ from the saved release"
        )
        raise ValueError(f"{name} {year}: {reason}. See {folder / 'verification.json'}")
    print(
        f"{name}  {len(ids)} blocks  {len(selected)} selected cells  {helpers} gap helpers"
        + ("  matched" if report["exact_match"] else ""),
        flush=True,
    )
    return {**counts, "summary_sha256": digest(folder / "summary.json")}


def execute(args):
    if not __debug__:
        raise ValueError("Use Python with assertions enabled")
    mask = land_water.load_mask()
    if args.check_assets:
        from cell_engine import check_assets

        check_assets()
        for month in range(1, 13):
            load_map(month)
        print("Verified Step 10D assets, land mask and 12 region maps")
        return
    if not args.land_dir:
        raise ValueError("Supply --land-dir pointing to a completed Step 10C run")
    source = args.land_dir.resolve()
    record = manifest(source, args.months, args.year)
    year = record["year"]
    out = args.output_dir.resolve()
    if out.is_relative_to(source):
        raise ValueError("Keep cell predictions outside the Step 10C input directory")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    final = out / f"cells_{year}_{stamp}"
    work = final.with_suffix(".partial")
    work.mkdir(parents=True)
    results = {month_name(m): process(args, record, m, mask, work) for m in args.months}
    write(
        work / "manifest.json",
        {
            "status": "COMPLETE",
            "format": "wildfire-cells-v1",
            "year": year,
            "stage": "10D",
            "months": results,
            "regions": sum(v["regions"] for v in results.values()),
            "land_manifest_sha256": digest(source / "manifest.json"),
            "mask_metadata_sha256": land_water.METADATA_SHA,
            "full_grid": args.full_grid,
            "reference_comparison_required": args.compare,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    work.rename(final)
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--land-dir", type=Path, help="Completed Step 10C run")
    parser.add_argument("--month", type=select_months, dest="months", default="all")
    parser.add_argument(
        "--year", type=int, help="Optionally require this Step 10C year"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cells"))
    parser.add_argument(
        "--full-grid", action="store_true", help="Also write the complete 500 m grid"
    )
    parser.add_argument(
        "--compare", action="store_true", help="Require exact saved cell IDs"
    )
    parser.add_argument(
        "--check-assets", action="store_true", help="Verify the offline package"
    )
    try:
        output = execute(parser.parse_args(argv))
    except (
        ValueError,
        TypeError,
        OSError,
        KeyError,
        RuntimeError,
        ImportError,
        ArithmeticError,
        AssertionError,
        BadZipFile,
        EOFError,
        csv.Error,
    ) as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 1
    if output:
        print(f"COMPLETE  {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
