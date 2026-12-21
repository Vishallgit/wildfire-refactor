"""Step 10C. Clip national alerts to modelled land on the 500 m grid."""

import argparse
import csv
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "03_spatial_preparation"))
sys.path.insert(0, str(ROOT.parent / "09_regional_policies"))


from definitions import (
    GRID,
    REGION_COUNTS,
    array_hash,
    load_map,
    month_name,
    select_months,
)
from merge import id_hash
from policy_context import write
from selection import check_file, digest, read

MASKS = ROOT / "masks"
METADATA_SHA = "357845f5aef8c4221ac81b7f2d6b117f5f25c6b77198201722d1c90880dd65ad"
REFERENCE_SHA = "52c6b72a4807ec16ed7067311062474833497663bd7313aba345b66c14b35cbf"
BLOCK_COLS = GRID[1] // 4


def load_mask():
    """Verify both the compressed package and the original flat production array."""
    meta = read(check_file(MASKS / "mask_metadata.json", METADATA_SHA))
    path = check_file(MASKS / "land_water_mask.npz", meta["archive_sha256"])
    with np.load(path, allow_pickle=False) as data:
        allowed = data["allowed"]
    if (
        allowed.shape != GRID
        or allowed.dtype != np.bool_
        or np.count_nonzero(allowed) != meta["allowed"]
        or array_hash(allowed.ravel()) != meta["original_npy_sha256"]
    ):
        raise ValueError("Land mask differs from the released grid")
    return allowed


def correct(ids, owner, mask):
    """Return kept IDs, removed IDs and 16-bit land membership for kept IDs."""
    ids = np.asarray(ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= GRID[0] // 4 * BLOCK_COLS)
        or np.any(ids[1:] <= ids[:-1])
    ):
        raise ValueError("Expected ascending unique national integer block IDs")
    if owner.shape != GRID or mask.shape != GRID or mask.dtype != np.bool_:
        raise ValueError("Expected the Step 3 grid and a matching boolean land mask")

    ids = ids.astype(np.int64, copy=False)
    row, col = np.divmod(ids, BLOCK_COLS)
    bits = np.zeros(len(ids), dtype=np.uint16)
    # A block can straddle regions. Check all modelled cells, even where the
    # region owning that cell did not contribute the original alert.
    for slot in range(16):
        r = row * 4 + slot // 4
        c = col * 4 + slot % 4
        valid = (owner[r, c] > 0) & mask[r, c]
        bits[valid] |= np.uint16(1 << slot)
    keep = bits != 0
    return ids[keep], ids[~keep], bits[keep]


def references():
    return read(check_file(MASKS / "reference.json", REFERENCE_SHA))


def compare(month, year, version, hashes):
    key = f"{month:02}-{year}" + (f"-{version}" if version else "")
    expected = references().get(key)
    if expected is None:
        raise ValueError(f"No saved Step 10C comparison for {key}")
    for field, value in hashes.items():
        if value != expected[field]:
            raise ValueError(f"Step 10C {field} differs from {key}")
    return key


def inputs(source, record, month, year):
    """Follow the Step 10B manifest down to the final filtered files."""
    key = month_name(month)
    folder = source / key
    entry = record["months"][key]
    summary = read(check_file(folder / "summary.json", entry["summary_sha256"]))
    if (
        summary["stage"] != "10B"
        or summary["month"] != month
        or summary["year"] != year
        or entry["regions"] != REGION_COUNTS[month - 1]
        or summary["regions"] != entry["regions"]
    ):
        raise ValueError(f"Expected complete Step 10B coverage for {key} {year}")
    version = summary["version"]
    required = ("v6" if year <= 2025 else "v2") if month == 10 else None
    if version != required:
        raise ValueError(
            f"Expected the released Step 10B version for {key} {year}: {required}"
        )

    files = summary["files"]
    path = check_file(folder / "filtered.npy", files["filtered.npy"])
    table = check_file(folder / "filtered.csv", files["filtered.csv"])
    ids = np.load(path, allow_pickle=False)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) != entry["filtered"]
        or len(ids) != summary["filtered"]["count"]
        or id_hash(ids) != summary["filtered"]["ids_sha256"]
    ):
        raise ValueError(f"Filtered IDs differ from the {key} summary")
    return ids, table, version


def save_blocks(folder, table, month, year, ids, kept, removed, bits):
    """Keep centre coordinates and the contributing region labels from Step 10B."""
    rows, cols = np.divmod(ids, BLOCK_COLS)
    lat = -44 + (rows * 4 + 1.5) * 0.005
    lon = 110 + (cols * 4 + 1.5) * 0.005
    indices = np.searchsorted(ids, kept)
    slots = np.zeros(len(ids), dtype=np.uint16)
    slots[indices] = bits
    cells = 0
    with (
        table.open(encoding="utf-8", newline="") as stream,
        (folder / "blocks.csv").open("x", encoding="utf-8", newline="") as good,
        (folder / "removed.csv").open("x", encoding="utf-8", newline="") as bad,
    ):
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError("Missing filtered CSV header")
        fields = reader.fieldnames + ["modeled_land_slot_bits", "eligible_cells"]
        retained = csv.DictWriter(good, fieldnames=fields)
        excluded = csv.DictWriter(bad, fieldnames=fields)
        retained.writeheader()
        excluded.writeheader()
        for i, (row, bid) in enumerate(zip(reader, ids, strict=True)):
            if (
                int(row["global_block_id"]) != bid
                or int(row["year"]) != year
                or int(row["month"]) != month
                or row["latitude"] != f"{lat[i]:.4f}"
                or row["longitude"] != f"{lon[i]:.4f}"
            ):
                raise ValueError(f"Step 10B CSV mismatch for block {bid}")
            word = int(slots[i])
            cells += word.bit_count()
            row.update(modeled_land_slot_bits=word, eligible_cells=word.bit_count())
            (retained if word else excluded).writerow(row)
    np.savez_compressed(
        folder / "blocks.npz",
        global_block_id=kept,
        centre_latitude=lat[indices],
        centre_longitude=lon[indices],
        modeled_land_slot_bits=bits,
        removed_global_block_id=removed,
    )
    return cells


def process(args, record, month, mask, work):
    name = month_name(month)
    year = record["year"]
    ids, table, version = inputs(args.national_dir, record, month, year)
    owner, info = load_map(month)
    kept, removed, bits = correct(ids, owner, mask)
    hashes = {
        "before": id_hash(ids),
        "kept": id_hash(kept),
        "removed": id_hash(removed),
        "bits": sha256(bits.astype("<u2", copy=False).tobytes()).hexdigest(),
    }
    matched = compare(month, year, version, hashes) if args.compare else None
    folder = work / name
    folder.mkdir()
    cells = save_blocks(folder, table, month, year, ids, kept, removed, bits)
    counts = {
        "regions": len(info["labels"]),
        "before": len(ids),
        "kept": len(kept),
        "removed": len(removed),
        "eligible_cells": cells,
    }
    write(
        folder / "summary.json",
        dict(
            stage="10C",
            year=year,
            month=month,
            version=version,
            **counts,
            map_sha256=str(info["map_sha256"]),
            national_summary_sha256=record["months"][name]["summary_sha256"],
            comparison_sha256=hashes,
            verified_against=matched,
            files={f.name: digest(f) for f in sorted(folder.iterdir())},
        ),
    )
    print(
        f"{name}  {len(ids)} filtered  {len(removed)} removed  "
        f"{len(kept)} retained  {cells} eligible cells"
        + ("  matched" if matched else ""),
        flush=True,
    )
    return dict(**counts, summary_sha256=digest(folder / "summary.json"))


def execute(args):
    mask = load_mask()
    if args.check_assets:
        refs = references()
        policy = read(ROOT / "policies/reference.json")
        if len(refs) != 63 or any(v["before"] != policy[k][1] for k, v in refs.items()):
            raise ValueError("Step 10C references differ from the national releases")
        for month in range(1, 13):
            load_map(month)
        print("Verified land mask, 12 Step 3 maps and 63 comparison records")
        return

    source = args.national_dir
    if not source:
        raise ValueError("Supply --national-dir pointing to a complete Step 10B run")
    source = source.resolve()
    manifest = source / "manifest.json"
    record = read(manifest)
    year = record["year"]
    if (
        source.name.endswith(".partial")
        or record["status"] != "COMPLETE"
        or record["format"] != "wildfire-national-v1"
        or record["stage"] != "10B"
        or record["land_mask_applied"] is not False
        or type(year) is not int
        or not 2021 <= year <= 9999
        or (args.year is not None and year != args.year)
    ):
        raise ValueError(
            "Expected a complete, unmasked Step 10B run for the requested year"
        )
    if not all(month_name(m) in record["months"] for m in args.months):
        raise ValueError(
            "Step 10B run lacks a requested month. Select one with --month"
        )
    out = args.output_dir.resolve()
    if out.is_relative_to(source):
        raise ValueError("Keep land correction outputs outside the Step 10B run")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    final = out / f"land_{year}_{stamp}"
    work = final.with_suffix(".partial")
    work.mkdir(parents=True)
    results = {month_name(m): process(args, record, m, mask, work) for m in args.months}
    write(
        work / "manifest.json",
        {
            "status": "COMPLETE",
            "format": "wildfire-land-v1",
            "year": year,
            "stage": "10C",
            "months": results,
            "regions": sum(v["regions"] for v in results.values()),
            "national_manifest_sha256": digest(manifest),
            "mask_metadata_sha256": METADATA_SHA,
            "reference_comparison": args.compare,
            "land_mask_applied": True,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    work.rename(final)
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--national-dir", type=Path, help="Completed Step 10B run")
    parser.add_argument("--month", type=select_months, dest="months", default="all")
    parser.add_argument(
        "--year", type=int, help="Optionally require this Step 10B year"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/land"))
    parser.add_argument(
        "--compare", action="store_true", help="Require a saved release match"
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
