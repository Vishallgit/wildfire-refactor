"""Step 11. Measure national block and 500 m cell recall against observed fires."""

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import BadZipFile

import metrics
import numpy as np
import predictions
from definitions import load_map, select_months
from generate_report import write_report
from observations import open_observations
from policy_context import write
from predictions import land_water
from selection import digest, read


def check_assets():
    """Cross-check reference forecasts against the two independent Step 10 tables."""
    blocks = land_water.references()
    cells = read(predictions.STEP10 / "configs" / "cell_reference.json")
    reference = metrics.references()
    for m in range(1, 13):
        load_map(m)
        for y in range(2021, 2026):
            key = f"{m:02}-{y}"
            b = blocks[key + ("-v6" if m == 10 else "")]
            date = y * 100 + m
            for scale, expected in [
                ("blocks", b["kept"]),
                ("cells", cells[key]["selected_sha256"]),
            ]:
                if reference[date, scale]["predicted_sha256"] != expected:
                    raise ValueError(f"Incorrect Step 10 reference for {date} {scale}")
    print(
        "Verified the mask, 12 region maps and 120 forecast references. No scores calculated."
    )


def evaluate_month(date, forecast, mask, observations, reference, work):
    """Evaluate positive locations across the entire modelled land domain."""
    blocks, cells, eligible, land = predictions.locations(forecast, date % 100, mask)
    burned, known = observations(date, eligible)
    allowed = int(np.count_nonzero(eligible))
    folder = work / str(date)
    folder.mkdir()
    summary = {
        "year": date // 100,
        "month": date % 100,
        "regions": land["regions"],
        "version": land["version"],
        "map_sha256": land["map_sha256"],
        "land_manifest_sha256": forecast.cells_doc["land_manifest_sha256"],
        "cells_manifest_sha256": forecast.cells_hash,
        "modelled_land_cells": allowed,
        "known_cells": known,
        "unknown_cells": allowed - known,
    }
    rows = []
    for scale, predicted, observed in [
        ("blocks", blocks, metrics.parent_blocks(burned)),
        ("cells", cells, burned),
    ]:
        scores, flags = metrics.score(date, scale, predicted, observed)
        hashes = metrics.fingerprints(predicted, observed, flags)
        if reference is not None:
            metrics.compare(reference, date, scale, scores, hashes)
        output = folder / f"{scale}_matches.npz"
        np.savez_compressed(output, observed_ids=observed, matched_by_radius=flags)
        summary[scale] = {
            "predicted": len(predicted),
            "observed": len(observed),
            "matched": [r["matched"] for r in scores],
            **hashes,
            "file_sha256": digest(output),
        }
        rows.extend(scores)
    write(folder / "summary.json", summary)
    print(
        f"{date}  {len(rows)} results" + ("  matched" if reference is not None else ""),
        flush=True,
    )
    return rows, digest(folder / "summary.json")


def execute(args):
    if args.check_assets and (args.compare or args.verify_history):
        raise ValueError("Run --check-assets separately from historical comparisons")
    mask = land_water.load_mask()
    if args.check_assets:
        check_assets()
        return
    runs = predictions.runs(args)
    reference = metrics.references() if args.compare or args.verify_history else None
    if reference is not None:
        dates = {date for date, _ in reference}
        if args.verify_history and set(runs) != dates:
            raise ValueError(
                "--verify-history requires all 60 months from January 2021 to December 2025"
            )
        if set(runs) - dates:
            raise ValueError(
                f"No historical comparison for {sorted(set(runs) - dates)}"
            )

    out = args.output_dir.resolve()
    inputs = {p for pair in runs.values() for p in (pair.land, pair.cells)}
    if args.targets_dir:
        inputs.add(args.targets_dir.resolve())
    if any(out.is_relative_to(path) for path in inputs):
        raise ValueError("Keep evaluation outputs outside completed input runs")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    final = out / f"evaluation_{stamp}"
    work = final.with_suffix(".partial")
    rows = []
    summaries = {}
    with open_observations(args.data_dir, args.targets_dir, runs) as observations:
        work.mkdir(parents=True)
        for date, forecast in runs.items():
            scores, checksum = evaluate_month(
                date, forecast, mask, observations, reference, work
            )
            summaries[str(date)] = checksum
            rows.extend(scores)

    metrics.export_csv(work / "results.csv", rows)
    metrics.export_csv(work / "pooled.csv", metrics.pool(rows))
    write_report(work / "report.html", rows)
    compared = len(rows) if reference is not None else 0
    write(
        work / "manifest.json",
        {
            "stage": "11",
            "status": "COMPLETE",
            "format": "wildfire-evaluation-v1",
            "observations": "step4" if args.targets_dir else "netcdf",
            "mask_metadata_sha256": land_water.METADATA_SHA,
            "months": summaries,
            "radii_km": metrics.RADII,
            "results": len(rows),
            "verified_results": compared,
            "reference_sha256": metrics.REFERENCE_SHA if compared else None,
            "files": {f.name: digest(f) for f in sorted(work.iterdir()) if f.is_file()},
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    work.rename(final)
    unit = "month" if len(runs) == 1 else "months"
    print(
        f"{len(runs)} {unit}, {len(rows)} results, {compared} verified against release records"
    )
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--land-dir", type=Path, help="Completed Step 10C run")
    parser.add_argument("--cells-dir", type=Path, help="Matching Step 10D run")
    parser.add_argument(
        "--month",
        type=select_months,
        dest="months",
        help="Name, number or all (default)",
    )
    parser.add_argument("--year", type=int, help="Require this forecast year")
    parser.add_argument(
        "--runs-csv", type=Path, help="Batch table with year,month,land_dir,cells_dir"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-dir", type=Path, help="Input root containing 01_target")
    source.add_argument(
        "--targets-dir", type=Path, help="Completed Step 4 evaluation run"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Require release matches for each requested month",
    )
    parser.add_argument(
        "--verify-history",
        action="store_true",
        help="Require all 720 release matches for 2021-2025",
    )
    parser.add_argument(
        "--check-assets",
        action="store_true",
        help="Check the offline reference and geometry",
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
        IndexError,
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
