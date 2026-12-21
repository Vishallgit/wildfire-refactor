"""Build a portable Australian wildfire atlas for one or more forecast months."""

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import BadZipFile

import prepare_map_data as maps
from definitions import select_months
from export_predictions import export_date, finish
from historical_comparison import DIGESTS, History
from policy_context import write
from verify_atlas import file_hashes, verify


def execute(args):
    history = History()
    mask = maps.land_water.load_mask()
    if args.check_assets:
        if args.compare or args.verify_history:
            raise ValueError("Run --check-assets separately from release comparisons")
        import evaluate

        evaluate.check_assets()
        print("Checked 12 block histories and geographic assets")
        return
    runs = maps.predictions.runs(args)
    evaluations = maps.evaluations(args.evaluation_dir, runs)
    reference = (
        maps.metrics.references() if args.compare or args.verify_history else None
    )
    if args.verify_history and set(evaluations) != {d for d, _ in reference}:
        raise ValueError(
            "--verify-history requires Step 11 results for all 60 months of 2021-2025"
        )

    out = args.output_dir.resolve()
    inputs = {p for r in runs.values() for p in (r.land, r.cells)}
    inputs.update(p.resolve() for p in args.evaluation_dir)
    if any(out.is_relative_to(p) for p in inputs):
        raise ValueError("Choose an output directory outside the input runs")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    final = out / f"atlas_{stamp}"
    work = final.with_suffix(".partial")
    work.mkdir(parents=True)
    issues = []
    sources = {}
    for date, pair in runs.items():
        issue, data, score_hash = maps.prepare(
            date, pair, evaluations.get(date), mask, reference
        )
        history.update(date, data["blocks"]["predicted"])
        export_date(work, date, data, history.geography)
        issues.append(issue)
        sources[str(date)] = {
            "land_manifest_sha256": pair.cells_doc["land_manifest_sha256"],
            "cells_manifest_sha256": pair.cells_hash,
            "evaluation_summary_sha256": score_hash,
        }
        print(
            f"{date}  {issue['blocks']['predicted']:,} blocks  {issue['cells']['predicted']:,} cells  "
            + ("evaluated" if score_hash else "forecast only"),
            flush=True,
        )
    finish(work, issues, history)
    record = {
        "format": "wildfire-atlas-v1",
        "stage": "12",
        "status": "COMPLETE",
        "sources": sources,
        "assets": DIGESTS,
        "months": len(issues),
        "evaluated": len(evaluations),
        "matched_forecasts": len(runs) if reference else 0,
        "verified_results": len(evaluations) * 12 if reference else 0,
        "files": file_hashes(work),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    verify(work, record)
    write(work / "manifest.json", record)
    work.rename(final)
    print(
        f"{len(issues)} issues, {len(issues) * 2} PNG maps and {len(issues) * 2} coordinate files"
    )
    return final


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--land-dir", type=Path, help="Completed Step 10C run")
    p.add_argument("--cells-dir", type=Path, help="Matching Step 10D run")
    p.add_argument(
        "--month", dest="months", type=select_months, help="One month or all (default)"
    )
    p.add_argument("--year", type=int, help="Require this forecast year")
    p.add_argument(
        "--runs-csv",
        type=Path,
        help="Step 11 batch table: year,month,land_dir,cells_dir",
    )
    p.add_argument(
        "--evaluation-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional Step 11 directory. Repeat for separate years. Unmatched dates show forecasts only.",
    )
    p.add_argument("--output-dir", type=Path, default=Path("outputs/atlas"))
    p.add_argument(
        "--compare",
        action="store_true",
        help="Require exact release forecasts and any supplied historical scores",
    )
    p.add_argument(
        "--verify-history",
        action="store_true",
        help="Require all 720 historical results and verify any additional forecasts",
    )
    p.add_argument(
        "--check-assets", action="store_true", help="Check the local assets only"
    )
    try:
        final = execute(p.parse_args(argv))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        ArithmeticError,
        IndexError,
        EOFError,
        BadZipFile,
        csv.Error,
    ) as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 1
    if final:
        print(f"COMPLETE  {final / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
