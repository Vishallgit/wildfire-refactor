"""Prepare measured fire outcomes for regional models and retrospective evaluation."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "02_data_validation"), str(ROOT / "03_spatial_preparation")]
try:
    from definitions import load_map, month_name, select_months, verify_region
    from geometry import coordinates, regions
    from target_source import TargetSource
    from target_store import RegionStore
    from temporal_checks import format_month, required_months
except ImportError as exc:
    sys.exit(f"{exc}\nKeep Steps 1-4 together and install 04_target_preparation/requirements.txt")


def schedule(month, year, mode):
    """A training archive ends at the preceding year's matching calendar month."""
    if mode not in {"train", "evaluate", "both"}:
        raise ValueError("Select train, evaluate or both")
    history = required_months(month, year, "train", "target") if mode != "evaluate" else []
    held_out = required_months(month, year, "evaluate", "target") if mode != "train" else []
    return history, held_out


def stores_for_month(month, folder, label):
    owner, info = load_map(month)
    labels = list(map(str, info["labels"]))
    if label is not None and label not in labels:
        raise ValueError(f"Unknown model label {label!r} in {month_name(month)}. Choose from {labels}")
    selected = []
    records = []
    for index, arrays in regions(owner, coordinates()[0], str(info["prefix"])):
        current = labels[index - 1]
        if label is not None and current != label:
            continue
        verify_region(index, arrays, info)
        selected.append(RegionStore(folder, index, current, arrays))
        records.append(dict(index=index, label=current, fragments=len(arrays["global_block_id"])))
        if label is not None:
            break
    if len(selected) != (len(labels) if label is None else 1):
        raise ValueError("Incomplete regional geometry")
    return selected, dict(map_sha256=str(info["map_sha256"]), regions=records)


def run_month(folder, month, year, history, evaluation, source, region=None):
    """Use a single forecast month's geography for every date in its history."""
    folder.mkdir()
    stores, geometry = stores_for_month(month, folder, region)
    frozen = []
    for position, date in enumerate(history, 1):
        if position == 1 or position % 12 == 0 or position == len(history):
            print(f"  History {position}/{len(history)}  {format_month(date)}", flush=True)
        plane = source.read(date)
        for store in stores:
            store.add(date, plane)
        del plane
    for store in stores:
        store.finish(history)
        if store.support is not None:
            frozen.append(dict(fragments=int(store.support.sum()),
                               eligible_cells=int(store.eligible[store.support].sum()),
                               area_km2=float(store.area[store.support].sum())))
    for record, support in zip(geometry["regions"], frozen):
        record["initial_support"] = support
    for date in evaluation:
        print(f"  Evaluation only  {format_month(date)}", flush=True)
        plane = source.read(date)
        for store in stores:
            store.add(date, plane, evaluation=True)
        del plane
    return dict(model_month=month, target_year=year, history=history, evaluation=evaluation,
                initial_support_months=history[:61], **geometry)


def prepare(data_dir, output_dir, months, year, mode, region=None):
    data_dir = Path(data_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.is_relative_to(data_dir):
        raise ValueError("Choose an output location outside the input directory")
    if region is not None and len(months) != 1:
        raise ValueError("A region label belongs to one model month. Choose a single month")
    plans = [(month, *schedule(month, year, mode)) for month in months]
    dates = sorted({date for _, history, evaluation in plans for date in history + evaluation})
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = output_dir / f"{mode}_{year}_{stamp}"
    partial = destination.with_suffix(".partial")
    report = dict(mode=mode, year=year, models=[])
    with TargetSource(data_dir, dates) as source:
        for warning in source.warnings:
            print(f"WARNING  {warning}", file=sys.stderr)
        partial.mkdir(parents=True, exist_ok=False)
        print(f"Preparing {partial}", flush=True)
        for month, history, evaluation in plans:
            name = month_name(month)
            print(f"Model {name}", flush=True)
            record = run_month(partial / name, month, year, history, evaluation, source, region)
            report["models"].append(record)
        report["target"] = source.header

    # Only expose a completed run after readback and source identity checks.
    report.update(status="COMPLETE", finished_utc=datetime.now(timezone.utc).isoformat())
    with (partial / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    partial.rename(destination)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing 01_target")
    parser.add_argument("--month", type=select_months, required=True, help="January, Jan, 1, 01 or all")
    parser.add_argument("--year", type=int, required=True, help="Forecast year, 2021 or later")
    parser.add_argument("--mode", choices=("train", "evaluate", "both"), default="train",
                        help="Historical training data, held-out observations, or separate stores for both")
    parser.add_argument("--region", help="Exact Step 3 label for one month. For December region 10, "
                                         "use 10.0 (outer) or 10.1 (middle). Omit for all regions.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/targets"))
    args = parser.parse_args(argv)
    if not 2021 <= args.year <= 9999:
        parser.error("Use a forecast year from 2021 to 9999")
    if args.region is not None and len(args.month) != 1:
        parser.error("Use --region only with a single month")
    try:
        result = prepare(args.data_dir, args.output_dir, args.month, args.year, args.mode, args.region)
    except (ValueError, RuntimeError, KeyError, OSError, BadZipFile, EOFError, OverflowError) as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 1
    print(f"COMPLETE  {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
