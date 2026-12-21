"""Extract raw wildfire predictors once and expose each forecast's regional windows."""

import argparse
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "02_data_validation"), str(ROOT / "03_spatial_preparation")]
try:
    import numpy as np
    from activity_features import summarize
    from definitions import GRID, select_months
    from feature_store import BITS, check_sources, check_temperatures, inspect_inputs, write_field
    from feature_integrity import feature_hashes
    from feature_validation import SupportRun
    from geometry import cell_area, coordinates
    from regional_extraction import build_layout
    from temporal_windows import source_dates, windows
except ImportError as exc:
    sys.exit(f"{exc}\nKeep Steps 1-5 together and install 05_feature_extraction/requirements.txt")


class Selection:
    """Only keep cells used by a model whose calendar includes this source date."""

    def __init__(self, plans, views, size):
        self.views = views
        self.dates = {m: set(source_dates(plan)) for m, plan in plans.items()}
        self.masks = {m: np.zeros(size, dtype=np.uint16) for m in plans}
        for view in views:
            covered = self.masks[view.month]
            if np.any(covered[view.positions] & view.member_bits):
                raise ValueError("Two regions of the same month claim a native cell")
            covered[view.positions] |= view.member_bits
        self.cache = {}

    def for_date(self, date):
        key = tuple(m for m, dates in self.dates.items() if date == 0 or date in dates)
        if not key:
            raise ValueError(f"No model requests {date}")
        if key not in self.cache:
            bits = self.masks[key[0]].copy()
            for m in key[1:]:
                bits |= self.masks[m]
            self.cache[key] = (bits, [v for v in self.views if v.month in key])
        return self.cache[key]


class ActivityWriter:
    """Stream regional statistics. Static records are emitted only once per region."""

    columns = ("model_month", "region_index", "region_label", "field", "month", "support",
               "valid_native_count", "eligible_native_count", "valid_area_km2", "eligible_area_km2",
               "valid_area_fraction", "availability", "mean", "std", "circular_mean_degrees",
               "circular_resultant_length", "linear_angle_mean_not_recommended")

    def __init__(self, numeric, categories, blocks, shape):
        self.numeric = csv.DictWriter(numeric, fieldnames=self.columns)
        self.numeric.writeheader()
        self.categories = categories
        self.counts = {"numeric": 0, "categorical": 0, "unavailable": 0}
        rows = blocks // (shape[1] // 4)
        self.areas = cell_area(coordinates(shape)[0]).reshape(-1, 4)[rows]

    def add(self, field, date, data, valid_bits, views):
        category = field.role == "categorical_static"
        for view in views:
            pos = view.positions
            member = (view.member_bits[:, None] & BITS) != 0
            valid = ((valid_bits[pos, None] & BITS) != 0)[member]
            areas = np.broadcast_to(self.areas[pos, :, None], (len(pos), 4, 4))
            weights = areas.reshape(-1, 16)[member]
            initial = None
            if view.initial is not None:
                initial = np.broadcast_to(view.initial[:, None], member.shape)[member]
            rows = summarize(field.name, date, data[pos][member], valid, weights, initial,
                             categorical=category)
            for row in rows:
                row.update(model_month=view.month, region_index=view.index, region_label=view.label)
                self.counts["unavailable"] += int(row["availability"] == "UNAVAILABLE")
                if category:
                    self.categories.write(json.dumps(row, allow_nan=False) + "\n")
                    self.counts["categorical"] += 1
                else:
                    self.numeric.writerow(row)
                    self.counts["numeric"] += 1


def extract(data_dir, output_dir, months, year, mode, *, targets_dir=None,
            region=None, full_region_only=False, plan_only=False):
    root = Path(data_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if not months or (region is not None and len(months) != 1):
        raise ValueError("Select a single model month when specifying a region")
    if (targets_dir is None) != full_region_only:
        raise ValueError("Select one of --targets-dir or --full-region-only")
    if output.is_relative_to(root):
        raise ValueError("Choose an output directory outside the predictor inputs")
    if targets_dir is not None and output.is_relative_to(Path(targets_dir).expanduser().resolve()):
        raise ValueError("Keep feature outputs separate from the Step 4 run")

    plans = {month: windows(month, year, mode) for month in sorted(set(months))}
    dates = sorted({date for plan in plans.values() for date in source_dates(plan)})
    inventory = inspect_inputs(root, dates, GRID)
    support = SupportRun(targets_dir, year) if targets_dir is not None else None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    final = output / f"{mode}_{year}_{stamp}"
    work = final.with_suffix(".partial")
    if not plan_only:
        work.mkdir(parents=True, exist_ok=False)
        print(f"Preparing {work}", flush=True)
    blocks, models, views, shape = build_layout(None if plan_only else work, plans, region, support)
    if shape != GRID:
        raise ValueError("Step 3 region grid differs from the predictor grid")
    selection = Selection(plans, views, len(blocks))
    print(f"{len(blocks):,} shared blocks, {len(views)} regions, {len(dates)} unique source months",
          flush=True)
    # Sixteen values plus a two-byte validity mask per block per layer.
    payload_bytes = len(blocks) * (22 * len(dates) * (16 * 4 + 2) + 12 * (16 * 8 + 2))
    print(f"{dates[0]} through {dates[-1]}  {payload_bytes / 1e9:.3f} GB before compression "
          "(values and masks only)", flush=True)
    if plan_only:
        check_sources(inventory)
        print("Plan only. No predictor values read or output files created.")
        return None
    report = dict(year=year, mode=mode, models=models, dates=dates, grid=list(shape),
                  uncompressed_feature_bytes=payload_bytes,
                  shared_blocks=len(blocks), fields=[], initial_support=support is not None,
                  requested_region=region)
    features = work / "features"
    activity_dir = work / "activity"
    features.mkdir()
    activity_dir.mkdir()
    with gzip.open(activity_dir / "numeric.csv.gz", "wt", encoding="utf-8", newline="",
                   compresslevel=1) as numeric, (activity_dir / "categories.jsonl").open(
                       "x", encoding="utf-8") as categories:
        activity = ActivityWriter(numeric, categories, blocks, shape)
        for n, entry in enumerate(inventory, 1):
            print(f"  {n:02d}/{len(inventory)}  {entry[0].name}", flush=True)
            record = write_field(features, entry, dates, blocks, shape, selection, activity)
            report["fields"].append(record)
        report["activity_rows"] = activity.counts

    report["temperatures"] = check_temperatures(features, dates, len(blocks))
    report["feature_sha256"] = feature_hashes(work, report, "both")
    check_sources(inventory)
    warnings = sum(len(field["warnings"]) + sum(len(layer["warnings"]) for layer in field["layers"])
                   for field in report["fields"])
    report.update(status="COMPLETE", warning_count=warnings, finished_utc=datetime.now(timezone.utc).isoformat())
    with (work / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    work.rename(final)
    if warnings or activity.counts["unavailable"]:
        print(f"Review {warnings} warnings and {activity.counts['unavailable']} unavailable summaries",
              file=sys.stderr)
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Root of the 34 predictor files")
    parser.add_argument("--year", required=True, type=int, help="Forecast year, 2021 or later")
    parser.add_argument("--month", required=True, type=select_months, help="January, Jan, 01 or all")
    parser.add_argument("--mode", choices=("forecast", "train", "both"), default="forecast")
    parser.add_argument("--region", help="Optional exact Step 3 region label for a single month")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/features"))
    parser.add_argument("--plan-only", action="store_true",
                        help="Check headers and geography, then estimate the uncompressed feature size")
    coverage = parser.add_mutually_exclusive_group(required=True)
    coverage.add_argument("--targets-dir", type=Path, help="Completed Step 4 train or both run")
    coverage.add_argument("--full-region-only", action="store_true",
                          help="Omit the fixed-support activity summaries")
    args = parser.parse_args(argv)
    if not 2021 <= args.year <= 9999:
        parser.error("Use a forecast year from 2021 to 9999")
    if args.region is not None and len(args.month) != 1:
        parser.error("Choose one month for --region")
    try:
        result = extract(args.data_dir, args.output_dir, args.month, args.year, args.mode,
                         targets_dir=args.targets_dir, region=args.region,
                         full_region_only=args.full_region_only, plan_only=args.plan_only)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, ArithmeticError,
            EOFError, BadZipFile) as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 1
    if result is not None:
        print(f"COMPLETE  {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
