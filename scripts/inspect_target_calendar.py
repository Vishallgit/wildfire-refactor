#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir  # noqa: E402
from wildfire_pipeline.target_cube import (  # noqa: E402
    build_aso_calendar,
    build_fireseason_calendar,
    read_target_calendar,
    validate_target_calendar_coverage,
)


REPORT_DIR = PROJECT_ROOT / "reports" / "stage3"


def _print_mapping(calendar_df, years: list[int]) -> None:
    for year in years:
        subset = calendar_df[calendar_df["season_year"] == year]
        pairs = " ".join(f"{int(r.target_month):02d}->{r.yyyymm}" for r in subset.itertuples(index=False))
        print(f"season_year {year}: {pairs}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect target NetCDF calendar metadata.")
    parser.add_argument("--print-summary", action="store_true")
    parser.add_argument("--write-reports", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_pipeline_config()
    target_calendar = read_target_calendar(cfg)
    fireseason_calendar = build_fireseason_calendar(cfg)
    aso_calendar = build_aso_calendar(cfg)
    validation = validate_target_calendar_coverage(cfg)

    if args.write_reports:
        ensure_dir(REPORT_DIR)
        atomic_write_csv(target_calendar, REPORT_DIR / "target_calendar_full.csv")
        atomic_write_csv(fireseason_calendar, REPORT_DIR / "fireseason_calendar_2005_2022.csv")
        atomic_write_csv(aso_calendar, REPORT_DIR / "aso_calendar_2005_2022.csv")
        atomic_write_json(REPORT_DIR / "target_calendar_validation.json", validation)

    if args.print_summary:
        print("Target Calendar Inspection")
        print("--------------------------")
        print(f"Target calendar rows: {len(target_calendar)}")
        print(f"First yyyymm: {target_calendar['yyyymm'].iloc[0]}")
        print(f"Last yyyymm: {target_calendar['yyyymm'].iloc[-1]}")
        print(f"Fire-season rows: {len(fireseason_calendar)} missing={int((~fireseason_calendar['band_exists']).sum())}")
        print(f"ASO rows: {len(aso_calendar)} missing={int((~aso_calendar['band_exists']).sum())}")
        print(f"Coverage ok: {validation['ok']}")
        print("Fire-season mappings:")
        _print_mapping(fireseason_calendar, [2005, 2010, 2021, 2022])
        if validation["errors"]:
            print("Errors:")
            for error in validation["errors"]:
                print(f"  {error}")

    return 0 if validation["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
