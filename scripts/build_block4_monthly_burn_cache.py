#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.block4_monthly_burn_cache import (  # noqa: E402
    build_block4_monthly_burn_cache,
    build_block4_monthly_burn_cache_plan,
    validate_block4_monthly_burn_cache,
)
from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.io_utils import atomic_write_json, ensure_dir  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports" / "block4_monthly_burn_cache"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build reusable block4 monthly burned-area cache.")
    parser.add_argument("--start-month", default=None, help="First calendar month YYYY-MM. Defaults to first target band.")
    parser.add_argument("--end-month", default="2022-12", help="Last calendar month YYYY-MM.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-plan", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--require-built", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_pipeline_config()
    ensure_dir(REPORT_DIR)
    if args.validate_only:
        validation = validate_block4_monthly_burn_cache(cfg, require_exists=bool(args.require_built))
        atomic_write_json(REPORT_DIR / "block4_monthly_burn_cache_validation.json", validation)
        print("Block4 Monthly Burn Cache Validation")
        print("------------------------------------")
        print(f"Root: {validation['root']}")
        print(f"Require built: {validation['require_exists']}")
        print(f"Rows checked: {len(validation['rows'])}")
        print(f"OK: {validation['ok']}")
        if validation["errors"]:
            print("Errors:")
            for error in validation["errors"][:20]:
                print(f"  {error}")
            return 2
        return 0

    execute = bool(args.execute) and not bool(args.dry_run)
    plan = build_block4_monthly_burn_cache_plan(cfg, start_month=args.start_month, end_month=args.end_month)
    plan["execute"] = execute
    plan["dry_run"] = not execute
    plan["workers"] = int(args.workers)
    plan["force"] = bool(args.force)
    if args.write_plan or not execute:
        atomic_write_json(REPORT_DIR / "block4_monthly_burn_cache_plan.json", plan)

    print("Block4 Monthly Burn Cache Build")
    print("-------------------------------")
    print(f"Mode: {'EXECUTE' if execute else 'DRY-RUN'}")
    print(f"Root: {plan['root']}")
    print(f"Target NetCDF: {plan['target_netcdf']}")
    print(f"Months: {plan['first_month']}..{plan['last_month']} ({plan['month_count']})")
    print(f"Block grid shape: {plan['block_grid_shape']}")
    print(f"Workers: {int(args.workers)}")
    if not execute:
        print("Dry-run only: no monthly burned arrays were written.")
        print(f"Plan written: {REPORT_DIR / 'block4_monthly_burn_cache_plan.json'}")
        return 0

    result = build_block4_monthly_burn_cache(
        cfg,
        start_month=args.start_month,
        end_month=args.end_month,
        workers=max(1, int(args.workers)),
        force=bool(args.force),
        execute=True,
    )
    atomic_write_json(REPORT_DIR / "block4_monthly_burn_cache_execute_result.json", result["manifest"])
    print(f"Manifest: {result['manifest']['root']}/block4_monthly_burn_cache_manifest.json")
    print(f"Inventory: {result['manifest']['inventory']}")
    print(f"Months written/reused: {len(result['rows'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
