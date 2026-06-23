#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.canonical_feature_store import (  # noqa: E402
    FIRESEASON_MONTH_IDS,
    build_canonical_feature_plan,
    build_canonical_feature_store,
    canonical_feature_root,
    validate_canonical_feature_store,
    write_month_view_manifests,
)
from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.io_utils import atomic_write_json, ensure_dir  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports" / "canonical_feature_store"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build one reusable canonical feature store for all requested target months. "
            "Heavy arrays are written once in shared Stage3/4/5 roots; month views are manifests."
        )
    )
    month_group = parser.add_mutually_exclusive_group()
    month_group.add_argument("--months", nargs="+", help="Target month IDs or numbers, e.g. aug sep oct or 8 9 10.")
    month_group.add_argument("--all-months", action="store_true", help="Build all 12 fire-season months.")
    parser.add_argument("--season-years", nargs=2, type=int, default=[2010, 2022])
    parser.add_argument("--skip-stage3", action="store_true")
    parser.add_argument("--skip-stage4", action="store_true")
    parser.add_argument("--skip-burn-cache", action="store_true", help="Skip the dense block4 monthly burn cache.")
    parser.add_argument("--skip-stage5", action="store_true")
    parser.add_argument("--views-only", action="store_true", help="Only write month-view manifests over existing shared arrays.")
    parser.add_argument("--no-drift-profile", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--allow-heavy-feature-rebuild",
        action="store_true",
        help=(
            "Explicit approval gate for rebuilding heavy Stage3/Stage4/Stage5 feature roots. "
            "Do not use this flag unless the user has approved a heavy rebuild for the current modelling task."
        ),
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--burn-cache-workers", type=int, default=4)
    parser.add_argument("--dynamic-source-workers", type=int, default=2)
    parser.add_argument("--dynamic-assembly-workers", type=int, default=4)
    parser.add_argument("--block-workers", type=int, default=6)
    parser.add_argument("--sample-rows", type=int, default=20000)
    parser.add_argument("--write-plan", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--require-built", action="store_true")
    return parser.parse_args(argv)


def requested_months(cfg, args: argparse.Namespace) -> list[str]:
    if args.months:
        return [cfg.get_month_spec(month).month_id for month in args.months]
    return list(FIRESEASON_MONTH_IDS)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    execute = bool(args.execute) and not bool(args.dry_run)
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    os.environ["WILDFIRE_DYNAMIC_SOURCE_WORKERS"] = str(max(1, int(args.dynamic_source_workers)))
    os.environ["WILDFIRE_DYNAMIC_ASSEMBLY_WORKERS"] = str(max(1, int(args.dynamic_assembly_workers)))

    cfg = load_pipeline_config()
    months = requested_months(cfg, args)
    years = list(range(int(args.season_years[0]), int(args.season_years[1]) + 1))
    ensure_dir(REPORT_DIR)

    if args.validate_only:
        validation = validate_canonical_feature_store(
            cfg,
            months=months,
            season_years=years,
            require_exists=bool(args.require_built),
        )
        atomic_write_json(REPORT_DIR / "canonical_feature_store_validation.json", validation)
        print("Canonical feature-store validation")
        print(f"Root: {canonical_feature_root(cfg)}")
        print(f"Months: {', '.join(months)}")
        print(f"Season years: {years[0]}..{years[-1]}")
        print(f"Require built: {bool(args.require_built)}")
        print(f"OK: {validation['ok']}")
        if validation["errors"]:
            print("Errors:")
            for error in validation["errors"][:50]:
                print(f"  {error}")
        if validation["warnings"]:
            print("Warnings:")
            for warning in validation["warnings"][:50]:
                print(f"  {warning}")
        return 0 if validation["ok"] else 2

    plan = build_canonical_feature_plan(cfg, months=months, season_years=years)
    plan["execute"] = execute
    plan["dry_run"] = not execute
    plan["build_flags"] = {
        "stage3": not bool(args.skip_stage3 or args.views_only),
        "stage4": not bool(args.skip_stage4 or args.views_only),
        "block4_monthly_burn_cache": not bool(args.skip_burn_cache or args.views_only),
        "stage5": not bool(args.skip_stage5 or args.views_only),
        "month_views": True,
        "drift_profile": not bool(args.no_drift_profile),
        "force": bool(args.force),
        "allow_heavy_feature_rebuild": bool(args.allow_heavy_feature_rebuild),
    }
    plan["workers"] = {
        "workers": int(args.workers),
        "burn_cache_workers": int(args.burn_cache_workers),
        "dynamic_source_workers": int(args.dynamic_source_workers),
        "dynamic_assembly_workers": int(args.dynamic_assembly_workers),
        "block_workers": int(args.block_workers),
        "sample_rows": int(args.sample_rows),
    }
    if args.write_plan or not execute:
        atomic_write_json(REPORT_DIR / "canonical_feature_store_plan.json", plan)

    print("Canonical Feature Store Build")
    print("-----------------------------")
    print(f"Mode: {'EXECUTE' if execute else 'DRY-RUN'}")
    print(f"Root: {canonical_feature_root(cfg)}")
    print(f"Months: {', '.join(months)}")
    print(f"Season years: {years[0]}..{years[-1]}")
    print(f"Build Stage 3: {plan['build_flags']['stage3']}")
    print(f"Build Stage 4: {plan['build_flags']['stage4']}")
    print(f"Build block4 monthly burn cache: {plan['build_flags']['block4_monthly_burn_cache']}")
    print(f"Build Stage 5: {plan['build_flags']['stage5']}")
    print("Build pair-specific views: False")
    print(f"Build drift profile: {plan['build_flags']['drift_profile']}")
    print("Heavy arrays copied into month views: False")

    heavy_rebuild_steps = [
        name
        for name in ("stage3", "stage4", "stage5")
        if plan["build_flags"][name]
    ]
    if execute and heavy_rebuild_steps and not args.allow_heavy_feature_rebuild:
        print()
        print("REFUSING HEAVY FEATURE REBUILD")
        print("------------------------------")
        print(
            "This command would rebuild heavy feature roots: "
            + ", ".join(step.upper() for step in heavy_rebuild_steps)
        )
        print("Rule: ask the user before any heavy feature rebuild for monthly modelling.")
        print("Use existing canonical/month views when possible.")
        print("If the user explicitly approves the rebuild, rerun with --allow-heavy-feature-rebuild.")
        return 3

    if not execute:
        print("Dry-run only: no arrays or month-view manifests were written.")
        print(f"Plan written: {REPORT_DIR / 'canonical_feature_store_plan.json'}")
        return 0

    if args.views_only:
        result = {"execute": True, "month_views": write_month_view_manifests(cfg, months=months, season_years=years)}
    else:
        result = build_canonical_feature_store(
            cfg,
            months=months,
            season_years=years,
            build_stage3=not bool(args.skip_stage3),
            build_stage4=not bool(args.skip_stage4),
            build_burn_cache=not bool(args.skip_burn_cache),
            build_stage5=not bool(args.skip_stage5),
            build_views=True,
            build_drift=not bool(args.no_drift_profile),
            force=bool(args.force),
            execute=True,
            workers=int(args.workers),
            burn_cache_workers=int(args.burn_cache_workers),
            dynamic_source_workers=int(args.dynamic_source_workers),
            dynamic_assembly_workers=int(args.dynamic_assembly_workers),
            block_workers=int(args.block_workers),
            sample_rows=int(args.sample_rows),
        )
    atomic_write_json(REPORT_DIR / "canonical_feature_store_execute_result.json", result)
    validation = result.get("validation") or validate_canonical_feature_store(
        cfg, months=months, season_years=years, require_exists=True
    )
    print(f"Execute result written: {REPORT_DIR / 'canonical_feature_store_execute_result.json'}")
    print(f"Validation OK: {validation.get('ok')}")
    print(f"Canonical root: {canonical_feature_root(cfg)}")
    return 0 if validation.get("ok", False) else 2


if __name__ == "__main__":
    raise SystemExit(main())
