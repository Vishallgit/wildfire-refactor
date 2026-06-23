#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.dynamic_catalog import build_dynamic_source_catalog, validate_dynamic_source_catalog  # noqa: E402
from wildfire_pipeline.feature_engineering import (  # noqa: E402
    expected_dynamic_feature_names,
    expected_static_history_feature_names,
    validate_dynamic_feature_names,
    validate_static_history_feature_names,
)
from wildfire_pipeline.io_utils import atomic_write_json, ensure_dir  # noqa: E402
from wildfire_pipeline.raw_feature_store import build_raw_feature_plan, build_raw_feature_stores  # noqa: E402
from wildfire_pipeline.static_catalog import build_static_source_catalog, validate_static_source_catalog  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports" / "stage4"
FIRESEASON_MONTH_IDS = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or dry-run Stage 4 shared raw feature stores.")
    month_group = parser.add_mutually_exclusive_group()
    month_group.add_argument("--months", nargs="+")
    month_group.add_argument("--all-months", action="store_true")
    parser.add_argument("--season-years", nargs=2, type=int, default=[2010, 2022])
    parser.add_argument("--build-static-history", action="store_true")
    parser.add_argument("--build-dynamic-anchors", action="store_true")
    parser.add_argument("--force-static", action="store_true")
    parser.add_argument("--force-dynamic", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--dynamic-source-workers", type=int, default=1)
    parser.add_argument("--dynamic-assembly-workers", type=int, default=2)
    parser.add_argument("--write-plan", action="store_true")
    return parser.parse_args(argv)


def _requested_months(args: argparse.Namespace, cfg) -> list[str]:
    if args.months:
        return [cfg.get_month_spec(m).month_id for m in args.months]
    return FIRESEASON_MONTH_IDS


def _write_expected_schemas() -> None:
    static_names = expected_static_history_feature_names()
    dynamic_names = expected_dynamic_feature_names()
    atomic_write_json(
        REPORT_DIR / "static_history_expected_schema.json",
        {
            "n_features": len(static_names),
            "feature_names": static_names,
            "validation": validate_static_history_feature_names(static_names),
        },
    )
    atomic_write_json(
        REPORT_DIR / "dynamic_expected_schema.json",
        {
            "n_dynamic_features": len(dynamic_names),
            "dynamic_feature_names": dynamic_names,
            "validation": validate_dynamic_feature_names(dynamic_names),
        },
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    execute = bool(args.execute) and not bool(args.dry_run)
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    os.environ["WILDFIRE_DYNAMIC_SOURCE_WORKERS"] = str(max(1, int(args.dynamic_source_workers)))
    os.environ["WILDFIRE_DYNAMIC_ASSEMBLY_WORKERS"] = str(max(1, int(args.dynamic_assembly_workers)))

    cfg = load_pipeline_config()
    months = _requested_months(args, cfg)
    build_static = bool(args.build_static_history)
    build_dynamic = bool(args.build_dynamic_anchors)
    if not build_static and not build_dynamic:
        build_static = True
        build_dynamic = True

    ensure_dir(REPORT_DIR)
    _write_expected_schemas()
    plan = build_raw_feature_plan(cfg, requested_months=months, season_years=args.season_years)
    plan["execute"] = execute
    plan["dry_run"] = not execute
    plan["build_flags"] = {"static_history": build_static, "dynamic_anchors": build_dynamic}
    plan["workers"] = {
        "workers": int(args.workers),
        "dynamic_source_workers": int(args.dynamic_source_workers),
        "dynamic_assembly_workers": int(args.dynamic_assembly_workers),
    }
    if args.write_plan or not execute:
        atomic_write_json(REPORT_DIR / "raw_feature_build_dry_run_plan.json", plan)

    static_catalog = build_static_source_catalog(cfg)
    dynamic_catalog = build_dynamic_source_catalog(cfg)
    static_validation = validate_static_source_catalog(static_catalog, cfg)
    dynamic_validation = validate_dynamic_source_catalog(dynamic_catalog, cfg)
    schema_static = validate_static_history_feature_names(expected_static_history_feature_names())
    schema_dynamic = validate_dynamic_feature_names(expected_dynamic_feature_names())

    print("Stage 4 Raw Feature Build")
    print("-------------------------")
    print(f"Mode: {'EXECUTE' if execute else 'DRY-RUN'}")
    print(f"Requested months: {', '.join(months)}")
    print(f"Season years: {args.season_years[0]}..{args.season_years[1]}")
    print(f"Build static/history: {build_static}")
    print(f"Build dynamic anchors: {build_dynamic}")
    print(f"Static/history features: {len(expected_static_history_feature_names())} ok={schema_static['ok']}")
    print(f"Dynamic features: {len(expected_dynamic_feature_names())} ok={schema_dynamic['ok']}")
    print(f"Exact slope feature present: {'Slope_nc_Aus_005_slope' in expected_static_history_feature_names()}")
    print(f"Static source catalog ok: {static_validation['ok']}")
    print(f"Dynamic source catalog ok: {dynamic_validation['ok']}")
    print(f"Candidate year bundles existing: {sum(1 for row in plan['candidate_rows'] if row['candidate_universe_exists'])}/{len(plan['candidate_rows'])}")
    print(f"Static/history root: {plan['static_history_root']}")
    print(f"Dynamic anchor root: {plan['dynamic_anchor_root']}")

    blockers = []
    if not schema_static["ok"]:
        blockers.extend(schema_static["errors"])
    if not schema_dynamic["ok"]:
        blockers.extend(schema_dynamic["errors"])
    if not static_validation["ok"]:
        blockers.append(f"static source catalog failed: {static_validation}")
    if not dynamic_validation["ok"]:
        blockers.append(f"dynamic source catalog failed: {dynamic_validation}")
    if execute and any(not row["candidate_universe_exists"] for row in plan["candidate_rows"]):
        blockers.append("Stage 3 shared candidate universe is missing for at least one requested season year")
    if blockers:
        print("Blockers:")
        for blocker in blockers:
            print(f"  {blocker}")
        return 2

    if not execute:
        print("Dry-run only: no static/history or dynamic anchor matrices were written.")
        print(f"Plan written: {REPORT_DIR / 'raw_feature_build_dry_run_plan.json'}")
        return 0

    result = build_raw_feature_stores(
        cfg,
        requested_months=months,
        season_years=args.season_years,
        build_static=build_static,
        build_dynamic=build_dynamic,
        force=bool(args.force_static or args.force_dynamic),
        execute=True,
        workers=int(args.workers),
    )
    atomic_write_json(REPORT_DIR / "raw_feature_build_execute_result.json", result)
    print(f"Execute result written: {REPORT_DIR / 'raw_feature_build_execute_result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
