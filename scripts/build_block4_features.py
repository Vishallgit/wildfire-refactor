#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.block_feature_store import PAIR_ORDER, build_block4_feature_plan, build_block4_feature_store, write_block4_feature_plan  # noqa: E402
from wildfire_pipeline.block_features import expected_block_feature_schema  # noqa: E402
from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.io_utils import atomic_write_json, ensure_dir  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports" / "stage5"
FIRESEASON_MONTH_IDS = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or dry-run shared Stage 5 block4 feature stores.")
    parser.add_argument("--pairs", nargs="+")
    parser.add_argument("--months", nargs="+")
    parser.add_argument("--all-pairs", action="store_true")
    parser.add_argument("--all-months", action="store_true")
    parser.add_argument("--season-years", nargs=2, type=int, default=[2010, 2022])
    parser.add_argument("--build-grouping", action="store_true")
    parser.add_argument("--build-static-block", action="store_true")
    parser.add_argument("--build-dynamic-block", action="store_true")
    parser.add_argument("--build-labels", action="store_true")
    parser.add_argument("--build-pair-views", action="store_true")
    parser.add_argument("--force-grouping", action="store_true")
    parser.add_argument("--force-static", action="store_true")
    parser.add_argument("--force-dynamic", action="store_true")
    parser.add_argument("--force-labels", action="store_true")
    parser.add_argument("--force-pair-views", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--static-chunk", type=int, default=64)
    parser.add_argument("--dynamic-chunk", type=int, default=32)
    parser.add_argument("--write-plan", action="store_true")
    return parser.parse_args(argv)


def _pairs(args: argparse.Namespace) -> list[str]:
    return [p.lower() for p in args.pairs] if args.pairs else PAIR_ORDER


def _months(args: argparse.Namespace) -> list[str] | None:
    if args.months:
        return [m.lower() for m in args.months]
    if args.all_months and not args.all_pairs and not args.pairs:
        return FIRESEASON_MONTH_IDS
    return None


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    execute = bool(args.execute) and not bool(args.dry_run)
    os.environ["WILDFIRE_BLOCK4_YEAR_WORKERS"] = str(max(1, int(args.workers)))
    os.environ["WILDFIRE_BLOCK4_STATIC_CHUNK"] = str(max(4, int(args.static_chunk)))
    os.environ["WILDFIRE_BLOCK4_DYNAMIC_CHUNK"] = str(max(4, int(args.dynamic_chunk)))
    cfg = load_pipeline_config()
    pairs = _pairs(args)
    months = _months(args)
    build_grouping = bool(args.build_grouping)
    build_static = bool(args.build_static_block)
    build_dynamic = bool(args.build_dynamic_block)
    build_labels = bool(args.build_labels)
    build_pair_views = bool(args.build_pair_views)
    if not any([build_grouping, build_static, build_dynamic, build_labels, build_pair_views]):
        build_grouping = build_static = build_dynamic = build_labels = True
        build_pair_views = False

    ensure_dir(REPORT_DIR)
    schema = expected_block_feature_schema(cfg)
    atomic_write_json(REPORT_DIR / "block4_expected_schema.json", schema)
    plan = build_block4_feature_plan(cfg, requested_pairs=pairs, requested_months=months, season_years=args.season_years)
    plan["execute"] = execute
    plan["dry_run"] = not execute
    plan["build_flags"] = {
        "grouping": build_grouping,
        "static_block": build_static,
        "dynamic_block": build_dynamic,
        "labels": build_labels,
        "pair_views": build_pair_views,
    }
    plan["workers"] = {"workers": int(args.workers), "static_chunk": int(args.static_chunk), "dynamic_chunk": int(args.dynamic_chunk)}
    if args.write_plan or not execute:
        write_block4_feature_plan(REPORT_DIR / "block4_feature_build_dry_run_plan.json", plan)

    print("Stage 5 Block4 Feature Build")
    print("----------------------------")
    print(f"Mode: {'EXECUTE' if execute else 'DRY-RUN'}")
    print(f"Requested pairs: {', '.join(plan['requested_pairs'])}")
    print(f"Requested months: {', '.join(plan['requested_months'])}")
    print(f"Season years: {args.season_years[0]}..{args.season_years[1]}")
    print(f"Build grouping: {build_grouping}")
    print(f"Build static block: {build_static}")
    print(f"Build dynamic block: {build_dynamic}")
    print(f"Build labels: {build_labels}")
    print(f"Build pair views: {build_pair_views} (legacy/compatibility, opt-in)")
    print(f"Static block features: {schema['n_static_block_features']}")
    print(f"Dynamic block features: {schema['n_dynamic_block_features']}")
    print(f"Final model features with month category: {schema['n_model_features_with_month_category']}")
    print(f"Label validation source: full burned cube aggregated to block4")
    print(f"Stage 3 candidate bundles existing: {plan['stage3']['candidate_year_bundles_existing']}/{plan['stage3']['candidate_year_bundles_total']}")
    print(f"Stage 4 static raw ok: {plan['stage4']['static_raw_ok']} warnings={plan['stage4']['static_raw_warnings']}")
    print(f"Stage 4 dynamic raw ok: {plan['stage4']['dynamic_raw_ok']} warnings={plan['stage4']['dynamic_raw_warnings']}")
    print(f"Shared block4 root: {plan['shared_block4_root']}")

    blockers = []
    if schema["n_static_block_features"] != 128:
        blockers.append("static block feature count is not 128")
    if schema["n_dynamic_block_features"] != 1152:
        blockers.append("dynamic block feature count is not 1152")
    if schema["n_model_features_with_month_category"] != 1281:
        blockers.append("final model feature count is not 1281")
    if execute and plan["stage3"]["candidate_year_bundles_existing"] != plan["stage3"]["candidate_year_bundles_total"]:
        blockers.append("Stage 3 shared candidate universe is missing for at least one requested year")
    if execute and (plan["stage4"]["static_raw_warnings"] or plan["stage4"]["dynamic_raw_warnings"]):
        blockers.append("Stage 4 shared raw feature stores are missing for at least one requested artifact")
    if blockers:
        print("Blockers:")
        for blocker in blockers:
            print(f"  {blocker}")
        return 2
    if not execute:
        print("Dry-run only: no block4 grouping, feature matrices, labels, or pair views were written.")
        print(f"Plan written: {REPORT_DIR / 'block4_feature_build_dry_run_plan.json'}")
        return 0

    result = build_block4_feature_store(
        cfg,
        requested_pairs=pairs,
        requested_months=months,
        season_years=args.season_years,
        build_grouping=build_grouping,
        build_static=build_static,
        build_dynamic=build_dynamic,
        build_labels=build_labels,
        build_pair_views=build_pair_views,
        force=bool(args.force_grouping or args.force_static or args.force_dynamic or args.force_labels or args.force_pair_views),
        execute=True,
        workers=int(args.workers),
    )
    atomic_write_json(REPORT_DIR / "block4_feature_build_execute_result.json", result)
    print(f"Execute result written: {REPORT_DIR / 'block4_feature_build_execute_result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
