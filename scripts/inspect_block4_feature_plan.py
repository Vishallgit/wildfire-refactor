#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.block_feature_store import PAIR_ORDER, build_block4_feature_plan, write_block4_feature_plan  # noqa: E402
from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.io_utils import ensure_dir  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports" / "stage5"
FIRESEASON_MONTH_IDS = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Stage 5 shared block4 feature-store plan.")
    parser.add_argument("--pairs", nargs="+")
    parser.add_argument("--months", nargs="+")
    parser.add_argument("--all-pairs", action="store_true")
    parser.add_argument("--all-months", action="store_true")
    parser.add_argument("--season-years", nargs=2, type=int, default=[2010, 2022])
    parser.add_argument("--show-paths", action="store_true")
    parser.add_argument("--check-artifacts", action="store_true")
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
    cfg = load_pipeline_config()
    pairs = _pairs(args)
    months = _months(args)
    plan = build_block4_feature_plan(cfg, requested_pairs=pairs, requested_months=months, season_years=args.season_years)
    ensure_dir(REPORT_DIR)
    if args.write_plan:
        write_block4_feature_plan(REPORT_DIR / "block4_feature_inspect_plan.json", plan)
        write_block4_feature_plan(REPORT_DIR / "block4_feature_build_dry_run_plan.json", plan)

    print("Stage 5 Block4 Feature Plan")
    print("---------------------------")
    print(f"Requested pairs: {', '.join(plan['requested_pairs'])}")
    print(f"Requested months: {', '.join(plan['requested_months'])}")
    print(f"Season years: {args.season_years[0]}..{args.season_years[1]}")
    print(f"Unique dynamic anchors required: {len(plan['anchor_specs'])}")
    for anchor in plan["anchor_specs"]:
        targets = ",".join(anchor["target_months_that_use_this_anchor"])
        print(f"  anchor_month_{int(anchor['anchor_month']):02d} offset={int(anchor['anchor_calendar_year_offset_from_season_year'])} targets={targets}")
    print(f"Static block features: {plan['feature_contract']['static_block_features']}")
    print(f"Dynamic block features: {plan['feature_contract']['dynamic_block_features']}")
    print(f"Final model features with month category: {plan['feature_contract']['final_model_features']}")
    print(f"Label validation source: {plan['feature_contract']['label_validation_source']}")
    print(f"Shared block4 root: {plan['shared_block4_root']}")
    if args.show_paths:
        print("Pair compatibility roots:")
        for pair, root in plan["pair_compatibility_roots"].items():
            print(f"  {pair}: {root}")
        if plan["expected_shared_paths"]:
            first = plan["expected_shared_paths"][0]
            print(f"Example grouping dir: {first['grouping_dir']}")
            print(f"Example static block path: {first['static_block']}")
        if plan["expected_dynamic_paths"]:
            print(f"Example dynamic block path: {plan['expected_dynamic_paths'][0]['path']}")
    if args.check_artifacts:
        print(
            "Stage 3 candidate bundles existing: "
            f"{plan['stage3']['candidate_year_bundles_existing']}/{plan['stage3']['candidate_year_bundles_total']}"
        )
        print(f"Stage 4 static raw ok: {plan['stage4']['static_raw_ok']} warnings={plan['stage4']['static_raw_warnings']}")
        print(f"Stage 4 dynamic raw ok: {plan['stage4']['dynamic_raw_ok']} warnings={plan['stage4']['dynamic_raw_warnings']}")
    if args.write_plan:
        print(f"Plan written: {REPORT_DIR / 'block4_feature_inspect_plan.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

