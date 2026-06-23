#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.io_utils import atomic_write_json, ensure_dir  # noqa: E402
from wildfire_pipeline.raw_feature_store import build_raw_feature_plan, write_raw_feature_plan  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports" / "stage4"
FIRESEASON_MONTH_IDS = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Stage 4 raw feature store plan without heavy computation.")
    month_group = parser.add_mutually_exclusive_group()
    month_group.add_argument("--months", nargs="+", help="Requested target months, e.g. aug sep.")
    month_group.add_argument("--all-months", action="store_true", help="Use all 12 target months.")
    parser.add_argument("--season-years", nargs=2, type=int, default=[2010, 2022])
    parser.add_argument("--show-paths", action="store_true")
    parser.add_argument("--check-artifacts", action="store_true")
    parser.add_argument("--write-plan", action="store_true")
    return parser.parse_args(argv)


def _requested_months(args: argparse.Namespace, cfg) -> list[str]:
    if args.months:
        return [cfg.get_month_spec(m).month_id for m in args.months]
    return FIRESEASON_MONTH_IDS


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_pipeline_config()
    months = _requested_months(args, cfg)
    plan = build_raw_feature_plan(cfg, requested_months=months, season_years=args.season_years)
    plan["check_artifacts"] = bool(args.check_artifacts)
    ensure_dir(REPORT_DIR)
    if args.write_plan:
        write_raw_feature_plan(REPORT_DIR / "raw_feature_inspect_plan.json", plan)
        atomic_write_json(REPORT_DIR / "raw_feature_build_dry_run_plan.json", plan)

    print("Stage 4 Raw Feature Plan")
    print("------------------------")
    print(f"Requested months: {', '.join(months)}")
    print(f"Season years: {args.season_years[0]}..{args.season_years[1]}")
    print(f"Unique dynamic anchors required: {len(plan['anchor_specs'])}")
    for spec in plan["anchor_specs"]:
        offset = int(spec["anchor_calendar_year_offset_from_season_year"])
        targets = ",".join(spec["target_months_that_use_this_anchor"])
        print(f"  anchor_month_{int(spec['anchor_month']):02d} offset={offset} targets={targets}")
    print(f"Static/history features: {plan['feature_contract']['n_static_history_features']}")
    print(f"Dynamic features: {plan['feature_contract']['n_dynamic_features']}")
    print(f"Slope feature present: {plan['feature_contract']['slope_feature_present']}")
    print(f"Candidate universe root: {plan['candidate_universe_root']}")
    if args.show_paths:
        print(f"Static/history root: {plan['static_history_root']}")
        print(f"Dynamic anchor root: {plan['dynamic_anchor_root']}")
        print(f"Static matrix example: {plan['expected_paths']['static_matrix_example']}")
        print(f"Dynamic matrix example: {plan['expected_paths']['dynamic_matrix_example']}")
    if args.check_artifacts:
        candidate_existing = sum(1 for row in plan["candidate_rows"] if row["candidate_universe_exists"])
        candidate_total = len(plan["candidate_rows"])
        print(f"Candidate year bundles existing: {candidate_existing}/{candidate_total}")
        for row in plan["candidate_rows"]:
            if row["candidate_universe_exists"]:
                print(f"  season_year_{row['season_year']}: candidate_count={row['candidate_count']}")
    if args.write_plan:
        print(f"Plan written: {REPORT_DIR / 'raw_feature_inspect_plan.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
