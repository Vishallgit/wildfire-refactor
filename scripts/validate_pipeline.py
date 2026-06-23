#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir  # noqa: E402
from wildfire_pipeline.path_resolver import resolve_output_root, validate_output_root_policy  # noqa: E402
from wildfire_pipeline.pipeline_plan import build_pipeline_plan  # noqa: E402
from wildfire_pipeline.pipeline_validation import (  # noqa: E402
    run_stage_validators,
    summarize_validation_results,
    validate_pipeline_prerequisites,
)


REPORT_DIR = PROJECT_ROOT / "reports" / "stage9"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate production pipeline prerequisites and stage outputs.")
    parser.add_argument("--months", nargs="+")
    parser.add_argument("--pairs", nargs="+")
    parser.add_argument("--all-months", action="store_true")
    parser.add_argument("--all-pairs", action="store_true")
    parser.add_argument("--season-years", nargs=2, type=int, default=[2010, 2022])
    parser.add_argument("--from-stage", type=int, default=3)
    parser.add_argument("--to-stage", type=int, default=8)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--require-built", action="store_true")
    parser.add_argument("--write-summary", action="store_true")
    parser.add_argument(
        "--allow-ephemeral-output-root",
        action="store_true",
        help="Acknowledge that local Lambda output roots may be lost when the instance is stopped.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not any([args.months, args.pairs, args.all_months, args.all_pairs]):
        print("Scope is required. Use --months, --pairs, --all-months, or --all-pairs.")
        return 2
    cfg = load_pipeline_config()
    output_policy = validate_output_root_policy(
        resolve_output_root(cfg),
        allow_ephemeral=bool(args.allow_ephemeral_output_root),
        config=cfg,
    )
    if not output_policy["ok"]:
        print("Refusing to validate with invalid output root.")
        for error in output_policy["errors"]:
            print(f"ERROR: {error}")
        return 2
    for warning in output_policy["warnings"]:
        print(f"WARNING: {warning}")
    ensure_dir(REPORT_DIR)
    plan = build_pipeline_plan(
        cfg,
        requested_months=args.months,
        requested_pairs=args.pairs,
        all_months=bool(args.all_months),
        all_pairs=bool(args.all_pairs),
        season_years=args.season_years,
        from_stage=int(args.from_stage),
        to_stage=int(args.to_stage),
        options={"execute": False, "write_plan": False},
    )
    require_built = bool(args.require_built)
    prereq = validate_pipeline_prerequisites(cfg, plan, require_built=require_built)
    stage_validation = run_stage_validators(cfg, plan, metadata_only=not require_built, require_built=require_built)
    summary = summarize_validation_results(prereq, stage_validation)
    payload = {
        "ok": summary["ok"],
        "metadata_only": not require_built,
        "require_built": require_built,
        "requested_pairs": plan["requested_pairs"],
        "requested_months": plan["requested_months"],
        "grouped_months_by_pair": plan["grouped_months_by_pair"],
        "season_years": plan["season_years"],
        "stage_range": plan["stage_range"],
        "output_root_policy": output_policy,
        "prerequisites": prereq,
        "stage_validation": stage_validation,
        "summary": summary,
    }
    atomic_write_json(REPORT_DIR / "pipeline_validation_summary.json", payload)
    inventory = pd.DataFrame(summary["stage_rows"])
    if inventory.empty:
        inventory = pd.DataFrame(columns=["stage_number", "stage_id", "ok", "returncode", "cmd"])
    atomic_write_csv(inventory, REPORT_DIR / "pipeline_stage_inventory.csv")
    print("Stage 9 Pipeline Validation")
    print("---------------------------")
    print(f"Metadata only: {not require_built}")
    print(f"Require built: {require_built}")
    print(f"Requested pairs: {', '.join(plan['requested_pairs'])}")
    print(f"Requested months: {', '.join(plan['requested_months'])}")
    print(f"Stage range: {', '.join(str(s) for s in plan['stage_range'])}")
    print("Grouped months by pair:")
    for pair, months in plan["grouped_months_by_pair"].items():
        print(f"  {pair}: {', '.join(months)}")
    for row in summary["stage_rows"]:
        print(f"  Stage {row['stage_number']} {row['stage_id']}: ok={row['ok']} returncode={row['returncode']}")
    print(f"Errors: {summary['n_errors']}")
    print(f"Warnings: {summary['n_warnings']}")
    print(f"Summary written: {REPORT_DIR / 'pipeline_validation_summary.json'}")
    print(f"Inventory written: {REPORT_DIR / 'pipeline_stage_inventory.csv'}")
    return 0 if summary["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
