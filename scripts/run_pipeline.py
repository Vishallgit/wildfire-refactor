#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.io_utils import atomic_write_json, ensure_dir  # noqa: E402
from wildfire_pipeline.path_resolver import resolve_output_root, validate_output_root_policy  # noqa: E402
from wildfire_pipeline.pipeline_plan import build_pipeline_plan, print_pipeline_plan, write_pipeline_plan  # noqa: E402
from wildfire_pipeline.pipeline_runner import run_pipeline_plan  # noqa: E402
from wildfire_pipeline.pipeline_validation import fail_fast_if_required, validate_pipeline_prerequisites  # noqa: E402
from wildfire_pipeline.rebuild_strategy import validate_force_flags_against_stage_range  # noqa: E402
from wildfire_pipeline.run_manifest import create_run_manifest  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports" / "stage9"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Production pipeline driver for Stage 3 through Stage 8.")
    parser.add_argument("--months", nargs="+")
    parser.add_argument("--pairs", nargs="+")
    parser.add_argument("--all-months", action="store_true")
    parser.add_argument("--all-pairs", action="store_true")
    parser.add_argument("--season-years", nargs=2, type=int, default=[2010, 2022])
    parser.add_argument("--plot-years", nargs="+", type=int, default=[2019, 2020, 2021, 2022])
    parser.add_argument("--focus-years", nargs="+", type=int, default=[2021, 2022])
    parser.add_argument("--from-stage", type=int, default=3)
    parser.add_argument("--to-stage", type=int, default=8)
    parser.add_argument("--stages", nargs="+", type=int)
    parser.add_argument("--skip-stage", nargs="+", type=int, default=[])
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-plan", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--resume-run-id")
    parser.add_argument("--stop-after-stage", type=int)
    parser.add_argument("--force-targets", action="store_true")
    parser.add_argument("--force-candidate-universe", action="store_true")
    parser.add_argument("--force-labels", action="store_true")
    parser.add_argument("--force-static", action="store_true")
    parser.add_argument("--force-dynamic", action="store_true")
    parser.add_argument("--force-grouping", action="store_true")
    parser.add_argument("--force-static-block", action="store_true")
    parser.add_argument("--force-dynamic-block", action="store_true")
    parser.add_argument("--force-block-labels", action="store_true")
    parser.add_argument("--force-pair-views", action="store_true")
    parser.add_argument(
        "--build-pair-views",
        action="store_true",
        help="Build legacy pair compatibility views. Off by default for the canonical reusable feature-store path.",
    )
    parser.add_argument("--force-monthly-store", action="store_true")
    parser.add_argument("--force-train-matrices", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--force-repredict", action="store_true")
    parser.add_argument("--force-threshold-audit", action="store_true")
    parser.add_argument("--force-final-outputs", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dynamic-source-workers", type=int, default=1)
    parser.add_argument("--dynamic-assembly-workers", type=int, default=2)
    parser.add_argument("--block-workers", type=int, default=2)
    parser.add_argument("--row-chunk", type=int, default=100000)
    parser.add_argument("--prediction-row-chunk", type=int, default=200000)
    parser.add_argument("--save-alert-packages", action="store_true")
    parser.add_argument("--save-maps", action="store_true")
    parser.add_argument("--save-contact-sheets", action="store_true")
    parser.add_argument("--build-combined-all-months", action="store_true")
    parser.add_argument(
        "--require-persistent-output-root",
        action="store_true",
        help="Fail if output root is local Lambda instance storage. Persistent roots must be outside operational-seasonal.",
    )
    parser.add_argument(
        "--allow-ephemeral-output-root",
        action="store_true",
        help=(
            "Explicitly allow cheaper local temporary output, for example "
            "export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs. "
            "Never write outputs under operational-seasonal raw-data roots."
        ),
    )
    return parser.parse_args(argv)


def _options_from_args(args: argparse.Namespace, execute: bool) -> dict:
    return {
        "execute": execute,
        "stages": args.stages,
        "skip_stages": args.skip_stage,
        "write_plan": bool(args.write_plan),
        "skip_existing": bool(args.skip_existing),
        "resume_run_id": args.resume_run_id,
        "stop_after_stage": args.stop_after_stage,
        "force_targets": bool(args.force_targets),
        "force_candidate_universe": bool(args.force_candidate_universe),
        "force_labels": bool(args.force_labels),
        "force_static": bool(args.force_static),
        "force_dynamic": bool(args.force_dynamic),
        "force_grouping": bool(args.force_grouping),
        "force_static_block": bool(args.force_static_block),
        "force_dynamic_block": bool(args.force_dynamic_block),
        "force_block_labels": bool(args.force_block_labels),
        "force_pair_views": bool(args.force_pair_views),
        "build_pair_views": bool(args.build_pair_views),
        "force_monthly_store": bool(args.force_monthly_store),
        "force_train_matrices": bool(args.force_train_matrices),
        "force_retrain": bool(args.force_retrain),
        "force_repredict": bool(args.force_repredict),
        "force_threshold_audit": bool(args.force_threshold_audit),
        "force_final_outputs": bool(args.force_final_outputs),
        "workers": int(args.workers),
        "dynamic_source_workers": int(args.dynamic_source_workers),
        "dynamic_assembly_workers": int(args.dynamic_assembly_workers),
        "block_workers": int(args.block_workers),
        "row_chunk": int(args.row_chunk),
        "prediction_row_chunk": int(args.prediction_row_chunk),
        "save_alert_packages": bool(args.save_alert_packages),
        "save_maps": bool(args.save_maps),
        "save_contact_sheets": bool(args.save_contact_sheets),
        "build_combined_all_months": bool(args.build_combined_all_months),
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not any([args.months, args.pairs, args.all_months, args.all_pairs]):
        print("Scope is required. Use --months, --pairs, --all-months, or --all-pairs.")
        return 2
    execute = bool(args.execute) and not bool(args.dry_run)
    cfg = load_pipeline_config()
    output_root = resolve_output_root(cfg)
    output_policy = validate_output_root_policy(
        output_root,
        allow_ephemeral=bool(args.allow_ephemeral_output_root),
        require_persistent=bool(args.require_persistent_output_root),
        config=cfg,
    )
    if not output_policy["ok"]:
        print("Refusing to run with invalid output root.")
        for error in output_policy["errors"]:
            print(f"ERROR: {error}")
        print("Do not write outputs inside /lambda/nfs/operational-seasonal or /home/ubuntu/operational-seasonal.")
        return 2
    for warning in output_policy["warnings"]:
        print(f"WARNING: {warning}")
    if output_policy["storage_type"] == "local ephemeral":
        print("Output root storage type: local ephemeral")
        print("Copy important final outputs elsewhere before shutting down the Lambda instance.")
    ensure_dir(REPORT_DIR)
    options = _options_from_args(args, execute)
    plan = build_pipeline_plan(
        cfg,
        requested_months=args.months,
        requested_pairs=args.pairs,
        all_months=bool(args.all_months),
        all_pairs=bool(args.all_pairs),
        season_years=args.season_years,
        from_stage=int(args.from_stage),
        to_stage=int(args.to_stage),
        plot_years=args.plot_years,
        focus_years=args.focus_years,
        options=options,
    )
    if args.resume_run_id:
        plan["resume_run_id"] = args.resume_run_id
    force_validation = validate_force_flags_against_stage_range(plan.get("force_flags", {}), plan["stage_range"])
    plan["force_flag_validation"] = force_validation
    write_pipeline_plan(REPORT_DIR / "pipeline_dry_run_plan.json", plan)
    atomic_write_json(REPORT_DIR / "run_manifest_example.json", create_run_manifest(cfg, plan))
    print_pipeline_plan(plan)
    if force_validation["warnings"]:
        print("Force flag warnings:")
        for warning in force_validation["warnings"]:
            print(f"  {warning}")
    if not execute:
        print("Dry-run only: no stage scripts were executed.")
        print(f"Plan written: {REPORT_DIR / 'pipeline_dry_run_plan.json'}")
        print(f"Run manifest example written: {REPORT_DIR / 'run_manifest_example.json'}")
        run_pipeline_plan(cfg, plan, execute=False)
        return 0
    prereq = validate_pipeline_prerequisites(cfg, plan, require_built=True)
    fail_fast_if_required(prereq, require_success=True)
    result = run_pipeline_plan(cfg, plan, execute=True)
    atomic_write_json(REPORT_DIR / "pipeline_execute_result.json", result)
    return 0 if result.get("status") in {"succeeded"} or str(result.get("status", "")).startswith("stopped_after_stage") else 2


if __name__ == "__main__":
    raise SystemExit(main())
