from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_write_json
from wildfire_pipeline.model_store import PAIR_ORDER, season_years_from_arg
from wildfire_pipeline.path_resolver import output_root_storage_type, resolve_output_root, resolve_pair_paths
from wildfire_pipeline.stage_registry import StageEntry, get_stage, list_stages, validate_stage_registry


FIRESEASON_MONTH_IDS = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]


def _range_arg(years: list[int]) -> list[str]:
    if not years:
        return []
    return [str(min(years)), str(max(years))]


def _flag(enabled: bool, name: str) -> list[str]:
    return [name] if enabled else []


def _options(options: dict[str, Any] | None = None) -> dict[str, Any]:
    return dict(options or {})


def resolve_stage_range(
    from_stage: int = 3,
    to_stage: int = 8,
    stages: list[int] | tuple[int, ...] | None = None,
    skip_stages: list[int] | tuple[int, ...] | None = None,
) -> list[int]:
    if stages:
        selected = sorted({int(stage) for stage in stages})
    else:
        start = int(from_stage)
        end = int(to_stage)
        if start > end:
            raise ValueError(f"from_stage {start} must be <= to_stage {end}")
        selected = list(range(start, end + 1))
    skip = {int(stage) for stage in (skip_stages or [])}
    selected = [stage for stage in selected if stage not in skip]
    for stage in selected:
        get_stage(stage)
    if not selected:
        raise ValueError("stage range is empty after applying skips")
    return selected


def group_requested_months_by_pair(config: PipelineConfig, requested_months: list[str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for month_id in requested_months:
        month = config.get_month_spec(month_id)
        grouped.setdefault(month.pair_id, [])
        if month.month_id not in grouped[month.pair_id]:
            grouped[month.pair_id].append(month.month_id)
    return grouped


def resolve_requested_scope(
    config: PipelineConfig | None = None,
    requested_months: list[str] | None = None,
    requested_pairs: list[str] | None = None,
    all_months: bool = False,
    all_pairs: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    months: list[str] = []
    pairs: list[str] = []
    if all_months:
        months.extend(FIRESEASON_MONTH_IDS)
    if all_pairs:
        pairs.extend(PAIR_ORDER)
    if requested_months:
        for month in requested_months:
            month_id = cfg.get_month_spec(month).month_id
            if month_id not in months:
                months.append(month_id)
    if requested_pairs:
        for pair in requested_pairs:
            pair_id = cfg.get_pair_spec(pair).pair_id
            if pair_id not in pairs:
                pairs.append(pair_id)
    for pair_id in pairs:
        for month_id in cfg.get_pair_spec(pair_id).months:
            if month_id not in months:
                months.append(month_id)
    if months:
        grouped = group_requested_months_by_pair(cfg, months)
        for pair_id in grouped:
            if pair_id not in pairs:
                pairs.append(pair_id)
    if not months and not pairs:
        raise ValueError("No scope supplied. Use --months, --pairs, --all-months, or --all-pairs.")
    pairs = [pair for pair in PAIR_ORDER if pair in set(pairs)]
    if not months:
        months = [month for pair in pairs for month in cfg.get_pair_spec(pair).months]
    grouped = group_requested_months_by_pair(cfg, months)
    return {
        "requested_months": months,
        "requested_pairs": pairs,
        "grouped_months_by_pair": grouped,
        "scope_note": "months and pairs are resolved as a union; shared feature artifacts are canonical, pair views are legacy opt-in",
    }


def required_pairs_for_scope(scope: dict[str, Any]) -> list[str]:
    return list(scope["requested_pairs"])


def required_months_for_scope(scope: dict[str, Any]) -> list[str]:
    return list(scope["requested_months"])


def required_anchor_specs_for_scope(config: PipelineConfig, requested_months: list[str]) -> list[dict[str, Any]]:
    specs = []
    seen: set[tuple[int, int]] = set()
    for month_id in requested_months:
        month = config.get_month_spec(month_id)
        key = (int(month.anchor_month), int(month.anchor_calendar_year_offset_from_season_year))
        if key in seen:
            continue
        seen.add(key)
        specs.append(
            {
                "anchor_month": int(month.anchor_month),
                "anchor_calendar_year_offset_from_season_year": int(month.anchor_calendar_year_offset_from_season_year),
                "target_months_that_use_this_anchor": [
                    config.get_month_spec(other).month_id
                    for other in requested_months
                    if int(config.get_month_spec(other).anchor_month) == int(month.anchor_month)
                    and int(config.get_month_spec(other).anchor_calendar_year_offset_from_season_year)
                    == int(month.anchor_calendar_year_offset_from_season_year)
                ],
            }
        )
    return specs


def dependency_plan_for_stage(stage: int, selected_stages: list[int]) -> dict[str, Any]:
    entry = get_stage(stage)
    missing_from_plan = [dep for dep in entry.prerequisites if dep not in selected_stages and dep >= 3]
    return {
        "stage_number": int(stage),
        "stage_id": entry.stage_id,
        "prerequisites": list(entry.prerequisites),
        "prerequisites_in_plan": [dep for dep in entry.prerequisites if dep in selected_stages],
        "prerequisites_expected_existing": missing_from_plan,
        "stage7_optional_for_stage8": int(stage) == 8,
    }


def estimate_major_artifacts(config: PipelineConfig, scope: dict[str, Any], stage_range: list[int]) -> dict[str, Any]:
    years = scope["season_years"]
    months = scope["requested_months"]
    pairs = scope["requested_pairs"]
    return {
        "n_pairs": len(pairs),
        "n_months": len(months),
        "n_season_years": len(years),
        "n_pair_year_month_units": len(months) * len(years),
        "n_pair_model_roots": len(pairs),
        "stage_numbers": stage_range,
        "pair_output_roots": {pair: str(resolve_pair_paths(pair, config)["final_output_root"]) for pair in pairs},
    }


def _scope_args_for_stage(stage: int, plan: dict[str, Any]) -> list[str]:
    months = list(plan["requested_months"])
    pairs = list(plan["requested_pairs"])
    all_months = set(months) == set(FIRESEASON_MONTH_IDS)
    all_pairs = set(pairs) == set(PAIR_ORDER)
    if stage == 3:
        return ["--all-pairs"] if all_pairs else ["--pairs", *pairs]
    args: list[str] = []
    if get_stage(stage).can_run_for_pairs:
        args.extend(["--all-pairs"] if all_pairs else ["--pairs", *pairs])
    if get_stage(stage).can_run_for_months:
        args.extend(["--all-months"] if all_months else ["--months", *months])
    return args


def _build_stage_command(stage: int, plan: dict[str, Any], execute: bool | None = None) -> list[str]:
    entry = get_stage(stage)
    if entry.script_name is None:
        return []
    opts = dict(plan.get("options", {}))
    is_execute = bool(plan["execute"] if execute is None else execute)
    cmd = ["python", entry.script_name]
    cmd.extend(_scope_args_for_stage(stage, plan))
    if entry.can_run_for_season_years:
        cmd.extend(["--season-years", *_range_arg(plan["season_years"])])
    if stage == 3:
        cmd.extend(["--build-fireseason-cube", "--build-aso-cube", "--build-candidate-universe", "--build-labels"])
        cmd.extend(["--workers", str(int(opts.get("workers", 8)))])
        if any(opts.get(flag) for flag in ["force_targets", "force_candidate_universe", "force_labels"]):
            cmd.append("--force")
    elif stage == 4:
        cmd.extend(["--build-static-history", "--build-dynamic-anchors"])
        cmd.extend(["--workers", str(int(opts.get("workers", 6)))])
        cmd.extend(["--dynamic-source-workers", str(int(opts.get("dynamic_source_workers", 1)))])
        cmd.extend(["--dynamic-assembly-workers", str(int(opts.get("dynamic_assembly_workers", 2)))])
        cmd.extend(_flag(bool(opts.get("force_static")), "--force-static"))
        cmd.extend(_flag(bool(opts.get("force_dynamic")), "--force-dynamic"))
    elif stage == 5:
        cmd.extend(["--build-grouping", "--build-static-block", "--build-dynamic-block", "--build-labels"])
        cmd.extend(_flag(bool(opts.get("build_pair_views")), "--build-pair-views"))
        cmd.extend(["--workers", str(int(opts.get("block_workers", 2)))])
        cmd.extend(["--static-chunk", str(int(opts.get("static_chunk", 64)))])
        cmd.extend(["--dynamic-chunk", str(int(opts.get("dynamic_chunk", 32)))])
        cmd.extend(_flag(bool(opts.get("force_grouping")), "--force-grouping"))
        cmd.extend(_flag(bool(opts.get("force_static_block")), "--force-static"))
        cmd.extend(_flag(bool(opts.get("force_dynamic_block")), "--force-dynamic"))
        cmd.extend(_flag(bool(opts.get("force_block_labels")), "--force-labels"))
        cmd.extend(_flag(bool(opts.get("force_pair_views")), "--force-pair-views"))
    elif stage == 6:
        cmd.extend(["--build-monthly-store", "--build-train-matrices", "--train", "--predict", "--evaluate"])
        cmd.extend(["--row-chunk", str(int(opts.get("row_chunk", 100000)))])
        cmd.extend(["--prediction-row-chunk", str(int(opts.get("prediction_row_chunk", 200000)))])
        cmd.extend(_flag(bool(opts.get("force_monthly_store")), "--force-monthly-store"))
        cmd.extend(_flag(bool(opts.get("force_train_matrices")), "--force-train-matrices"))
        cmd.extend(_flag(bool(opts.get("force_retrain")), "--force-retrain"))
        cmd.extend(_flag(bool(opts.get("force_repredict")), "--force-repredict"))
    elif stage == 7:
        cmd.extend(["--policies", "all", "--objective", "candidate_f1"])
        cmd.extend(_flag(bool(opts.get("save_alert_packages")), "--save-alert-packages"))
        if opts.get("force_threshold_audit"):
            cmd.append("--force")
    elif stage == 8:
        if plan.get("plot_years"):
            cmd.extend(["--plot-years", *[str(y) for y in plan["plot_years"]]])
        if plan.get("focus_years"):
            cmd.extend(["--focus-years", *[str(y) for y in plan["focus_years"]]])
        cmd.extend(_flag(bool(opts.get("save_maps")), "--save-maps"))
        cmd.extend(_flag(bool(opts.get("save_alert_packages")), "--save-alert-packages"))
        cmd.extend(_flag(bool(opts.get("save_contact_sheets")), "--save-contact-sheets"))
        cmd.extend(_flag(bool(opts.get("build_combined_all_months")), "--build-combined-all-months"))
        if opts.get("force_final_outputs"):
            cmd.append("--force")
    cmd.append("--execute" if is_execute else "--dry-run")
    if opts.get("write_plan", True):
        cmd.append("--write-plan")
    return cmd


def build_pipeline_plan(
    config: PipelineConfig | None = None,
    requested_months: list[str] | None = None,
    requested_pairs: list[str] | None = None,
    all_months: bool = False,
    all_pairs: bool = False,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    from_stage: int = 3,
    to_stage: int = 8,
    plot_years: list[int] | tuple[int, ...] | None = None,
    focus_years: list[int] | tuple[int, ...] | None = None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    opts = _options(options)
    years = season_years_from_arg(cfg, season_years)
    scope = resolve_requested_scope(cfg, requested_months, requested_pairs, all_months, all_pairs)
    scope["season_years"] = years
    stage_range = resolve_stage_range(from_stage, to_stage, opts.get("stages"), opts.get("skip_stages"))
    output_root = resolve_output_root(cfg)
    execute = bool(opts.get("execute", False))
    raw_root = str(cfg.global_config["paths"]["raw_data_root"])
    storage_type = output_root_storage_type(output_root)
    plan: dict[str, Any] = {
        "schema_version": 1,
        "output_root": str(output_root),
        "raw_data_root": raw_root,
        "warning": (
            "Local Lambda output roots are cheaper but ephemeral after restart or termination. "
            "Do not set WILDFIRE_OUTPUT_ROOT inside operational-seasonal raw-data roots."
        ),
        "storage_type": storage_type,
        "ephemeral_output_root": storage_type == "local ephemeral",
        "missing_artifacts_note": "Missing artifacts are expected before a from-scratch rebuild when the plan includes building their stages.",
        "requested_months": scope["requested_months"],
        "requested_pairs": scope["requested_pairs"],
        "grouped_months_by_pair": scope["grouped_months_by_pair"],
        "scope_note": scope["scope_note"],
        "season_years": years,
        "plot_years": [int(y) for y in (plot_years or [2019, 2020, 2021, 2022])],
        "focus_years": [int(y) for y in (focus_years or [2021, 2022])],
        "stage_range": stage_range,
        "execute": execute,
        "dry_run": not execute,
        "force_flags": {key: value for key, value in opts.items() if key.startswith("force_")},
        "options": opts,
        "stage_registry_validation": validate_stage_registry(),
        "anchor_specs": required_anchor_specs_for_scope(cfg, scope["requested_months"]),
        "artifact_estimate": estimate_major_artifacts(cfg, {**scope, "season_years": years}, stage_range),
        "stages": [],
    }
    for stage in stage_range:
        entry = get_stage(stage)
        command = _build_stage_command(stage, plan, execute=execute)
        dry_run_command = _build_stage_command(stage, {**plan, "execute": False}, execute=False)
        plan["stages"].append(
            {
                "stage_number": stage,
                "stage_id": entry.stage_id,
                "description": entry.description,
                "script_name": entry.script_name,
                "validate_script_name": entry.validate_script_name,
                "heavy_stage": entry.heavy_stage,
                "command": command,
                "command_display": " ".join(command) if command else "validation/config stage only",
                "dry_run_command": dry_run_command,
                "expected_major_outputs": list(entry.expected_major_outputs),
                "prerequisite_checks": dependency_plan_for_stage(stage, stage_range),
            }
        )
    return plan


def write_pipeline_plan(path: str | Path, plan: dict[str, Any]) -> Path:
    return atomic_write_json(path, plan)


def load_pipeline_plan(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def print_pipeline_plan(plan: dict[str, Any]) -> None:
    print("Stage 9 Pipeline Plan")
    print("---------------------")
    print(f"Mode: {'EXECUTE' if plan.get('execute') else 'DRY-RUN'}")
    print(f"Output root: {plan['output_root']}")
    print(f"Raw data root: {plan['raw_data_root']}")
    print(f"Requested pairs: {', '.join(plan['requested_pairs'])}")
    print(f"Requested months: {', '.join(plan['requested_months'])}")
    print(f"Season years: {min(plan['season_years'])}..{max(plan['season_years'])}")
    print(f"Plot years: {', '.join(str(y) for y in plan['plot_years'])}")
    print(f"Focus years: {', '.join(str(y) for y in plan['focus_years'])}")
    print(f"Stage range: {', '.join(str(s) for s in plan['stage_range'])}")
    print("Grouped months by pair:")
    for pair, months in plan["grouped_months_by_pair"].items():
        print(f"  {pair}: {', '.join(months)}")
    print("Canonical shared feature store: True")
    print("Legacy pair compatibility views: opt-in")
    print("Commands:")
    for stage in plan["stages"]:
        print(f"  Stage {stage['stage_number']} {stage['stage_id']}: {stage['command_display']}")
