from __future__ import annotations

import subprocess
from typing import Any

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.path_resolver import resolve_output_root, validate_output_root_policy
from wildfire_pipeline.stage_registry import get_stage


def _validator_command(stage: int, plan: dict[str, Any], require_built: bool = False) -> list[str]:
    entry = get_stage(stage)
    if entry.validate_script_name is None:
        return []
    cmd = ["python", entry.validate_script_name]
    if entry.can_run_for_pairs:
        cmd.extend(["--pairs", *plan["requested_pairs"]])
    if entry.can_run_for_months:
        cmd.extend(["--months", *plan["requested_months"]])
    if entry.can_run_for_season_years and stage >= 4:
        cmd.extend(["--season-years", str(min(plan["season_years"])), str(max(plan["season_years"]))])
    if stage == 8:
        cmd.extend(["--plot-years", *[str(y) for y in plan.get("plot_years", [])]])
        cmd.extend(["--focus-years", *[str(y) for y in plan.get("focus_years", [])]])
    cmd.append("--require-built" if require_built else "--metadata-only")
    return cmd


def _run_command(cmd: list[str]) -> dict[str, Any]:
    if not cmd:
        return {"cmd": [], "returncode": 0, "stdout": "", "stderr": "", "ok": True}
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return {
        "cmd": cmd,
        "returncode": int(proc.returncode),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "ok": int(proc.returncode) == 0,
    }


def _recursive_prerequisites(stage: int) -> list[int]:
    seen: set[int] = set()

    def visit(current: int) -> None:
        for dep in get_stage(current).prerequisites:
            if dep < 3 or dep in seen:
                continue
            seen.add(dep)
            visit(dep)

    visit(stage)
    return sorted(seen)


def validate_pipeline_prerequisites(
    config: PipelineConfig | None,
    plan: dict[str, Any],
    require_built: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    first_stage = min(int(stage) for stage in plan["stage_range"])
    stages_in_plan = {int(stage) for stage in plan["stage_range"]}
    prerequisite_stages = [stage for stage in _recursive_prerequisites(first_stage) if stage not in stages_in_plan]
    results = []
    errors = []
    warnings = []
    output_policy = validate_output_root_policy(resolve_output_root(cfg), config=cfg)
    errors.extend(output_policy["errors"])
    warnings.extend(output_policy["warnings"])
    for stage in prerequisite_stages:
        result = _run_command(_validator_command(stage, plan, require_built=require_built))
        result["stage_number"] = stage
        result["stage_id"] = get_stage(stage).stage_id
        results.append(result)
        if not result["ok"]:
            message = f"Stage {stage} prerequisite validation failed"
            if require_built:
                errors.append(message)
            else:
                warnings.append(message)
    return {
        "ok": not errors,
        "require_built": bool(require_built),
        "first_stage": first_stage,
        "prerequisite_stages_expected_existing": prerequisite_stages,
        "output_root_policy": output_policy,
        "results": results,
        "errors": errors,
        "warnings": warnings,
    }


def run_stage_validators(
    config: PipelineConfig | None,
    plan: dict[str, Any],
    metadata_only: bool = True,
    require_built: bool = False,
) -> dict[str, Any]:
    _ = config or load_pipeline_config()
    validator_results = []
    errors = []
    warnings = []
    for stage in plan["stage_range"]:
        stage = int(stage)
        result = _run_command(_validator_command(stage, plan, require_built=bool(require_built)))
        result["stage_number"] = stage
        result["stage_id"] = get_stage(stage).stage_id
        validator_results.append(result)
        if not result["ok"]:
            message = f"Stage {stage} validator returned {result['returncode']}"
            if require_built:
                errors.append(message)
            else:
                warnings.append(message)
    return {
        "ok": not errors,
        "metadata_only": bool(metadata_only),
        "require_built": bool(require_built),
        "results": validator_results,
        "errors": errors,
        "warnings": warnings,
    }


def validate_pipeline_outputs(
    config: PipelineConfig | None,
    plan: dict[str, Any],
    require_built: bool = False,
) -> dict[str, Any]:
    return run_stage_validators(config, plan, metadata_only=not require_built, require_built=require_built)


def summarize_validation_results(*sections: dict[str, Any]) -> dict[str, Any]:
    errors = []
    warnings = []
    results = []
    for section in sections:
        errors.extend(section.get("errors", []))
        warnings.extend(section.get("warnings", []))
        results.extend(section.get("results", []))
    stage_rows = [
        {
            "stage_number": result.get("stage_number"),
            "stage_id": result.get("stage_id"),
            "ok": result.get("ok"),
            "returncode": result.get("returncode"),
            "cmd": " ".join(result.get("cmd", [])),
        }
        for result in results
    ]
    return {
        "ok": not errors,
        "stage_rows": stage_rows,
        "errors": errors,
        "warnings": warnings,
        "n_errors": len(errors),
        "n_warnings": len(warnings),
    }


def fail_fast_if_required(validation: dict[str, Any], require_success: bool = True) -> None:
    if require_success and not validation.get("ok", False):
        raise RuntimeError("Pipeline validation failed: " + "; ".join(validation.get("errors", [])))
