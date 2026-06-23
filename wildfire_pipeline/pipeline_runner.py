from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_write_json
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.pipeline_plan import _build_stage_command
from wildfire_pipeline.resource_utils import configure_runtime_environment
from wildfire_pipeline.run_manifest import (
    create_run_manifest,
    ensure_run_dirs,
    finalize_run_manifest,
    read_run_manifest,
    record_stage_status,
    write_run_manifest,
)
from wildfire_pipeline.stage_registry import StageEntry, get_stage


def build_stage_command(stage_entry: StageEntry, plan: dict[str, Any], execute: bool = False) -> list[str]:
    return _build_stage_command(int(stage_entry.stage_number), plan, execute=execute)


def stream_subprocess_output(proc: subprocess.Popen, log_file) -> int:
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
        log_file.write(line)
        log_file.flush()
    return int(proc.wait())


def run_subprocess_command(cmd: list[str], log_path: str | Path, env: dict[str, str] | None = None) -> int:
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    configure_runtime_environment()
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    with target.open("w", encoding="utf-8") as log_file:
        log_file.write("$ " + " ".join(cmd) + "\n")
        log_file.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=merged_env,
        )
        return stream_subprocess_output(proc, log_file)


def handle_stage_failure(
    manifest: dict[str, Any],
    stage_number: int,
    command: list[str],
    log_path: str | Path,
    returncode: int,
    manifest_path: str | Path,
) -> dict[str, Any]:
    record_stage_status(
        manifest,
        stage_number,
        "failed",
        command=command,
        log_path=str(log_path),
        returncode=int(returncode),
        finished_at=timestamp_utc(),
    )
    finalize_run_manifest(manifest, success=False)
    write_run_manifest(manifest_path, manifest)
    return manifest


def write_stage_run_record(
    record_dir: str | Path,
    stage_number: int,
    payload: dict[str, Any],
) -> Path:
    path = Path(record_dir) / f"stage_{int(stage_number)}_record.json"
    return atomic_write_json(path, payload)


def resume_from_manifest(output_root: str | Path, run_id: str) -> dict[str, Any]:
    path = Path(output_root) / "pipeline_runs" / str(run_id) / "run_manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Cannot resume missing run manifest: {path}")
    return read_run_manifest(path)


def _validator_command(stage: int, plan: dict[str, Any], require_built: bool = True) -> list[str]:
    entry = get_stage(stage)
    if entry.validate_script_name is None:
        return []
    cmd = ["python", entry.validate_script_name]
    if entry.can_run_for_pairs:
        pairs = plan["requested_pairs"]
        cmd.extend(["--pairs", *pairs])
    if entry.can_run_for_months:
        months = plan["requested_months"]
        cmd.extend(["--months", *months])
    if entry.can_run_for_season_years and stage >= 4:
        cmd.extend(["--season-years", str(min(plan["season_years"])), str(max(plan["season_years"]))])
    if stage == 8:
        cmd.extend(["--plot-years", *[str(y) for y in plan.get("plot_years", [])]])
        cmd.extend(["--focus-years", *[str(y) for y in plan.get("focus_years", [])]])
    cmd.append("--require-built" if require_built else "--metadata-only")
    return cmd


def _stage_complete(stage: int, plan: dict[str, Any], run_dirs: dict[str, Path]) -> bool:
    cmd = _validator_command(stage, plan, require_built=True)
    if not cmd:
        return False
    log_path = run_dirs["logs"] / f"stage_{stage}_skip_existing_validation.log"
    return run_subprocess_command(cmd, log_path) == 0


def stop_after_stage(stage: int | None, current_stage: int) -> bool:
    return stage is not None and int(current_stage) >= int(stage)


def run_stage_command(stage_entry: StageEntry, plan: dict[str, Any], execute: bool = False) -> dict[str, Any]:
    cmd = build_stage_command(stage_entry, plan, execute=execute)
    if not cmd:
        return {"stage_number": stage_entry.stage_number, "status": "no_command", "command": []}
    if not execute:
        print(" ".join(cmd))
        return {"stage_number": stage_entry.stage_number, "status": "planned", "command": cmd}
    raise RuntimeError("run_stage_command execute mode requires run_pipeline_plan so logs and manifests can be recorded")


def run_pipeline_plan(
    config: PipelineConfig | None,
    plan: dict[str, Any],
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    if not execute:
        print("Dry-run pipeline commands:")
        for stage in plan["stages"]:
            cmd = stage.get("command") or []
            print(f"  Stage {stage['stage_number']}: {' '.join(cmd) if cmd else 'no command'}")
        return {"execute": False, "status": "planned", "commands": [stage.get("command", []) for stage in plan["stages"]]}

    output_root = Path(plan["output_root"])
    run_id = str(plan.get("resume_run_id") or plan.get("run_id") or "")
    if run_id:
        manifest = resume_from_manifest(output_root, run_id)
        manifest["status"] = "resumed"
    else:
        manifest = create_run_manifest(cfg, plan)
        run_id = manifest["run_id"]
    run_dirs = ensure_run_dirs(output_root, run_id)
    manifest_path = run_dirs["manifest"]
    write_run_manifest(manifest_path, manifest)
    skip_existing = bool(plan.get("options", {}).get("skip_existing", False))
    stop_after = plan.get("options", {}).get("stop_after_stage")
    for stage_payload in plan["stages"]:
        stage = int(stage_payload["stage_number"])
        entry = get_stage(stage)
        command = build_stage_command(entry, plan, execute=True)
        log_path = run_dirs["logs"] / f"stage_{stage}_{entry.stage_id}.log"
        started = timestamp_utc()
        if skip_existing and _stage_complete(stage, plan, run_dirs):
            record = {
                "stage_number": stage,
                "stage_id": entry.stage_id,
                "status": "skipped_existing",
                "command": command,
                "log_path": str(log_path),
                "started_at": started,
                "finished_at": timestamp_utc(),
            }
            record_stage_status(manifest, stage, "skipped_existing", command=command, log_path=str(log_path), returncode=0)
            write_stage_run_record(run_dirs["stage_records"], stage, record)
            write_run_manifest(manifest_path, manifest)
            continue
        record_stage_status(manifest, stage, "running", command=command, log_path=str(log_path), started_at=started)
        write_run_manifest(manifest_path, manifest)
        returncode = run_subprocess_command(command, log_path)
        finished = timestamp_utc()
        status = "succeeded" if returncode == 0 else "failed"
        record = {
            "stage_number": stage,
            "stage_id": entry.stage_id,
            "status": status,
            "command": command,
            "log_path": str(log_path),
            "returncode": int(returncode),
            "started_at": started,
            "finished_at": finished,
        }
        write_stage_run_record(run_dirs["stage_records"], stage, record)
        if returncode != 0:
            handle_stage_failure(manifest, stage, command, log_path, returncode, manifest_path)
            return {"execute": True, "status": "failed", "stage": stage, "returncode": int(returncode), "manifest_path": str(manifest_path)}
        record_stage_status(manifest, stage, "succeeded", command=command, log_path=str(log_path), returncode=0, started_at=started, finished_at=finished)
        write_run_manifest(manifest_path, manifest)
        if stop_after_stage(stop_after, stage):
            finalize_run_manifest(manifest, success=True)
            manifest["status"] = f"stopped_after_stage_{stage}"
            write_run_manifest(manifest_path, manifest)
            return {"execute": True, "status": manifest["status"], "manifest_path": str(manifest_path)}
    finalize_run_manifest(manifest, success=True, artifact_summary=plan.get("artifact_estimate"))
    write_run_manifest(manifest_path, manifest)
    return {"execute": True, "status": "succeeded", "manifest_path": str(manifest_path)}
