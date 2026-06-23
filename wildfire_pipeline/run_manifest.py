from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.path_resolver import resolve_output_root


def run_id_from_timestamp() -> str:
    return timestamp_utc().replace("-", "").replace(":", "").replace("+", "Z")


def pipeline_runs_root(output_root: str | Path) -> Path:
    return Path(output_root) / "pipeline_runs"


def run_dir(output_root: str | Path, run_id: str) -> Path:
    return pipeline_runs_root(output_root) / str(run_id)


def record_environment_snapshot() -> dict[str, Any]:
    packages = {}
    for name in ["numpy", "pandas", "lightgbm", "sklearn", "netCDF4", "psutil"]:
        try:
            module = __import__(name)
            packages[name] = getattr(module, "__version__", "unknown")
        except Exception:
            packages[name] = None
    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cwd": str(Path.cwd()),
        "environment": {
            "WILDFIRE_OUTPUT_ROOT": os.environ.get("WILDFIRE_OUTPUT_ROOT"),
            "HDF5_USE_FILE_LOCKING": os.environ.get("HDF5_USE_FILE_LOCKING"),
        },
        "package_versions": packages,
    }


def record_git_or_code_snapshot_if_available(project_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(project_root or Path.cwd())
    snapshot: dict[str, Any] = {"project_root": str(root), "git_available": False}
    try:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "-C", str(root), "status", "--short"], text=True, stderr=subprocess.DEVNULL)
        snapshot.update({"git_available": True, "commit": commit, "status_short": status.splitlines()})
    except Exception:
        snapshot["note"] = "git metadata unavailable"
    return snapshot


def create_run_manifest(config: PipelineConfig | None, plan: dict[str, Any]) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    output_root = resolve_output_root(cfg)
    run_id = str(plan.get("run_id") or run_id_from_timestamp())
    return {
        "schema_version": 1,
        "run_id": run_id,
        "created_at": timestamp_utc(),
        "updated_at": timestamp_utc(),
        "status": "created",
        "output_root": str(output_root),
        "raw_data_root": str(cfg.global_config["paths"]["raw_data_root"]),
        "command_line": list(sys.argv),
        "requested_months": list(plan.get("requested_months", [])),
        "requested_pairs": list(plan.get("requested_pairs", [])),
        "season_years": list(plan.get("season_years", [])),
        "stage_range": list(plan.get("stage_range", [])),
        "execute": bool(plan.get("execute", False)),
        "dry_run": bool(plan.get("dry_run", True)),
        "force_flags": dict(plan.get("force_flags", {})),
        "stage_statuses": {},
        "log_paths": {},
        "validation_summaries": {},
        "artifact_summary": dict(plan.get("artifact_estimate", {})),
        "environment_snapshot": record_environment_snapshot(),
        "code_snapshot": record_git_or_code_snapshot_if_available(Path(__file__).resolve().parents[1]),
    }


def write_run_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    return atomic_write_json(path, manifest)


def read_run_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def latest_run_manifest(output_root: str | Path) -> Path | None:
    root = pipeline_runs_root(output_root)
    if not root.exists():
        return None
    manifests = sorted(root.glob("*/run_manifest.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    return manifests[0] if manifests else None


def update_run_manifest(
    manifest: dict[str, Any],
    status: str | None = None,
    validation_summary: dict[str, Any] | None = None,
    artifact_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest["updated_at"] = timestamp_utc()
    if status:
        manifest["status"] = status
    if validation_summary is not None:
        manifest["validation_summaries"]["latest"] = validation_summary
    if artifact_summary is not None:
        manifest["artifact_summary"] = artifact_summary
    return manifest


def record_stage_status(
    manifest: dict[str, Any],
    stage_number: int,
    status: str,
    command: list[str] | None = None,
    log_path: str | None = None,
    returncode: int | None = None,
    started_at: str | None = None,
    finished_at: str | None = None,
) -> dict[str, Any]:
    key = str(int(stage_number))
    payload = {
        "stage_number": int(stage_number),
        "status": status,
        "command": command or [],
        "returncode": returncode,
        "started_at": started_at,
        "finished_at": finished_at,
        "updated_at": timestamp_utc(),
    }
    if log_path:
        payload["log_path"] = log_path
        manifest.setdefault("log_paths", {})[key] = log_path
    manifest.setdefault("stage_statuses", {})[key] = payload
    manifest["updated_at"] = timestamp_utc()
    return manifest


def finalize_run_manifest(manifest: dict[str, Any], success: bool, artifact_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    manifest["status"] = "succeeded" if success else "failed"
    manifest["updated_at"] = timestamp_utc()
    if artifact_summary is not None:
        manifest["artifact_summary"] = artifact_summary
    return manifest


def ensure_run_dirs(output_root: str | Path, run_id: str) -> dict[str, Path]:
    root = ensure_dir(run_dir(output_root, run_id))
    logs = ensure_dir(root / "logs")
    records = ensure_dir(root / "stage_records")
    return {"run_dir": root, "logs": logs, "stage_records": records, "manifest": root / "run_manifest.json"}
