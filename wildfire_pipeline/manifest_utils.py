from __future__ import annotations

import os
import platform
from typing import Any, Iterable

from wildfire_pipeline.io_utils import atomic_write_json, load_json
from wildfire_pipeline.logging_utils import timestamp_utc


def add_git_or_environment_info(manifest: dict[str, Any]) -> dict[str, Any]:
    env_info = {
        "hostname": platform.node(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "wildfire_output_root": os.environ.get("WILDFIRE_OUTPUT_ROOT"),
    }
    manifest = dict(manifest)
    manifest.setdefault("environment", {}).update(env_info)
    return manifest


def build_manifest_base(stage_name: str, config: Any, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    global_config = getattr(config, "global_config", config)
    manifest = {
        "stage_name": stage_name,
        "created_at_utc": timestamp_utc(),
        "candidate_policy": global_config.get("candidate_policy"),
        "grid": global_config.get("grid"),
        "feature_contract": global_config.get("feature_contract"),
    }
    if extra:
        manifest.update(extra)
    return add_git_or_environment_info(manifest)


def write_stage_manifest(path: str, manifest: dict[str, Any]) -> str:
    return str(atomic_write_json(path, manifest))


def read_stage_manifest(path: str) -> dict[str, Any]:
    return load_json(path)


def validate_manifest_contract(manifest: dict[str, Any], required_keys: Iterable[str]) -> dict[str, Any]:
    missing = [key for key in required_keys if key not in manifest]
    return {"ok": not missing, "missing_keys": missing}
