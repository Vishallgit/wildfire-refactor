from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config


LOCAL_EPHEMERAL_OUTPUT_ROOTS = {
    "/home/ubuntu/model_outputs",
    "/home/ubuntu/wildfire_model_outputs",
}


def _portable_path_text(path: str | Path) -> str:
    text = str(Path(path).expanduser()).replace("\\", "/")
    if text.startswith("//") and not str(path).startswith("//"):
        text = text[1:]
    return text.rstrip("/") or "/"


def resolve_output_root(cfg: PipelineConfig | None = None) -> Path:
    pipeline_config = cfg or load_pipeline_config()
    paths_cfg = pipeline_config.global_config["paths"]
    env_var = str(paths_cfg.get("output_root_env_var", "WILDFIRE_OUTPUT_ROOT"))
    chosen = os.environ.get(env_var) or paths_cfg.get("default_output_root") or "/home/ubuntu/model_outputs"
    return Path(str(chosen)).expanduser()


def is_path_inside(child: str | Path, parent: str | Path) -> bool:
    child_path = Path(child).expanduser()
    parent_path = Path(parent).expanduser()
    child_text = _portable_path_text(child_path)
    parent_text = _portable_path_text(parent_path)
    if child_text == parent_text or child_text.startswith(parent_text + "/"):
        return True
    child_abs = child_path if child_path.is_absolute() else Path.cwd() / child_path
    parent_abs = parent_path if parent_path.is_absolute() else Path.cwd() / parent_path
    try:
        child_resolved = child_abs.resolve(strict=False)
    except Exception:
        child_resolved = child_abs.absolute()
    try:
        parent_resolved = parent_abs.resolve(strict=False)
    except Exception:
        parent_resolved = parent_abs.absolute()
    return child_resolved == parent_resolved or parent_resolved in child_resolved.parents


def configured_raw_data_roots(cfg: PipelineConfig | None = None) -> list[Path]:
    pipeline_config = cfg or load_pipeline_config()
    paths_cfg = pipeline_config.global_config["paths"]
    roots = [
        Path(str(paths_cfg["raw_data_root"])).expanduser(),
        Path(str(paths_cfg["raw_data_symlink"])).expanduser(),
    ]
    unique: list[Path] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def validate_output_root_not_inside_raw_data_root(
    output_root: str | Path,
    raw_data_roots: list[str | Path] | tuple[str | Path, ...],
) -> dict[str, Any]:
    root = Path(output_root).expanduser()
    blocked = [str(Path(raw).expanduser()) for raw in raw_data_roots if is_path_inside(root, raw)]
    return {
        "ok": not blocked,
        "output_root": str(root),
        "blocked_raw_data_roots": blocked,
        "errors": [
            "Output root must not be equal to or inside raw data root(s): " + ", ".join(blocked)
        ]
        if blocked
        else [],
    }


def output_root_storage_type(output_root: str | Path) -> str:
    root_text = _portable_path_text(output_root)
    if root_text in LOCAL_EPHEMERAL_OUTPUT_ROOTS:
        return "local ephemeral"
    if root_text.startswith("/home/ubuntu/"):
        return "local ephemeral"
    return "external or persistent"


def validate_output_root_policy(
    output_root: str | Path,
    allow_ephemeral: bool = False,
    require_persistent: bool = False,
    config: PipelineConfig | None = None,
    raw_data_roots: list[str | Path] | tuple[str | Path, ...] | None = None,
) -> dict[str, Any]:
    roots = list(raw_data_roots) if raw_data_roots is not None else configured_raw_data_roots(config)
    raw_validation = validate_output_root_not_inside_raw_data_root(output_root, roots)
    storage_type = output_root_storage_type(output_root)
    errors = list(raw_validation["errors"])
    warnings: list[str] = []
    is_local_ephemeral = storage_type == "local ephemeral"
    if require_persistent and is_local_ephemeral:
        errors.append(
            f"Output root {Path(output_root).expanduser()} is local ephemeral; remove "
            "--require-persistent-output-root or choose a persistent mounted volume outside raw-data roots."
        )
    if is_local_ephemeral and not errors:
        if allow_ephemeral:
            warnings.append(
                "Local ephemeral output root is allowed; outputs may be lost if the Lambda instance is restarted or terminated."
            )
        else:
            warnings.append(
                "Local ephemeral output root is allowed by default; pass --allow-ephemeral-output-root to make this explicit."
            )
    return {
        "ok": not errors,
        "output_root": str(Path(output_root).expanduser()),
        "storage_type": storage_type,
        "allow_ephemeral": bool(allow_ephemeral),
        "require_persistent": bool(require_persistent),
        "raw_data_roots": [str(Path(root).expanduser()) for root in roots],
        "errors": errors,
        "warnings": warnings,
        "blocked_raw_data_roots": raw_validation["blocked_raw_data_roots"],
    }


def _join_output_root(output_root: Path, relative_or_absolute: str) -> Path:
    path = Path(str(relative_or_absolute)).expanduser()
    if path.is_absolute():
        return path
    return output_root / path


def resolve_pair_paths(pair_id: str, cfg: PipelineConfig | None = None) -> dict[str, Path]:
    pipeline_config = cfg or load_pipeline_config()
    pair = pipeline_config.get_pair_spec(pair_id)
    output_root = resolve_output_root(pipeline_config)
    return {key: _join_output_root(output_root, value) for key, value in pair.roots.items()}


def resolve_month_paths(month_id: str | int, cfg: PipelineConfig | None = None) -> dict[str, Any]:
    pipeline_config = cfg or load_pipeline_config()
    month = pipeline_config.get_month_spec(month_id)
    pair_paths = resolve_pair_paths(month.pair_id, pipeline_config)
    return {
        "month_id": month.month_id,
        "pair_id": month.pair_id,
        "output_root": resolve_output_root(pipeline_config),
        "pair_paths": pair_paths,
        "model_root": pair_paths["model_root"],
        "prediction_root": pair_paths["prediction_root"],
        "final_output_root": pair_paths["final_output_root"],
    }


def pair_artifact_status(pair_id: str, cfg: PipelineConfig | None = None) -> dict[str, dict[str, object]]:
    paths = resolve_pair_paths(pair_id, cfg)
    keys = [
        "target_root",
        "raw_universe_root",
        "raw_static_history_root",
        "raw_dynamic_anchor_root",
        "block4_feature_root",
        "model_root",
        "prediction_root",
        "threshold_audit_root",
        "final_output_root",
        "block_schema_path",
        "model_schema_path",
        "model_txt_path",
    ]
    return {
        key: {"path": str(paths[key]), "exists": paths[key].exists()}
        for key in keys
    }
