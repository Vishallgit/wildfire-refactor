from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import load_json
from wildfire_pipeline.path_resolver import pair_artifact_status, resolve_pair_paths


def _missing_status(path: Path, require_exists: bool) -> dict[str, Any]:
    status = {"path": str(path), "exists": False, "ok": not require_exists, "warnings": [], "errors": []}
    message = "missing"
    if require_exists:
        status["errors"].append(message)
    else:
        status["warnings"].append(message)
    return status


def validate_expected_artifact_paths(
    pair_id: str,
    require_exists: bool = False,
    cfg: PipelineConfig | None = None,
) -> dict[str, Any]:
    pipeline_config = cfg or load_pipeline_config()
    statuses = pair_artifact_status(pair_id, pipeline_config)
    errors = []
    warnings = []
    for key, status in statuses.items():
        if not status["exists"]:
            msg = f"{key} missing: {status['path']}"
            if require_exists:
                errors.append(msg)
            else:
                warnings.append(msg)
    return {"pair_id": pair_id, "ok": not errors, "paths": statuses, "warnings": warnings, "errors": errors}


def _feature_names_from_schema(payload: Any) -> list[str]:
    if isinstance(payload, list):
        return [str(x) for x in payload]
    if isinstance(payload, dict):
        for key in ["feature_names", "features", "model_features"]:
            value = payload.get(key)
            if isinstance(value, list):
                out = []
                for item in value:
                    if isinstance(item, dict):
                        out.append(str(item.get("name", item.get("feature_name", item))))
                    else:
                        out.append(str(item))
                return out
    return []


def validate_schema_file(
    path: str | Path,
    expected_model_features: int | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        return _missing_status(target, require_exists)
    try:
        payload = load_json(target)
        names = _feature_names_from_schema(payload)
        errors = []
        if expected_model_features is not None and names and len(names) != int(expected_model_features):
            errors.append(f"feature_count={len(names)} expected={expected_model_features}")
        return {
            "path": str(target),
            "exists": True,
            "ok": not errors,
            "feature_count": len(names) if names else None,
            "warnings": [] if names else ["schema has no recognized feature name list"],
            "errors": errors,
        }
    except Exception as exc:
        return {"path": str(target), "exists": True, "ok": False, "warnings": [], "errors": [str(exc)]}


def validate_npy_metadata(
    path: str | Path,
    expected_dtype: str | None = None,
    expected_ndim: int | None = None,
    expected_shape_suffix: tuple[int, ...] | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        return _missing_status(target, require_exists)
    try:
        arr = np.load(target, mmap_mode="r", allow_pickle=False)
        shape = tuple(int(x) for x in arr.shape)
        dtype = str(arr.dtype)
        errors = []
        if expected_dtype is not None and dtype != str(expected_dtype):
            errors.append(f"dtype={dtype} expected={expected_dtype}")
        if expected_ndim is not None and len(shape) != int(expected_ndim):
            errors.append(f"ndim={len(shape)} expected={expected_ndim}")
        if expected_shape_suffix is not None and shape[-len(expected_shape_suffix) :] != tuple(expected_shape_suffix):
            errors.append(f"shape={shape} expected_suffix={expected_shape_suffix}")
        return {"path": str(target), "exists": True, "ok": not errors, "shape": shape, "dtype": dtype, "errors": errors}
    except Exception as exc:
        return {"path": str(target), "exists": True, "ok": False, "warnings": [], "errors": [str(exc)]}


def validate_candidate_score_label_alignment_metadata(
    candidate_path: str | Path,
    score_path: str | Path,
    label_path: str | Path,
    require_exists: bool = False,
) -> dict[str, Any]:
    pieces = {
        "candidate": validate_npy_metadata(candidate_path, expected_ndim=1, require_exists=require_exists),
        "score": validate_npy_metadata(score_path, expected_ndim=1, require_exists=require_exists),
        "label": validate_npy_metadata(label_path, expected_ndim=1, require_exists=require_exists),
    }
    errors = []
    lengths = {}
    for key, status in pieces.items():
        if status.get("exists") and status.get("shape"):
            lengths[key] = int(status["shape"][0])
        if not status.get("ok", False):
            errors.extend([f"{key}: {e}" for e in status.get("errors", [])])
    if len(set(lengths.values())) > 1:
        errors.append(f"length mismatch: {lengths}")
    return {"ok": not errors, "lengths": lengths, "pieces": pieces, "errors": errors}


def validate_pair_artifact_inventory(
    pair_id: str,
    require_exists: bool = False,
    cfg: PipelineConfig | None = None,
) -> dict[str, Any]:
    pipeline_config = cfg or load_pipeline_config()
    paths = resolve_pair_paths(pair_id, pipeline_config)
    expected_features = int(pipeline_config.global_config["feature_contract"]["final_model_features"])
    path_status = validate_expected_artifact_paths(pair_id, require_exists=require_exists, cfg=pipeline_config)
    schema_status = {
        "block_schema_path": validate_schema_file(paths["block_schema_path"], require_exists=require_exists),
        "model_schema_path": validate_schema_file(
            paths["model_schema_path"], expected_model_features=expected_features, require_exists=require_exists
        ),
    }
    errors = list(path_status["errors"])
    for status in schema_status.values():
        errors.extend(status.get("errors", []))
    return {
        "pair_id": pair_id,
        "ok": not errors,
        "path_status": path_status,
        "schema_status": schema_status,
        "errors": errors,
        "warnings": path_status["warnings"],
    }
