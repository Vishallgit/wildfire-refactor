from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from wildfire_pipeline.block_labels import (
    block4_label_manifest_path,
    block4_month_label_path,
    outside_candidate_positive_block_path,
)
from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.final_policy import apply_final_selected_alert_policy
from wildfire_pipeline.io_utils import atomic_save_npy, ensure_dir, load_json
from wildfire_pipeline.model_features import load_month_feature_arrays
from wildfire_pipeline.model_store import monthly_feature_dir, prediction_score_path
from wildfire_pipeline.path_resolver import resolve_pair_paths


MAP_FILENAMES = {
    "ground_truth": "ground_truth_block4_uint8.npy",
    "raw_probability": "raw_probability_block4_float32.npy",
    "model_prediction": "model_prediction_selected_alert_block4_uint8.npy",
    "candidate_score_block_id": "candidate_score_block_id_int32.npy",
    "candidate_score": "candidate_score_float32.npy",
}


def _grid(config: PipelineConfig) -> dict[str, int]:
    grid = config.global_config["grid"]
    block_h, block_w = [int(v) for v in grid["block_grid_shape"]]
    return {"block_h": block_h, "block_w": block_w, "total": int(grid["total_block4_cells"])}


def final_maps_dir(config: PipelineConfig | None, pair_id: str, month_id: str | int, season_year: int) -> Path:
    cfg = config or load_pipeline_config()
    month = cfg.get_month_spec(month_id)
    return (
        resolve_pair_paths(pair_id, cfg)["final_output_root"]
        / "maps_npy"
        / f"season_year_{int(season_year)}"
        / f"target_month_{int(month.target_month_number):02d}"
    )


def final_map_paths(config: PipelineConfig | None, pair_id: str, month_id: str | int, season_year: int) -> dict[str, Path]:
    root = final_maps_dir(config, pair_id, month_id, season_year)
    return {name: root / filename for name, filename in MAP_FILENAMES.items()}


def _validate_block_ids(config: PipelineConfig, candidate_block_id: np.ndarray) -> np.ndarray:
    grid = _grid(config)
    ids = np.asarray(candidate_block_id, dtype=np.int64)
    if ids.ndim != 1:
        raise ValueError(f"candidate_block_id must be 1D, got shape {ids.shape}")
    if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= grid["total"]):
        raise ValueError("candidate_block_id contains IDs outside the full block4 domain")
    return ids


def map_candidate_scores_to_full_block_grid(
    config: PipelineConfig | None,
    candidate_block_id: np.ndarray,
    scores: np.ndarray,
) -> np.ndarray:
    cfg = config or load_pipeline_config()
    grid = _grid(cfg)
    ids = _validate_block_ids(cfg, candidate_block_id)
    score = np.asarray(scores, dtype=np.float32)
    if score.shape != ids.shape:
        raise ValueError(f"score shape {score.shape} != candidate_block_id shape {ids.shape}")
    out = np.zeros(grid["total"], dtype=np.float32)
    out[ids] = score
    return out.reshape(grid["block_h"], grid["block_w"])


def map_candidate_binary_to_full_block_grid(
    config: PipelineConfig | None,
    candidate_block_id: np.ndarray,
    selected_bool: np.ndarray,
) -> np.ndarray:
    cfg = config or load_pipeline_config()
    grid = _grid(cfg)
    ids = _validate_block_ids(cfg, candidate_block_id)
    selected = np.asarray(selected_bool, dtype=np.bool_)
    if selected.shape != ids.shape:
        raise ValueError(f"selected_bool shape {selected.shape} != candidate_block_id shape {ids.shape}")
    out = np.zeros(grid["total"], dtype=np.uint8)
    out[ids] = selected.astype(np.uint8, copy=False)
    return out.reshape(grid["block_h"], grid["block_w"])


def build_ground_truth_block_grid(
    config: PipelineConfig | None,
    pair_id: str,
    month_id: str | int,
    season_year: int,
) -> np.ndarray:
    cfg = config or load_pipeline_config()
    grid = _grid(cfg)
    month = cfg.get_month_spec(month_id)
    arrays = load_month_feature_arrays(cfg, pair_id, int(season_year), month.month_id)
    candidate_ids = _validate_block_ids(cfg, arrays["candidate_block_id"])
    label_path = block4_month_label_path(cfg, int(season_year), month)
    outside_path = outside_candidate_positive_block_path(cfg, int(season_year), month)
    if not label_path.exists():
        raise FileNotFoundError(f"Missing Stage 5 block label array: {label_path}")
    if not outside_path.exists():
        raise FileNotFoundError(f"Missing Stage 5 outside-positive block ID array: {outside_path}")
    labels = np.load(label_path, mmap_mode="r", allow_pickle=False)
    outside = np.load(outside_path, mmap_mode="r", allow_pickle=False)
    if labels.shape != candidate_ids.shape:
        raise ValueError(f"Stage 5 label shape {labels.shape} != candidate ID shape {candidate_ids.shape}")
    out = np.zeros(grid["total"], dtype=np.uint8)
    positive_candidate_ids = candidate_ids[np.asarray(labels, dtype=np.uint8) > 0]
    out[positive_candidate_ids] = 1
    if outside.size:
        outside_ids = _validate_block_ids(cfg, outside)
        out[outside_ids] = 1
    return out.reshape(grid["block_h"], grid["block_w"])


def _load_label_manifest_mismatch(config: PipelineConfig, season_year: int, month_id: str | int) -> int | None:
    month = config.get_month_spec(month_id)
    manifest_path = block4_label_manifest_path(config, int(season_year), month)
    if not manifest_path.exists():
        return None
    try:
        payload = load_json(manifest_path)
        return int(payload.get("label_mismatch_count_vs_burned_cube", 0))
    except Exception:
        return None


def load_candidate_prediction_context(
    config: PipelineConfig | None,
    pair_id: str,
    month_id: str | int,
    season_year: int,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    month = cfg.get_month_spec(month_id)
    arrays = load_month_feature_arrays(cfg, pair_id, int(season_year), month.month_id)
    score_path = prediction_score_path(cfg, pair_id, int(season_year), month.month_id)
    if not score_path.exists():
        raise FileNotFoundError(f"Missing Stage 6 prediction scores: {score_path}")
    scores = np.load(score_path, mmap_mode="r", allow_pickle=False)
    ids = np.asarray(arrays["candidate_block_id"])
    rows = np.asarray(arrays["candidate_block_row"])
    cols = np.asarray(arrays["candidate_block_col"])
    y_sidecar = np.asarray(arrays["y"])
    errors: list[str] = []
    warnings: list[str] = []
    if ids.dtype != np.int32:
        errors.append(f"candidate_block_id dtype {ids.dtype} != int32")
    if rows.dtype != np.uint16 or cols.dtype != np.uint16:
        errors.append("candidate block row/col arrays must be uint16")
    if y_sidecar.dtype != np.uint8:
        errors.append(f"y dtype {y_sidecar.dtype} != uint8")
    if scores.dtype != np.float32:
        errors.append(f"score dtype {scores.dtype} != float32")
    for name, arr in [("row", rows), ("col", cols), ("y", y_sidecar), ("score", scores)]:
        if arr.shape != ids.shape:
            errors.append(f"{name} shape {arr.shape} != candidate_block_id shape {ids.shape}")
    grid = _grid(cfg)
    if ids.size:
        expected_rows = (ids.astype(np.int64) // grid["block_w"]).astype(np.uint16, copy=False)
        expected_cols = (ids.astype(np.int64) % grid["block_w"]).astype(np.uint16, copy=False)
        if np.any(rows != expected_rows) or np.any(cols != expected_cols):
            errors.append("candidate ID / row / col alignment mismatch")
        if np.any(np.diff(ids.astype(np.int64)) <= 0):
            warnings.append("candidate_block_id is not strictly increasing")
    label_path = block4_month_label_path(cfg, int(season_year), month)
    outside_path = outside_candidate_positive_block_path(cfg, int(season_year), month)
    if not label_path.exists():
        errors.append(f"missing Stage 5 block label array: {label_path}")
        y_stage5 = None
        label_mismatch = None
    else:
        y_stage5 = np.load(label_path, mmap_mode="r", allow_pickle=False)
        if y_stage5.shape != y_sidecar.shape:
            errors.append(f"Stage 5 label shape {y_stage5.shape} != sidecar y shape {y_sidecar.shape}")
            label_mismatch = None
        else:
            label_mismatch = int(np.count_nonzero(np.asarray(y_stage5, dtype=np.uint8) != np.asarray(y_sidecar, dtype=np.uint8)))
            if label_mismatch:
                errors.append(f"Stage 5 label / Stage 6 sidecar y mismatch count is {label_mismatch}")
    if not outside_path.exists():
        errors.append(f"missing Stage 5 outside-positive block ID array: {outside_path}")
        outside = np.asarray([], dtype=np.int32)
    else:
        outside = np.load(outside_path, mmap_mode="r", allow_pickle=False)
        if outside.dtype != np.int32:
            errors.append(f"outside positive block ID dtype {outside.dtype} != int32")
    if scores.size:
        sample = np.asarray(scores[: min(int(scores.shape[0]), 10000)], dtype=np.float32)
        if not np.isfinite(sample).all():
            errors.append("score sample contains NaN/inf")
        if float(np.nanmin(sample)) < -1e-5 or float(np.nanmax(sample)) > 1.00001:
            warnings.append("score sample is outside [0, 1]")
    if errors:
        raise ValueError("; ".join(errors))
    return {
        "pair_id": pair_id,
        "month_id": month.month_id,
        "season_year": int(season_year),
        "target_month": int(month.target_month_number),
        "target_month_name": month.month_name,
        "target_calendar_year": int(season_year) + int(month.target_calendar_year_offset_from_season_year),
        "candidate_block_id": ids,
        "candidate_block_row": rows,
        "candidate_block_col": cols,
        "y_true": np.asarray(y_sidecar, dtype=np.uint8),
        "score": scores,
        "outside_candidate_positive_block_id": outside,
        "score_path": str(score_path),
        "monthly_feature_dir": str(monthly_feature_dir(cfg, pair_id, int(season_year), month.month_id)),
        "label_path": str(label_path),
        "outside_positive_path": str(outside_path),
        "label_mismatch_count_vs_burned_cube": _load_label_manifest_mismatch(cfg, int(season_year), month.month_id),
        "label_mismatch_count_vs_stage5_sidecar": int(label_mismatch or 0),
        "warnings": warnings,
    }


def write_final_maps(
    config: PipelineConfig | None,
    pair_id: str,
    month_id: str | int,
    season_year: int,
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    month = cfg.get_month_spec(month_id)
    paths = final_map_paths(cfg, pair_id, month.month_id, int(season_year))
    if not execute:
        return {
            "execute": False,
            "pair_id": pair_id,
            "month_id": month.month_id,
            "season_year": int(season_year),
            "would_write": {key: str(path) for key, path in paths.items()},
        }
    if all(path.exists() for path in paths.values()) and not force:
        return {
            "execute": True,
            "status": "reused_existing",
            "pair_id": pair_id,
            "month_id": month.month_id,
            "season_year": int(season_year),
            "paths": {key: str(path) for key, path in paths.items()},
        }
    context = load_candidate_prediction_context(cfg, pair_id, month.month_id, int(season_year))
    policy_result = apply_final_selected_alert_policy(
        context["score"],
        context["candidate_block_id"],
        context["candidate_block_row"],
        context["candidate_block_col"],
        cfg,
        pair_id=pair_id,
        month_id=month.month_id,
    )
    raw_probability = map_candidate_scores_to_full_block_grid(cfg, context["candidate_block_id"], context["score"])
    model_prediction = map_candidate_binary_to_full_block_grid(cfg, context["candidate_block_id"], policy_result["selected_bool_candidate"])
    ground_truth = build_ground_truth_block_grid(cfg, pair_id, month.month_id, int(season_year))
    ensure_dir(paths["ground_truth"].parent)
    atomic_save_npy(paths["ground_truth"], ground_truth.astype(np.uint8, copy=False))
    atomic_save_npy(paths["raw_probability"], raw_probability.astype(np.float32, copy=False))
    atomic_save_npy(paths["model_prediction"], model_prediction.astype(np.uint8, copy=False))
    atomic_save_npy(paths["candidate_score_block_id"], np.asarray(context["candidate_block_id"], dtype=np.int32))
    atomic_save_npy(paths["candidate_score"], np.asarray(context["score"], dtype=np.float32))
    return {
        "execute": True,
        "status": "written",
        "pair_id": pair_id,
        "month_id": month.month_id,
        "season_year": int(season_year),
        "paths": {key: str(path) for key, path in paths.items()},
        "context": context,
        "policy_result": policy_result,
    }


def _npy_meta(path: Path) -> tuple[tuple[int, ...], str] | None:
    if not path.exists():
        return None
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    return tuple(int(v) for v in arr.shape), str(arr.dtype)


def validate_final_maps(
    config: PipelineConfig | None,
    pair_id: str,
    month_id: str | int,
    season_year: int,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    month = cfg.get_month_spec(month_id)
    paths = final_map_paths(cfg, pair_id, month.month_id, int(season_year))
    grid = _grid(cfg)
    errors: list[str] = []
    warnings: list[str] = []
    rows = []
    expected = {
        "ground_truth": ((grid["block_h"], grid["block_w"]), "uint8"),
        "raw_probability": ((grid["block_h"], grid["block_w"]), "float32"),
        "model_prediction": ((grid["block_h"], grid["block_w"]), "uint8"),
        "candidate_score_block_id": (None, "int32"),
        "candidate_score": (None, "float32"),
    }
    for name, path in paths.items():
        row_errors: list[str] = []
        exists = path.exists()
        shape = None
        dtype = None
        if not exists:
            message = f"missing {name}: {path}"
            if require_exists:
                row_errors.append(message)
            else:
                warnings.append(message)
        else:
            try:
                meta = _npy_meta(path)
                if meta:
                    shape, dtype = meta
                    expected_shape, expected_dtype = expected[name]
                    if expected_shape is not None and shape != expected_shape:
                        row_errors.append(f"{name} shape {shape} != {expected_shape}")
                    if dtype != expected_dtype:
                        row_errors.append(f"{name} dtype {dtype} != {expected_dtype}")
            except Exception as exc:
                row_errors.append(f"{name} load error: {exc!r}")
        rows.append(
            {
                "pair_id": pair_id,
                "month_id": month.month_id,
                "season_year": int(season_year),
                "artifact": name,
                "path": str(path),
                "exists": exists,
                "shape": str(shape) if shape is not None else None,
                "dtype": dtype,
                "ok": not row_errors,
                "errors": ";".join(row_errors),
            }
        )
        errors.extend(row_errors)
    return {
        "pair_id": pair_id,
        "month_id": month.month_id,
        "season_year": int(season_year),
        "ok": not errors,
        "rows": rows,
        "errors": errors,
        "warnings": warnings,
    }
