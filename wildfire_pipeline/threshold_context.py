from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.block_labels import (
    block4_month_label_path,
    outside_candidate_positive_block_path,
    validate_block_labels_for_year_month,
)
from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_write_csv
from wildfire_pipeline.model_store import monthly_feature_dir, prediction_score_path, resolve_model_paths, season_years_from_arg
from wildfire_pipeline.path_resolver import resolve_pair_paths


def _threshold_cfg(config: PipelineConfig) -> dict[str, Any]:
    return dict(config.global_config.get("threshold_audit", {}))


def _geometry_values(config: PipelineConfig) -> dict[str, int]:
    grid = config.global_config["grid"]
    audit_cfg = _threshold_cfg(config)
    block_h, block_w = [int(v) for v in grid["block_grid_shape"]]
    super_h = int(audit_cfg.get("super_block_h", 28))
    super_w = int(audit_cfg.get("super_block_w", 28))
    super_rows = int(math.ceil(block_h / super_h))
    super_cols = int(math.ceil(block_w / super_w))
    return {
        "block_h": block_h,
        "block_w": block_w,
        "super_block_h": super_h,
        "super_block_w": super_w,
        "super_rows": super_rows,
        "super_cols": super_cols,
        "n_supercells": int(super_rows * super_cols),
        "block_scale": int(grid["block_scale"]),
    }


def block_row_col_to_supercell_id(
    block_row: np.ndarray | int,
    block_col: np.ndarray | int,
    block_w: int,
    super_block_h: int,
    super_block_w: int,
) -> np.ndarray:
    super_cols = int(math.ceil(int(block_w) / int(super_block_w)))
    row = np.asarray(block_row, dtype=np.int64)
    col = np.asarray(block_col, dtype=np.int64)
    return ((row // int(super_block_h)) * super_cols + (col // int(super_block_w))).astype(np.int32, copy=False)


def supercell_id_from_block_id(
    block_id: np.ndarray | int,
    block_w: int,
    super_block_h: int,
    super_block_w: int,
) -> np.ndarray:
    bid = np.asarray(block_id, dtype=np.int64)
    row = bid // int(block_w)
    col = bid % int(block_w)
    return block_row_col_to_supercell_id(row, col, block_w, super_block_h, super_block_w)


def build_supercell_geometry(config: PipelineConfig | None = None) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    g = _geometry_values(cfg)
    rows = []
    for super_id in range(g["n_supercells"]):
        super_row = super_id // g["super_cols"]
        super_col = super_id % g["super_cols"]
        row_start = super_row * g["super_block_h"]
        col_start = super_col * g["super_block_w"]
        row_end = min(row_start + g["super_block_h"], g["block_h"])
        col_end = min(col_start + g["super_block_w"], g["block_w"])
        rows.append(
            {
                "supercell_id": int(super_id),
                "supercell_row": int(super_row),
                "supercell_col": int(super_col),
                "block_row_start": int(row_start),
                "block_row_end_exclusive": int(row_end),
                "block_col_start": int(col_start),
                "block_col_end_exclusive": int(col_end),
                "full_units": int((row_end - row_start) * (col_end - col_start)),
            }
        )
    return {
        **g,
        "physical_patch_raw_cells": [int(g["super_block_h"] * g["block_scale"]), int(g["super_block_w"] * g["block_scale"])],
        "supercell_inventory": rows,
    }


def build_static_full_grid_supercell_map(config: PipelineConfig | None = None) -> np.ndarray:
    cfg = config or load_pipeline_config()
    g = _geometry_values(cfg)
    rows = np.arange(g["block_h"], dtype=np.int32)[:, None]
    cols = np.arange(g["block_w"], dtype=np.int32)[None, :]
    return block_row_col_to_supercell_id(rows, cols, g["block_w"], g["super_block_h"], g["super_block_w"]).reshape(-1)


def _score_status(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path)}
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    sample = np.asarray(arr[: min(arr.shape[0], 100000)], dtype=np.float32)
    return {
        "exists": True,
        "path": str(path),
        "shape": tuple(int(v) for v in arr.shape),
        "dtype": str(arr.dtype),
        "finite_sample": bool(np.isfinite(sample).all()) if sample.size else True,
        "sample_min": float(np.min(sample)) if sample.size else None,
        "sample_max": float(np.max(sample)) if sample.size else None,
    }


def _month_sidecar_paths(config: PipelineConfig, pair_id: str, season_year: int, month_id: str) -> dict[str, Path]:
    month_dir = monthly_feature_dir(config, pair_id, season_year, month_id)
    return {
        "candidate_block_id": month_dir / "candidate_block_id_int32.npy",
        "candidate_block_row": month_dir / "candidate_block_row_uint16.npy",
        "candidate_block_col": month_dir / "candidate_block_col_uint16.npy",
        "y": month_dir / "y_month_uint8.npy",
        "score": prediction_score_path(config, pair_id, season_year, month_id),
    }


def load_candidate_context(
    config: PipelineConfig | None,
    pair_id: str,
    season_year: int,
    month_id: str | int,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    month = cfg.get_month_spec(month_id)
    g = _geometry_values(cfg)
    paths = _month_sidecar_paths(cfg, pair_id, int(season_year), month.month_id)
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Stage 7 context inputs for {pair_id} {season_year}-{month.target_month_number:02d}: {missing}")
    ids = np.load(paths["candidate_block_id"], mmap_mode="r", allow_pickle=False)
    rows = np.load(paths["candidate_block_row"], mmap_mode="r", allow_pickle=False)
    cols = np.load(paths["candidate_block_col"], mmap_mode="r", allow_pickle=False)
    y = np.load(paths["y"], mmap_mode="r", allow_pickle=False)
    score = np.load(paths["score"], mmap_mode="r", allow_pickle=False)
    n = int(ids.shape[0])
    if ids.dtype != np.int32:
        raise ValueError(f"candidate_block_id dtype {ids.dtype} != int32")
    if rows.shape != (n,) or cols.shape != (n,) or y.shape != (n,) or score.shape != (n,):
        raise ValueError(f"Candidate context shape mismatch for {pair_id} {season_year}-{month.target_month_number:02d}")
    if y.dtype != np.uint8:
        raise ValueError(f"y dtype {y.dtype} != uint8")
    if score.dtype != np.float32:
        raise ValueError(f"score dtype {score.dtype} != float32")
    score_sample = np.asarray(score[: min(n, 100000)], dtype=np.float32)
    if not np.isfinite(score_sample).all():
        raise ValueError("score sample contains NaN/inf")
    if score_sample.size and (float(np.min(score_sample)) < -1e-5 or float(np.max(score_sample)) > 1.00001):
        raise ValueError("score sample outside [0, 1] beyond tolerance")
    supercell_id = block_row_col_to_supercell_id(rows, cols, g["block_w"], g["super_block_h"], g["super_block_w"])
    label_validation = validate_block_labels_for_year_month(cfg, int(season_year), month, require_exists=False)
    label_mismatch = label_validation.get("label_mismatch_count_vs_burned_cube")
    stage5_label_path = block4_month_label_path(cfg, int(season_year), month)
    if stage5_label_path.exists():
        y_stage5 = np.load(stage5_label_path, mmap_mode="r", allow_pickle=False)
        if y_stage5.shape == y.shape:
            stage5_mismatch = int(np.count_nonzero(np.asarray(y_stage5, dtype=np.uint8) != np.asarray(y, dtype=np.uint8)))
            if stage5_mismatch != 0:
                raise ValueError(f"monthly y mismatch vs Stage 5 block labels: {stage5_mismatch}")
        else:
            raise ValueError(f"monthly y shape {y.shape} != Stage 5 label shape {y_stage5.shape}")
    outside_path = outside_candidate_positive_block_path(cfg, int(season_year), month)
    outside_ids = (
        np.load(outside_path, mmap_mode="r", allow_pickle=False)
        if outside_path.exists()
        else np.asarray([], dtype=np.int32)
    )
    target_calendar_year = int(season_year) + int(month.target_calendar_year_offset_from_season_year)
    anchor_calendar_year = int(season_year) + int(month.anchor_calendar_year_offset_from_season_year)
    return {
        "pair_id": pair_id,
        "month_id": month.month_id,
        "season_year": int(season_year),
        "target_month": int(month.target_month_number),
        "target_month_name": month.month_name,
        "target_calendar_year": target_calendar_year,
        "anchor_month": int(month.anchor_month),
        "anchor_calendar_year": anchor_calendar_year,
        "candidate_block_id": ids,
        "candidate_block_row": rows,
        "candidate_block_col": cols,
        "supercell_id": supercell_id,
        "y_true": y,
        "score": score,
        "outside_candidate_positive_block_id": outside_ids,
        "label_mismatch_count_vs_burned_cube": 0 if label_mismatch is None else int(label_mismatch),
        "candidate_recall_ceiling": label_validation.get("candidate_recall_ceiling"),
        "full_positive_units": label_validation.get("target_positive_blocks_full_domain"),
        "outside_candidate_positive_units": label_validation.get("outside_candidate_positive_blocks"),
        "paths": {name: str(path) for name, path in paths.items()},
    }


def _requested_months(config: PipelineConfig, pair_id: str, requested_months: list[str] | None = None) -> list[str]:
    pair_months = list(config.get_pair_spec(pair_id).months)
    if requested_months:
        selected = [config.get_month_spec(month).month_id for month in requested_months]
        return [month for month in pair_months if month in selected]
    return pair_months


def build_context_inventory(
    config: PipelineConfig | None,
    pair_id: str,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
) -> pd.DataFrame:
    cfg = config or load_pipeline_config()
    years = season_years_from_arg(cfg, season_years)
    months = _requested_months(cfg, pair_id, requested_months)
    rows = []
    for year in years:
        for month_id in months:
            month = cfg.get_month_spec(month_id)
            paths = _month_sidecar_paths(cfg, pair_id, year, month.month_id)
            missing = [name for name, path in paths.items() if not path.exists()]
            row: dict[str, Any] = {
                "pair_id": pair_id,
                "month_id": month.month_id,
                "season_year": int(year),
                "target_month": int(month.target_month_number),
                "target_month_name": month.month_name,
                "target_calendar_year": int(year) + int(month.target_calendar_year_offset_from_season_year),
                "anchor_month": int(month.anchor_month),
                "anchor_calendar_year": int(year) + int(month.anchor_calendar_year_offset_from_season_year),
                "missing_inputs": ",".join(missing),
                "exists": not missing,
            }
            if not missing:
                ids = np.load(paths["candidate_block_id"], mmap_mode="r", allow_pickle=False)
                y = np.load(paths["y"], mmap_mode="r", allow_pickle=False)
                score_status = _score_status(paths["score"])
                label_validation = validate_block_labels_for_year_month(cfg, year, month, require_exists=False)
                row.update(
                    {
                        "n_candidate_blocks": int(ids.shape[0]),
                        "candidate_positive_units": int(y.sum(dtype=np.uint64)),
                        "score_shape": str(score_status.get("shape")),
                        "score_dtype": score_status.get("dtype"),
                        "score_finite_sample": score_status.get("finite_sample"),
                        "score_sample_min": score_status.get("sample_min"),
                        "score_sample_max": score_status.get("sample_max"),
                        "label_mismatch_count_vs_burned_cube": label_validation.get("label_mismatch_count_vs_burned_cube"),
                        "full_positive_units": label_validation.get("target_positive_blocks_full_domain"),
                        "outside_candidate_positive_units": label_validation.get("outside_candidate_positive_blocks"),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def validate_context_inventory(context_inventory: pd.DataFrame, require_exists: bool = False) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if context_inventory.empty:
        if require_exists:
            errors.append("context inventory is empty")
        else:
            warnings.append("context inventory is empty")
        return {"ok": not errors, "errors": errors, "warnings": warnings}
    for _, row in context_inventory.iterrows():
        label = f"{row.get('pair_id')} {row.get('season_year')}-{int(row.get('target_month')):02d}"
        if not bool(row.get("exists")):
            msg = f"{label}: missing inputs {row.get('missing_inputs')}"
            if require_exists:
                errors.append(msg)
            else:
                warnings.append(msg)
        if row.get("exists") and row.get("score_dtype") not in {None, "float32"}:
            errors.append(f"{label}: score dtype {row.get('score_dtype')} != float32")
        mismatch = row.get("label_mismatch_count_vs_burned_cube")
        if pd.notna(mismatch) and int(mismatch) != 0:
            errors.append(f"{label}: label mismatch vs burned cube {mismatch}")
    return {"ok": not errors, "errors": errors, "warnings": warnings}


def write_context_inventory(config: PipelineConfig | None, pair_id: str, inventory: pd.DataFrame) -> Path:
    cfg = config or load_pipeline_config()
    root = resolve_pair_paths(pair_id, cfg)["threshold_audit_root"] / "audits"
    root.mkdir(parents=True, exist_ok=True)
    return atomic_write_csv(inventory, root / "context_inventory_all_years.csv")
