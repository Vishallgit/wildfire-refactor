from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.block_grouping import candidate_block_id_path, shared_block4_root, validate_block4_grouping_for_year
from wildfire_pipeline.config import MonthSpec, PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_save_npy, atomic_write_csv, atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.target_cube import fireseason_cube_path, fireseason_month_index, load_fireseason_cube


def block4_labels_dir(config: PipelineConfig | None, season_year: int) -> Path:
    return shared_block4_root(config) / f"season_year_{int(season_year)}" / "labels"


def block4_month_label_path(config: PipelineConfig | None, season_year: int, month_spec: MonthSpec) -> Path:
    return block4_labels_dir(config, season_year) / f"target_month_{int(month_spec.target_month_number):02d}_y_block4_uint8.npy"


def outside_candidate_positive_block_path(config: PipelineConfig | None, season_year: int, month_spec: MonthSpec) -> Path:
    return (
        block4_labels_dir(config, season_year)
        / f"outside_candidate_positive_block_id_month_{int(month_spec.target_month_number):02d}_int32.npy"
    )


def block4_label_manifest_path(config: PipelineConfig | None, season_year: int, month_spec: MonthSpec) -> Path:
    return block4_labels_dir(config, season_year) / f"target_month_{int(month_spec.target_month_number):02d}_label_manifest.json"


def _season_years(config: PipelineConfig, season_years: list[int] | tuple[int, ...] | range | None = None) -> list[int]:
    if season_years is None:
        start, end = config.global_config["years"]["build_years"]
        return list(range(int(start), int(end) + 1))
    years = [int(y) for y in season_years]
    if len(years) == 2 and years[0] < years[1] and max(years) - min(years) > 1:
        return list(range(years[0], years[1] + 1))
    return years


def _requested_months(config: PipelineConfig, requested_months: list[str] | None = None) -> list[MonthSpec]:
    if requested_months:
        return config.resolve_requested_months(requested_months)
    order = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]
    return [config.get_month_spec(month) for month in order]


def _grid(config: PipelineConfig) -> dict[str, int]:
    grid = config.global_config["grid"]
    raw_h, raw_w = [int(x) for x in grid["raw_grid_shape"]]
    scale = int(grid["block_scale"])
    block_h, block_w = [int(x) for x in grid["block_grid_shape"]]
    total = int(grid["total_block4_cells"])
    return {"raw_h": raw_h, "raw_w": raw_w, "scale": scale, "block_h": block_h, "block_w": block_w, "total": total}


def _safe_div(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def aggregate_fireseason_month_to_block4(raw_bool_flat: np.ndarray, config: PipelineConfig | None = None) -> np.ndarray:
    cfg = config or load_pipeline_config()
    grid = _grid(cfg)
    arr = np.asarray(raw_bool_flat, dtype=np.bool_).reshape(grid["raw_h"], grid["raw_w"])
    return arr.reshape(grid["block_h"], grid["scale"], grid["block_w"], grid["scale"]).any(axis=(1, 3)).reshape(-1)


def _month_raw_fireseason_flat(config: PipelineConfig, season_year: int, month_spec: MonthSpec) -> np.ndarray:
    cube_path = fireseason_cube_path(config)
    cube = load_fireseason_cube(cube_path, mmap_mode="r")
    year_idx = int(season_year) - 2005
    month_idx = fireseason_month_index(int(month_spec.target_month_number))
    return cube[year_idx, month_idx, :]


def compute_outside_candidate_positive_block_ids(
    config: PipelineConfig | None,
    season_year: int,
    month_spec: MonthSpec,
) -> np.ndarray:
    cfg = config or load_pipeline_config()
    raw = _month_raw_fireseason_flat(cfg, int(season_year), month_spec)
    full_block = aggregate_fireseason_month_to_block4(raw, cfg)
    full_positive = np.flatnonzero(full_block).astype(np.int32, copy=False)
    candidate_ids = np.load(candidate_block_id_path(cfg, int(season_year)), mmap_mode="r", allow_pickle=False)
    return np.setdiff1d(full_positive, np.asarray(candidate_ids, dtype=np.int32), assume_unique=False).astype(np.int32, copy=False)


def build_block_labels_for_year_month(
    config: PipelineConfig | None,
    season_year: int,
    month_spec: MonthSpec,
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    label_path = block4_month_label_path(cfg, year, month_spec)
    outside_path = outside_candidate_positive_block_path(cfg, year, month_spec)
    grouping = validate_block4_grouping_for_year(cfg, year, require_exists=execute)
    if not execute:
        return {
            "season_year": year,
            "month_id": month_spec.month_id,
            "target_month": int(month_spec.target_month_number),
            "execute": False,
            "grouping": grouping,
            "would_write_label": str(label_path),
            "label_rule": "full burned cube aggregated to 4x4 with ANY, then indexed by candidate_block_id",
        }
    if not grouping.get("exists") or not grouping.get("ok"):
        raise FileNotFoundError(f"Block grouping is required before block label execute for season_year={year}")
    if label_path.exists() and outside_path.exists() and not force:
        existing = validate_block_labels_for_year_month(cfg, year, month_spec, require_exists=True)
        if existing["ok"]:
            return {"season_year": year, "month_id": month_spec.month_id, "status": "reused_complete", **existing}
    ensure_dir(block4_labels_dir(cfg, year))
    raw = _month_raw_fireseason_flat(cfg, year, month_spec)
    full_block = aggregate_fireseason_month_to_block4(raw, cfg)
    candidate_ids = np.load(candidate_block_id_path(cfg, year), mmap_mode="r", allow_pickle=False)
    y = full_block[np.asarray(candidate_ids, dtype=np.int64)].astype(np.uint8, copy=False)
    outside = np.setdiff1d(np.flatnonzero(full_block).astype(np.int32), np.asarray(candidate_ids, dtype=np.int32), assume_unique=False)
    atomic_save_npy(label_path, y)
    atomic_save_npy(outside_path, outside.astype(np.int32, copy=False))
    total_pos = int(full_block.sum(dtype=np.uint64))
    inside_pos = int(y.sum(dtype=np.uint64))
    outside_pos = int(outside.shape[0])
    manifest = {
        "created_at_utc": timestamp_utc(),
        "season_year": year,
        "month_id": month_spec.month_id,
        "target_month": int(month_spec.target_month_number),
        "label_rule": "1 if any raw burned cell exists inside full 4x4 block for target month",
        "source": str(fireseason_cube_path(cfg)),
        "n_candidate_blocks": int(candidate_ids.shape[0]),
        "candidate_positive_blocks": inside_pos,
        "target_positive_blocks_full_domain": total_pos,
        "outside_candidate_positive_blocks": outside_pos,
        "candidate_recall_ceiling": _safe_div(inside_pos, total_pos),
        "candidate_prevalence": _safe_div(inside_pos, int(candidate_ids.shape[0])),
        "full_domain_recall_ceiling": _safe_div(inside_pos, total_pos),
        "label_mismatch_count_vs_burned_cube": 0,
        "code_stage": "stage5_block_labels",
    }
    atomic_write_json(block4_label_manifest_path(cfg, year, month_spec), manifest)
    return {"season_year": year, "month_id": month_spec.month_id, "status": "built", **manifest}


def build_block_labels(
    config: PipelineConfig | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    months = _requested_months(cfg, requested_months)
    if not execute:
        return {
            "execute": False,
            "season_years": years,
            "months": [m.month_id for m in months],
            "fireseason_cube": str(fireseason_cube_path(cfg)),
            "label_rule": "full burned cube aggregation, not candidate raw labels",
        }
    rows = [build_block_labels_for_year_month(cfg, year, month, force=force, execute=True) for year in years for month in months]
    write_block_label_validation_reports(cfg, requested_months=[m.month_id for m in months], season_years=years)
    return {"execute": True, "rows": rows}


def validate_block_labels_for_year_month(
    config: PipelineConfig | None,
    season_year: int,
    month_spec: MonthSpec,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    label_path = block4_month_label_path(cfg, year, month_spec)
    outside_path = outside_candidate_positive_block_path(cfg, year, month_spec)
    grouping = validate_block4_grouping_for_year(cfg, year, require_exists=False)
    expected_rows = grouping.get("n_candidate_blocks")
    errors: list[str] = []
    warnings: list[str] = []
    if not label_path.exists() or not outside_path.exists():
        missing = [str(path) for path in [label_path, outside_path] if not path.exists()]
        if require_exists:
            errors.extend(missing)
        else:
            warnings.extend(missing)
        return {
            "season_year": year,
            "month_id": month_spec.month_id,
            "target_month": int(month_spec.target_month_number),
            "exists": False,
            "ok": not errors,
            "expected_rows": expected_rows,
            "errors": errors,
            "warnings": warnings,
        }
    try:
        y = np.load(label_path, mmap_mode="r", allow_pickle=False)
        outside = np.load(outside_path, mmap_mode="r", allow_pickle=False)
        if y.dtype != np.uint8:
            errors.append(f"label dtype {y.dtype} != uint8")
        if outside.dtype != np.int32:
            errors.append(f"outside block dtype {outside.dtype} != int32")
        if expected_rows is not None and y.shape != (int(expected_rows),):
            errors.append(f"label shape {y.shape} != ({expected_rows},)")
        mismatch = None
        total_pos = None
        inside_pos = int(y.sum(dtype=np.uint64))
        outside_pos = int(outside.shape[0])
        if fireseason_cube_path(cfg).exists() and candidate_block_id_path(cfg, year).exists():
            raw = _month_raw_fireseason_flat(cfg, year, month_spec)
            full_block = aggregate_fireseason_month_to_block4(raw, cfg)
            ids = np.load(candidate_block_id_path(cfg, year), mmap_mode="r", allow_pickle=False)
            expected_y = full_block[np.asarray(ids, dtype=np.int64)].astype(np.uint8, copy=False)
            mismatch = int(np.count_nonzero(np.asarray(y, dtype=np.uint8) != expected_y))
            if mismatch != 0:
                errors.append(f"label mismatch vs burned cube is {mismatch}")
            total_pos = int(full_block.sum(dtype=np.uint64))
            if inside_pos + outside_pos != total_pos:
                errors.append(f"inside + outside positives {inside_pos + outside_pos} != full-domain positives {total_pos}")
        elif require_exists:
            errors.append("fireseason cube or candidate_block_id missing for full label validation")
        else:
            warnings.append("full burned-cube validation skipped because prerequisite artifact is missing")
    except Exception as exc:
        errors.append(f"load_error={exc!r}")
        inside_pos = None
        outside_pos = None
        total_pos = None
        mismatch = None
    return {
        "season_year": year,
        "month_id": month_spec.month_id,
        "target_month": int(month_spec.target_month_number),
        "exists": True,
        "ok": not errors,
        "path": str(label_path),
        "outside_path": str(outside_path),
        "expected_rows": expected_rows,
        "candidate_positive_blocks": inside_pos,
        "outside_candidate_positive_blocks": outside_pos,
        "target_positive_blocks_full_domain": total_pos,
        "label_mismatch_count_vs_burned_cube": mismatch,
        "errors": errors,
        "warnings": warnings,
    }


def validate_block_labels(
    config: PipelineConfig | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    months = _requested_months(cfg, requested_months)
    rows = [validate_block_labels_for_year_month(cfg, year, month, require_exists=require_exists) for year in years for month in months]
    errors = [f"season_year={row['season_year']} month={row['month_id']}: {error}" for row in rows for error in row.get("errors", [])]
    warnings = [f"season_year={row['season_year']} month={row['month_id']}: {warning}" for row in rows for warning in row.get("warnings", [])]
    return {
        "ok": not errors,
        "require_exists": require_exists,
        "label_validation_source": "full burned cube aggregated to block4",
        "rows": rows,
        "errors": errors,
        "warnings": warnings,
    }


def write_block_label_validation_reports(
    config: PipelineConfig | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
) -> dict[str, str]:
    cfg = config or load_pipeline_config()
    validation = validate_block_labels(cfg, requested_months=requested_months, season_years=season_years, require_exists=False)
    path = shared_block4_root(cfg) / "audits" / "block4_label_validation.csv"
    atomic_write_csv(pd.DataFrame(validation["rows"]), path)
    return {"validation_csv": str(path)}

