from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.block_grouping import (
    block4_audit_root,
    block4_year_dir,
    candidate_block_id_path,
    load_block4_grouping,
    shared_block4_root,
    validate_block4_grouping_for_year,
)
from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.dynamic_features import dynamic_anchor_matrix_path, resolve_anchor_specs
from wildfire_pipeline.feature_engineering import (
    compute_schema_hash,
    expected_dynamic_feature_names,
    expected_static_history_feature_names,
    kept_static_history_feature_names,
)
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.resource_utils import print_resource_status
from wildfire_pipeline.static_features import static_history_matrix_path


NUM_STATS = ["mean", "min", "max", "std"]
STATIC_CATEGORICAL_FEATURE_NAMES = [
    "Global_Landform_nc_Aus_005_Landform",
    "Iwashi_nc_Aus_005_Landform",
    "locations_layer_location",
    "meybeck_nc_Aus_005_Landform",
    "pyroregions_pyroregion",
    "Vegetation_nc_Aus_005_Vegetation_Type",
]


def static_block4_path(config: PipelineConfig | None, season_year: int) -> Path:
    return block4_year_dir(config, season_year) / "x_static_block4_float32.npy"


def static_block4_manifest_path(config: PipelineConfig | None, season_year: int) -> Path:
    return block4_year_dir(config, season_year) / "static_block4_manifest.json"


def dynamic_block4_anchor_dir(config: PipelineConfig | None, season_year: int, anchor_month: int) -> Path:
    return block4_year_dir(config, season_year) / f"anchor_month_{int(anchor_month):02d}"


def dynamic_block4_anchor_path(config: PipelineConfig | None, season_year: int, anchor_month: int) -> Path:
    return dynamic_block4_anchor_dir(config, season_year, anchor_month) / "x_dynamic_block4_anchor_float32.npy"


def dynamic_block4_anchor_manifest_path(config: PipelineConfig | None, season_year: int, anchor_month: int) -> Path:
    return dynamic_block4_anchor_dir(config, season_year, anchor_month) / "dynamic_block4_anchor_manifest.json"


def block4_schema_path(config: PipelineConfig | None = None) -> Path:
    return shared_block4_root(config) / "block4_shared_feature_schema.json"


def _season_years(config: PipelineConfig, season_years: list[int] | tuple[int, ...] | range | None = None) -> list[int]:
    if season_years is None:
        start, end = config.global_config["years"]["build_years"]
        return list(range(int(start), int(end) + 1))
    years = [int(y) for y in season_years]
    if len(years) == 2 and years[0] < years[1] and max(years) - min(years) > 1:
        return list(range(years[0], years[1] + 1))
    return years


def _grid(config: PipelineConfig) -> dict[str, int]:
    grid = config.global_config["grid"]
    return {
        "scale": int(grid["block_scale"]),
        "block_h": int(grid["block_grid_shape"][0]),
        "block_w": int(grid["block_grid_shape"][1]),
        "total": int(grid["total_block4_cells"]),
    }


def _static_raw_index_groups() -> tuple[list[str], list[int], list[int], list[int]]:
    raw_names = expected_static_history_feature_names()
    kept_names = kept_static_history_feature_names()
    kept_raw_indices = [raw_names.index(name) for name in kept_names]
    categorical_kept_indices = [i for i, name in enumerate(kept_names) if name in STATIC_CATEGORICAL_FEATURE_NAMES]
    numeric_kept_indices = [i for i in range(len(kept_names)) if i not in set(categorical_kept_indices)]
    return kept_names, kept_raw_indices, numeric_kept_indices, categorical_kept_indices


def expected_static_block_feature_names() -> list[str]:
    kept_names, _kept_raw_indices, numeric_indices, categorical_indices = _static_raw_index_groups()
    names = ["block_candidate_raw_cell_count", "block_candidate_raw_cell_fraction"]
    for raw_idx in numeric_indices:
        raw_name = kept_names[raw_idx]
        for stat in NUM_STATS:
            names.append(f"{raw_name}__block4_{stat}")
    for raw_idx in categorical_indices:
        names.append(f"{kept_names[raw_idx]}__block4_first_category_code")
    return names


def expected_dynamic_block_feature_names() -> list[str]:
    names: list[str] = []
    for raw_name in expected_dynamic_feature_names():
        for stat in NUM_STATS:
            names.append(f"{raw_name}__block4_{stat}")
    return names


def expected_block_feature_schema(config: PipelineConfig | None = None) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    static_names = expected_static_block_feature_names()
    dynamic_names = expected_dynamic_block_feature_names()
    kept_names, _kept_raw_indices, numeric_indices, categorical_indices = _static_raw_index_groups()
    return {
        "created_at_utc": timestamp_utc(),
        "scale": int(cfg.global_config["grid"]["block_scale"]),
        "block_grid_shape": list(cfg.global_config["grid"]["block_grid_shape"]),
        "total_block4_cells": int(cfg.global_config["grid"]["total_block4_cells"]),
        "n_static_block_features": len(static_names),
        "n_dynamic_block_features": len(dynamic_names),
        "n_model_features_without_month_category": len(static_names) + len(dynamic_names),
        "n_model_features_with_month_category": len(static_names) + len(dynamic_names) + 1,
        "static_block_feature_names": static_names,
        "dynamic_block_feature_names": dynamic_names,
        "model_month_category_feature_name": "target_month_category",
        "raw_kept_static_feature_names": kept_names,
        "raw_static_numeric_indices": numeric_indices,
        "raw_static_categorical_indices": categorical_indices,
        "raw_dynamic_feature_names": expected_dynamic_feature_names(),
        "static_schema_hash": compute_schema_hash(static_names),
        "dynamic_schema_hash": compute_schema_hash(dynamic_names),
        "categorical_aggregation_policy": "first sorted candidate raw-cell category code; rounded integer category + 1, with 0 reserved for missing/invalid",
        "numeric_aggregation_policy": "mean/min/max/std over candidate raw cells inside each candidate block, ignoring non-finite values",
        "label_policy": "candidate block label = 1 if any raw burned cell exists anywhere in the full 4x4 block",
    }


def write_block4_schema(config: PipelineConfig | None = None) -> Path:
    return atomic_write_json(block4_schema_path(config), expected_block_feature_schema(config))


def aggregate_numeric_sorted(vals_sorted: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vals_sorted = np.asarray(vals_sorted, dtype=np.float32)
    starts = np.asarray(starts, dtype=np.int64)
    finite = np.isfinite(vals_sorted)
    valid_count = np.add.reduceat(finite.astype(np.int32, copy=False), starts, axis=0).astype(np.float32, copy=False)
    vals_zero = np.where(finite, vals_sorted, 0.0).astype(np.float32, copy=False)
    sums = np.add.reduceat(vals_zero, starts, axis=0)
    means = np.divide(sums, valid_count, out=np.full_like(sums, np.nan, dtype=np.float32), where=valid_count > 0)
    vals_for_min = np.where(finite, vals_sorted, np.inf).astype(np.float32, copy=False)
    vals_for_max = np.where(finite, vals_sorted, -np.inf).astype(np.float32, copy=False)
    mins = np.minimum.reduceat(vals_for_min, starts, axis=0)
    maxs = np.maximum.reduceat(vals_for_max, starts, axis=0)
    mins[valid_count == 0] = np.nan
    maxs[valid_count == 0] = np.nan
    sums_sq = np.add.reduceat(vals_zero * vals_zero, starts, axis=0)
    second_moment = np.divide(sums_sq, valid_count, out=np.full_like(sums_sq, np.nan, dtype=np.float32), where=valid_count > 0)
    variances = np.where(second_moment - means * means < 0, 0, second_moment - means * means)
    stds = np.sqrt(variances).astype(np.float32, copy=False)
    return means, mins, maxs, stds


def _open_build_memmap(path: Path, shape: tuple[int, int]) -> tuple[Path, np.memmap]:
    ensure_dir(path.parent)
    build_path = path.with_name(path.name + ".building")
    if build_path.exists():
        build_path.unlink()
    return build_path, np.lib.format.open_memmap(build_path, mode="w+", dtype=np.float32, shape=shape)


def build_static_block_features_for_year(
    config: PipelineConfig | None,
    season_year: int,
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    out_path = static_block4_path(cfg, year)
    grouping = validate_block4_grouping_for_year(cfg, year, require_exists=execute)
    if not execute:
        return {"season_year": year, "execute": False, "grouping": grouping, "would_write": str(out_path), "n_static_block_features": 128}
    if not grouping["ok"] or not grouping["exists"]:
        raise FileNotFoundError(f"Block grouping is required before static block execute for season_year={year}")
    existing = validate_static_block_features_for_year(cfg, year, require_exists=True)
    if existing["ok"] and not force:
        return {"season_year": year, "status": "reused_complete", **existing}
    print_resource_status(f"before static block features {year}", [shared_block4_root(cfg)])
    group = load_block4_grouping(cfg, year)
    ids = group["candidate_block_id"]
    order = np.asarray(group["raw_candidate_sort_order"], dtype=np.int64)
    starts = np.asarray(group["block_group_start"], dtype=np.int64)
    ends = np.asarray(group["block_group_end"], dtype=np.int64)
    counts = (ends - starts).astype(np.int64, copy=False)
    x_static = np.load(static_history_matrix_path(cfg, year), mmap_mode="r", allow_pickle=False)
    kept_names, kept_raw_indices, numeric_indices, categorical_indices = _static_raw_index_groups()
    if x_static.shape[0] != order.shape[0] or x_static.shape[1] != 37 or x_static.dtype != np.float32:
        raise ValueError(f"Unexpected Stage 4 static matrix for {year}: shape={x_static.shape}, dtype={x_static.dtype}")
    build_path, out = _open_build_memmap(out_path, (ids.shape[0], 128))
    out[:, 0] = counts.astype(np.float32, copy=False)
    out[:, 1] = counts.astype(np.float32, copy=False) / float(_grid(cfg)["scale"] * _grid(cfg)["scale"])
    static_chunk = max(4, int(os.environ.get("WILDFIRE_BLOCK4_STATIC_CHUNK", "64")))
    out_col = 2
    raw_numeric_cols = [kept_raw_indices[i] for i in numeric_indices]
    for start in range(0, len(raw_numeric_cols), static_chunk):
        cols = np.asarray(raw_numeric_cols[start : start + static_chunk], dtype=np.int64)
        vals = np.asarray(x_static[order[:, None], cols[None, :]], dtype=np.float32)
        means, mins, maxs, stds = aggregate_numeric_sorted(vals, starts)
        for j in range(cols.shape[0]):
            out[:, out_col] = means[:, j]
            out[:, out_col + 1] = mins[:, j]
            out[:, out_col + 2] = maxs[:, j]
            out[:, out_col + 3] = stds[:, j]
            out_col += 4
    for kept_idx in categorical_indices:
        raw_col = kept_raw_indices[kept_idx]
        first_vals = np.asarray(x_static[order[starts], raw_col], dtype=np.float32)
        cat = np.rint(first_vals).astype(np.int32, copy=False)
        out[:, out_col] = np.where(np.isfinite(first_vals) & (cat >= 0), cat + 1, 0).astype(np.float32, copy=False)
        out_col += 1
    if out_col != 128:
        raise RuntimeError(f"Static block feature column mismatch for {year}: {out_col} != 128")
    out.flush()
    del out
    os.replace(build_path, out_path)
    manifest = {
        "created_at_utc": timestamp_utc(),
        "season_year": year,
        "n_candidate_blocks": int(ids.shape[0]),
        "n_static_block_features": 128,
        "x_static_block4_path": str(out_path),
        "schema_hash": compute_schema_hash(expected_static_block_feature_names()),
        "code_stage": "stage5_static_block_features",
    }
    atomic_write_json(static_block4_manifest_path(cfg, year), manifest)
    return {"season_year": year, "status": "built", **manifest}


def build_dynamic_block_features_for_year_anchor(
    config: PipelineConfig | None,
    season_year: int,
    anchor_spec: dict[str, Any],
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    anchor_month = int(anchor_spec["anchor_month"])
    out_path = dynamic_block4_anchor_path(cfg, year, anchor_month)
    grouping = validate_block4_grouping_for_year(cfg, year, require_exists=execute)
    if not execute:
        return {
            "season_year": year,
            "anchor_month": anchor_month,
            "execute": False,
            "grouping": grouping,
            "would_write": str(out_path),
            "n_dynamic_block_features": 1152,
        }
    if not grouping["ok"] or not grouping["exists"]:
        raise FileNotFoundError(f"Block grouping is required before dynamic block execute for season_year={year}")
    existing = validate_dynamic_block_features_for_year_anchor(cfg, year, anchor_spec, require_exists=True)
    if existing["ok"] and not force:
        return {"season_year": year, "anchor_month": anchor_month, "status": "reused_complete", **existing}
    print_resource_status(f"before dynamic block features {year} anchor {anchor_month:02d}", [shared_block4_root(cfg)])
    group = load_block4_grouping(cfg, year)
    ids = group["candidate_block_id"]
    order = np.asarray(group["raw_candidate_sort_order"], dtype=np.int64)
    starts = np.asarray(group["block_group_start"], dtype=np.int64)
    x_dyn = np.load(dynamic_anchor_matrix_path(cfg, year, anchor_month), mmap_mode="r", allow_pickle=False)
    if x_dyn.shape != (order.shape[0], 288) or x_dyn.dtype != np.float32:
        raise ValueError(f"Unexpected Stage 4 dynamic matrix for {year} anchor {anchor_month:02d}: shape={x_dyn.shape}, dtype={x_dyn.dtype}")
    build_path, out = _open_build_memmap(out_path, (ids.shape[0], 1152))
    dynamic_chunk = max(4, int(os.environ.get("WILDFIRE_BLOCK4_DYNAMIC_CHUNK", "32")))
    out_col = 0
    for start in range(0, 288, dynamic_chunk):
        end = min(start + dynamic_chunk, 288)
        vals = np.asarray(x_dyn[:, start:end][order, :], dtype=np.float32)
        means, mins, maxs, stds = aggregate_numeric_sorted(vals, starts)
        for j in range(end - start):
            out[:, out_col] = means[:, j]
            out[:, out_col + 1] = mins[:, j]
            out[:, out_col + 2] = maxs[:, j]
            out[:, out_col + 3] = stds[:, j]
            out_col += 4
    if out_col != 1152:
        raise RuntimeError(f"Dynamic block feature column mismatch for {year} anchor {anchor_month:02d}: {out_col} != 1152")
    out.flush()
    del out
    os.replace(build_path, out_path)
    anchor_year = year + int(anchor_spec["anchor_calendar_year_offset_from_season_year"])
    manifest = {
        "created_at_utc": timestamp_utc(),
        "season_year": year,
        "anchor_month": anchor_month,
        "anchor_calendar_year": anchor_year,
        "anchor_yyyymm": f"{anchor_year:04d}-{anchor_month:02d}",
        "target_months_that_use_this_anchor": list(anchor_spec["target_months_that_use_this_anchor"]),
        "n_candidate_blocks": int(ids.shape[0]),
        "n_dynamic_block_features": 1152,
        "x_dynamic_block4_anchor_path": str(out_path),
        "schema_hash": compute_schema_hash(expected_dynamic_block_feature_names()),
        "code_stage": "stage5_dynamic_block_features",
    }
    atomic_write_json(dynamic_block4_anchor_manifest_path(cfg, year, anchor_month), manifest)
    return {"season_year": year, "anchor_month": anchor_month, "status": "built", **manifest}


def _block4_feature_workers(workers: int | None) -> int:
    if workers is None:
        return max(1, int(os.environ.get("WILDFIRE_BLOCK4_YEAR_WORKERS", "2")))
    return max(1, int(workers))


def _block4_feature_worker_init() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def _build_static_block_worker(task: dict[str, Any]) -> dict[str, Any]:
    _block4_feature_worker_init()
    started = time.monotonic()
    cfg = load_pipeline_config(task["config_dir"])
    result = build_static_block_features_for_year(
        cfg,
        int(task["season_year"]),
        force=bool(task["force"]),
        execute=True,
    )
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return result


def _build_dynamic_block_worker(task: dict[str, Any]) -> dict[str, Any]:
    _block4_feature_worker_init()
    started = time.monotonic()
    cfg = load_pipeline_config(task["config_dir"])
    result = build_dynamic_block_features_for_year_anchor(
        cfg,
        int(task["season_year"]),
        task["anchor_spec"],
        force=bool(task["force"]),
        execute=True,
    )
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return result


def _run_block4_tasks(
    label: str,
    tasks: list[dict[str, Any]],
    workers: int,
    worker_fn,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not tasks:
        return rows
    n_workers = min(max(1, int(workers)), len(tasks))
    print(f"{label}: build_needed={len(tasks)} workers={n_workers}", flush=True)
    if n_workers <= 1:
        for i, task in enumerate(tasks, start=1):
            result = worker_fn(task)
            rows.append(result)
            print(f"{label} {i}/{len(tasks)} {result.get('season_year')} {result.get('anchor_month', '')} {result.get('status')} elapsed={result.get('elapsed_seconds')}s", flush=True)
        return rows
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_block4_feature_worker_init) as pool:
        future_to_task = {pool.submit(worker_fn, task): task for task in tasks}
        for i, future in enumerate(as_completed(future_to_task), start=1):
            task = future_to_task[future]
            try:
                result = future.result()
            except Exception as exc:
                for pending in future_to_task:
                    pending.cancel()
                raise RuntimeError(
                    f"{label} failed: season_year={task.get('season_year')} "
                    f"anchor_month={int(task.get('anchor_spec', {}).get('anchor_month', 0)):02d}"
                ) from exc
            rows.append(result)
            print(f"{label} {i}/{len(tasks)} {result.get('season_year')} {result.get('anchor_month', '')} {result.get('status')} elapsed={result.get('elapsed_seconds')}s", flush=True)
    return rows


def build_shared_block_features(
    config: PipelineConfig | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    build_static: bool = True,
    build_dynamic: bool = True,
    force: bool = False,
    execute: bool = False,
    workers: int | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    anchors = resolve_anchor_specs(cfg, requested_months=requested_months)
    if not execute:
        return {
            "execute": False,
            "root": str(shared_block4_root(cfg)),
            "season_years": years,
            "anchor_specs": anchors,
            "build_static": build_static,
            "build_dynamic": build_dynamic,
            "n_static_block_features": 128,
            "n_dynamic_block_features": 1152,
        }
    ensure_dir(shared_block4_root(cfg))
    write_block4_schema(cfg)
    rows_static = []
    rows_dynamic = []
    n_workers = _block4_feature_workers(workers)
    if build_static:
        static_tasks = []
        for year in years:
            if not force:
                existing = validate_static_block_features_for_year(cfg, year, require_exists=True)
                if existing["ok"]:
                    rows_static.append({"season_year": year, "status": "reused_complete", **existing})
                    continue
            static_tasks.append({"config_dir": str(cfg.config_dir), "season_year": int(year), "force": bool(force)})
        reused_static = sum(1 for row in rows_static if row.get("status") == "reused_complete")
        print(f"Block4 static features: reused={reused_static} build_needed={len(static_tasks)} workers={min(n_workers, max(1, len(static_tasks))) if static_tasks else 0}", flush=True)
        rows_static.extend(_run_block4_tasks("Block4 static features", static_tasks, n_workers, _build_static_block_worker))
    if build_dynamic:
        dynamic_tasks = []
        for year in years:
            for anchor in anchors:
                if not force:
                    existing = validate_dynamic_block_features_for_year_anchor(cfg, year, anchor, require_exists=True)
                    if existing["ok"]:
                        rows_dynamic.append({"season_year": year, "anchor_month": int(anchor["anchor_month"]), "status": "reused_complete", **existing})
                        continue
                dynamic_tasks.append({"config_dir": str(cfg.config_dir), "season_year": int(year), "anchor_spec": anchor, "force": bool(force)})
        reused_dynamic = sum(1 for row in rows_dynamic if row.get("status") == "reused_complete")
        print(f"Block4 dynamic features: reused={reused_dynamic} build_needed={len(dynamic_tasks)} workers={min(n_workers, max(1, len(dynamic_tasks))) if dynamic_tasks else 0}", flush=True)
        rows_dynamic.extend(_run_block4_tasks("Block4 dynamic features", dynamic_tasks, n_workers, _build_dynamic_block_worker))
    validation = validate_shared_block_features(cfg, requested_months=requested_months, season_years=years, require_exists=True)
    atomic_write_csv(pd.DataFrame(validation["static_rows"]), block4_audit_root(cfg) / "block4_static_validation.csv")
    atomic_write_csv(pd.DataFrame(validation["dynamic_rows"]), block4_audit_root(cfg) / "block4_dynamic_anchor_validation.csv")
    return {
        "execute": True,
        "root": str(shared_block4_root(cfg)),
        "workers_requested": workers,
        "static_rows": rows_static,
        "dynamic_rows": rows_dynamic,
        "validation": validation,
    }


def validate_static_block_features_for_year(
    config: PipelineConfig | None,
    season_year: int,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    path = static_block4_path(cfg, year)
    grouping = validate_block4_grouping_for_year(cfg, year, require_exists=False)
    expected_rows = grouping.get("n_candidate_blocks")
    errors: list[str] = []
    warnings: list[str] = []
    if not path.exists():
        if require_exists:
            errors.append("missing")
        else:
            warnings.append("missing")
        return {"season_year": year, "exists": False, "ok": not errors, "path": str(path), "expected_rows": expected_rows, "expected_features": 128, "errors": errors, "warnings": warnings}
    try:
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        if x.dtype != np.float32:
            errors.append(f"dtype {x.dtype} != float32")
        if x.ndim != 2 or x.shape[1] != 128:
            errors.append(f"shape {x.shape} does not have 128 features")
        if expected_rows is not None and x.shape[0] != int(expected_rows):
            errors.append(f"row count {x.shape[0]} != candidate block count {expected_rows}")
        if x.ndim == 2 and x.shape[1] >= 2:
            counts = x[:, :2]
            if not np.isfinite(counts).all():
                errors.append("static block count features contain NaN/inf")
        shape = tuple(int(v) for v in x.shape)
        dtype = str(x.dtype)
    except Exception as exc:
        errors.append(f"load_error={exc!r}")
        shape = None
        dtype = None
    return {"season_year": year, "exists": True, "ok": not errors, "path": str(path), "shape": shape, "dtype": dtype, "expected_rows": expected_rows, "expected_features": 128, "errors": errors, "warnings": warnings}


def validate_dynamic_block_features_for_year_anchor(
    config: PipelineConfig | None,
    season_year: int,
    anchor_spec: dict[str, Any],
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    anchor_month = int(anchor_spec["anchor_month"])
    path = dynamic_block4_anchor_path(cfg, year, anchor_month)
    grouping = validate_block4_grouping_for_year(cfg, year, require_exists=False)
    expected_rows = grouping.get("n_candidate_blocks")
    errors: list[str] = []
    warnings: list[str] = []
    if not path.exists():
        if require_exists:
            errors.append("missing")
        else:
            warnings.append("missing")
        return {"season_year": year, "anchor_month": anchor_month, "exists": False, "ok": not errors, "path": str(path), "expected_rows": expected_rows, "expected_features": 1152, "errors": errors, "warnings": warnings}
    try:
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        if x.dtype != np.float32:
            errors.append(f"dtype {x.dtype} != float32")
        if x.ndim != 2 or x.shape[1] != 1152:
            errors.append(f"shape {x.shape} does not have 1152 features")
        if expected_rows is not None and x.shape[0] != int(expected_rows):
            errors.append(f"row count {x.shape[0]} != candidate block count {expected_rows}")
        shape = tuple(int(v) for v in x.shape)
        dtype = str(x.dtype)
    except Exception as exc:
        errors.append(f"load_error={exc!r}")
        shape = None
        dtype = None
    return {"season_year": year, "anchor_month": anchor_month, "exists": True, "ok": not errors, "path": str(path), "shape": shape, "dtype": dtype, "expected_rows": expected_rows, "expected_features": 1152, "errors": errors, "warnings": warnings}


def validate_shared_block_features(
    config: PipelineConfig | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    anchors = resolve_anchor_specs(cfg, requested_months=requested_months)
    schema = expected_block_feature_schema(cfg)
    schema_errors = []
    if schema["n_static_block_features"] != 128:
        schema_errors.append("static block feature count is not 128")
    if schema["n_dynamic_block_features"] != 1152:
        schema_errors.append("dynamic block feature count is not 1152")
    if schema["n_model_features_with_month_category"] != 1281:
        schema_errors.append("final model feature count with month category is not 1281")
    static_rows = [validate_static_block_features_for_year(cfg, year, require_exists=require_exists) for year in years]
    dynamic_rows = [validate_dynamic_block_features_for_year_anchor(cfg, year, anchor, require_exists=require_exists) for year in years for anchor in anchors]
    errors = list(schema_errors)
    warnings = []
    for row in static_rows + dynamic_rows:
        errors.extend([f"{row.get('season_year')} {row.get('anchor_month', '')}: {e}" for e in row.get("errors", [])])
        warnings.extend([f"{row.get('season_year')} {row.get('anchor_month', '')}: {w}" for w in row.get("warnings", [])])
    return {
        "root": str(shared_block4_root(cfg)),
        "exists": shared_block4_root(cfg).exists(),
        "ok": not errors,
        "require_exists": require_exists,
        "schema": schema,
        "static_rows": static_rows,
        "dynamic_rows": dynamic_rows,
        "errors": errors,
        "warnings": warnings,
    }
