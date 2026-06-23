from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.candidate_universe import load_candidate_index, shared_candidate_universe_root, validate_universe_year_bundle
from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_save_npy, atomic_write_csv, atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.path_resolver import resolve_output_root


def shared_block4_root(config: PipelineConfig | None = None) -> Path:
    cfg = config or load_pipeline_config()
    root_name = str(cfg.global_config["paths"].get("shared_block4_root", "block4_shared_feature_store_fireseason_v1"))
    return resolve_output_root(cfg) / root_name


def block4_audit_root(config: PipelineConfig | None = None) -> Path:
    return shared_block4_root(config) / "audits"


def block4_year_dir(config: PipelineConfig | None, season_year: int) -> Path:
    return shared_block4_root(config) / f"season_year_{int(season_year)}"


def candidate_block_id_path(config: PipelineConfig | None, season_year: int) -> Path:
    return block4_year_dir(config, season_year) / "candidate_block_id_int32.npy"


def candidate_block_row_path(config: PipelineConfig | None, season_year: int) -> Path:
    return block4_year_dir(config, season_year) / "candidate_block_row_uint16.npy"


def candidate_block_col_path(config: PipelineConfig | None, season_year: int) -> Path:
    return block4_year_dir(config, season_year) / "candidate_block_col_uint16.npy"


def block_group_start_path(config: PipelineConfig | None, season_year: int) -> Path:
    return block4_year_dir(config, season_year) / "block_group_start_int64.npy"


def block_group_end_path(config: PipelineConfig | None, season_year: int) -> Path:
    return block4_year_dir(config, season_year) / "block_group_end_int64.npy"


def raw_candidate_sort_order_path(config: PipelineConfig | None, season_year: int) -> Path:
    return block4_year_dir(config, season_year) / "raw_candidate_sort_order_int32.npy"


def raw_candidate_block_id_path(config: PipelineConfig | None, season_year: int) -> Path:
    return block4_year_dir(config, season_year) / "raw_candidate_block_id_int32.npy"


def block4_grouping_manifest_path(config: PipelineConfig | None, season_year: int) -> Path:
    return block4_year_dir(config, season_year) / "block4_grouping_manifest.json"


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
    raw_h, raw_w = [int(x) for x in grid["raw_grid_shape"]]
    scale = int(grid["block_scale"])
    block_h, block_w = [int(x) for x in grid["block_grid_shape"]]
    total = int(grid["total_block4_cells"])
    return {"raw_h": raw_h, "raw_w": raw_w, "scale": scale, "block_h": block_h, "block_w": block_w, "total": total}


def raw_candidate_to_block_id(candidate_raw_index: np.ndarray, raw_w: int = 9000, scale: int = 4) -> np.ndarray:
    idx = np.asarray(candidate_raw_index, dtype=np.int64)
    raw_row = idx // int(raw_w)
    raw_col = idx % int(raw_w)
    block_w = int(raw_w) // int(scale)
    return ((raw_row // int(scale)) * block_w + (raw_col // int(scale))).astype(np.int32, copy=False)


def block_id_to_row_col(block_id: np.ndarray, block_w: int = 2250) -> tuple[np.ndarray, np.ndarray]:
    bid = np.asarray(block_id, dtype=np.int64)
    return (bid // int(block_w)).astype(np.uint16, copy=False), (bid % int(block_w)).astype(np.uint16, copy=False)


def build_block4_grouping_for_year(
    config: PipelineConfig | None,
    season_year: int,
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    validation = validate_universe_year_bundle(year, cfg, require_exists=execute)
    if not execute:
        return {
            "season_year": year,
            "execute": False,
            "candidate_universe": validation,
            "would_write_dir": str(block4_year_dir(cfg, year)),
        }
    if not validation.get("exists") or not validation.get("ok"):
        raise FileNotFoundError(f"Stage 3 candidate universe is required before block grouping execute: {shared_candidate_universe_root(cfg)}")
    existing = validate_block4_grouping_for_year(cfg, year, require_exists=True)
    if existing["ok"] and not force:
        return {"season_year": year, "status": "reused_complete", **existing}

    grid = _grid(cfg)
    candidate_idx = np.asarray(load_candidate_index(year, cfg), dtype=np.int64)
    raw_block = raw_candidate_to_block_id(candidate_idx, raw_w=grid["raw_w"], scale=grid["scale"])
    order = np.argsort(raw_block, kind="stable").astype(np.int32, copy=False)
    sorted_block = raw_block[order]
    candidate_block_id, starts, counts = np.unique(sorted_block, return_index=True, return_counts=True)
    ends = starts + counts
    if counts.size and int(counts.max()) > grid["scale"] * grid["scale"]:
        raise RuntimeError(f"season_year={year}: max raw candidates per block is {int(counts.max())}, expected <= {grid['scale'] * grid['scale']}")
    if candidate_block_id.size and int(candidate_block_id.max()) >= grid["total"]:
        raise RuntimeError(f"season_year={year}: block id exceeds total block count")
    block_rows, block_cols = block_id_to_row_col(candidate_block_id, block_w=grid["block_w"])
    out_dir = ensure_dir(block4_year_dir(cfg, year))
    atomic_save_npy(candidate_block_id_path(cfg, year), candidate_block_id.astype(np.int32, copy=False))
    atomic_save_npy(candidate_block_row_path(cfg, year), block_rows)
    atomic_save_npy(candidate_block_col_path(cfg, year), block_cols)
    atomic_save_npy(block_group_start_path(cfg, year), starts.astype(np.int64, copy=False))
    atomic_save_npy(block_group_end_path(cfg, year), ends.astype(np.int64, copy=False))
    atomic_save_npy(raw_candidate_sort_order_path(cfg, year), order.astype(np.int32, copy=False))
    atomic_save_npy(raw_candidate_block_id_path(cfg, year), raw_block.astype(np.int32, copy=False))
    manifest = {
        "created_at_utc": timestamp_utc(),
        "season_year": year,
        "n_candidate_raw_cells": int(candidate_idx.shape[0]),
        "n_candidate_blocks": int(candidate_block_id.shape[0]),
        "max_candidate_raw_cells_per_block": int(counts.max(initial=0)),
        "block_scale": grid["scale"],
        "block_grid_shape": [grid["block_h"], grid["block_w"]],
        "total_block4_cells": grid["total"],
        "candidate_universe_root": str(shared_candidate_universe_root(cfg)),
        "code_stage": "stage5_block4_grouping",
    }
    atomic_write_json(block4_grouping_manifest_path(cfg, year), manifest)
    return {"season_year": year, "status": "built", "out_dir": str(out_dir), **manifest}


def _block4_workers(workers: int | None) -> int:
    if workers is None:
        return max(1, int(os.environ.get("WILDFIRE_BLOCK4_YEAR_WORKERS", "2")))
    return max(1, int(workers))


def _build_block4_grouping_worker(task: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    cfg = load_pipeline_config(task["config_dir"])
    result = build_block4_grouping_for_year(
        cfg,
        int(task["season_year"]),
        force=bool(task["force"]),
        execute=True,
    )
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return result


def build_block4_grouping_store(
    config: PipelineConfig | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    force: bool = False,
    execute: bool = False,
    workers: int | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    if not execute:
        return {
            "execute": False,
            "root": str(shared_block4_root(cfg)),
            "season_years": years,
            "candidate_universe_root": str(shared_candidate_universe_root(cfg)),
        }
    ensure_dir(shared_block4_root(cfg))
    rows: list[dict[str, Any]] = []
    tasks = [{"config_dir": str(cfg.config_dir), "season_year": int(year), "force": bool(force)} for year in years]
    n_workers = min(_block4_workers(workers), max(1, len(tasks))) if tasks else 0
    print(f"Block4 grouping years: build_needed={len(tasks)} workers={n_workers}", flush=True)
    if tasks and n_workers <= 1:
        for i, task in enumerate(tasks, start=1):
            result = _build_block4_grouping_worker(task)
            rows.append(result)
            print(f"Block4 grouping {i}/{len(tasks)} {result.get('season_year')} {result.get('status')} elapsed={result.get('elapsed_seconds')}s", flush=True)
    elif tasks:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            future_to_task = {pool.submit(_build_block4_grouping_worker, task): task for task in tasks}
            for i, future in enumerate(as_completed(future_to_task), start=1):
                result = future.result()
                rows.append(result)
                print(f"Block4 grouping {i}/{len(tasks)} {result.get('season_year')} {result.get('status')} elapsed={result.get('elapsed_seconds')}s", flush=True)
    validation = validate_block4_grouping_store(cfg, years, require_exists=True)
    atomic_write_csv(pd.DataFrame(validation["year_rows"]), block4_audit_root(cfg) / "block4_grouping_validation.csv")
    return {"execute": True, "root": str(shared_block4_root(cfg)), "workers_requested": workers, "year_workers": n_workers, "year_rows": rows, "validation": validation}


def load_block4_grouping(config: PipelineConfig | None, season_year: int) -> dict[str, np.ndarray]:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    return {
        "candidate_block_id": np.load(candidate_block_id_path(cfg, year), mmap_mode="r", allow_pickle=False),
        "candidate_block_row": np.load(candidate_block_row_path(cfg, year), mmap_mode="r", allow_pickle=False),
        "candidate_block_col": np.load(candidate_block_col_path(cfg, year), mmap_mode="r", allow_pickle=False),
        "block_group_start": np.load(block_group_start_path(cfg, year), mmap_mode="r", allow_pickle=False),
        "block_group_end": np.load(block_group_end_path(cfg, year), mmap_mode="r", allow_pickle=False),
        "raw_candidate_sort_order": np.load(raw_candidate_sort_order_path(cfg, year), mmap_mode="r", allow_pickle=False),
        "raw_candidate_block_id": np.load(raw_candidate_block_id_path(cfg, year), mmap_mode="r", allow_pickle=False),
    }


def validate_block4_grouping_for_year(
    config: PipelineConfig | None,
    season_year: int,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    paths = {
        "candidate_block_id": candidate_block_id_path(cfg, year),
        "candidate_block_row": candidate_block_row_path(cfg, year),
        "candidate_block_col": candidate_block_col_path(cfg, year),
        "block_group_start": block_group_start_path(cfg, year),
        "block_group_end": block_group_end_path(cfg, year),
        "raw_candidate_sort_order": raw_candidate_sort_order_path(cfg, year),
        "raw_candidate_block_id": raw_candidate_block_id_path(cfg, year),
    }
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        return {
            "season_year": year,
            "exists": False,
            "ok": not require_exists,
            "missing": missing,
            "warnings": missing if not require_exists else [],
            "errors": missing if require_exists else [],
            "path": str(block4_year_dir(cfg, year)),
        }
    grid = _grid(cfg)
    errors: list[str] = []
    try:
        ids = np.load(paths["candidate_block_id"], mmap_mode="r", allow_pickle=False)
        rows = np.load(paths["candidate_block_row"], mmap_mode="r", allow_pickle=False)
        cols = np.load(paths["candidate_block_col"], mmap_mode="r", allow_pickle=False)
        starts = np.load(paths["block_group_start"], mmap_mode="r", allow_pickle=False)
        ends = np.load(paths["block_group_end"], mmap_mode="r", allow_pickle=False)
        order = np.load(paths["raw_candidate_sort_order"], mmap_mode="r", allow_pickle=False)
        raw_block = np.load(paths["raw_candidate_block_id"], mmap_mode="r", allow_pickle=False)
        if ids.dtype != np.int32:
            errors.append(f"candidate_block_id dtype {ids.dtype} != int32")
        if rows.dtype != np.uint16 or cols.dtype != np.uint16:
            errors.append("candidate_block_row/col dtype must be uint16")
        if starts.dtype != np.int64 or ends.dtype != np.int64:
            errors.append("block_group_start/end dtype must be int64")
        if order.dtype != np.int32:
            errors.append(f"raw_candidate_sort_order dtype {order.dtype} != int32")
        if raw_block.dtype != np.int32:
            errors.append(f"raw_candidate_block_id dtype {raw_block.dtype} != int32")
        if rows.shape != ids.shape or cols.shape != ids.shape or starts.shape != ids.shape or ends.shape != ids.shape:
            errors.append("grouping block arrays have inconsistent shapes")
        if ids.size > 1 and np.any(np.diff(ids) <= 0):
            errors.append("candidate_block_id is not strictly sorted unique")
        if ids.size and int(ids.max()) >= grid["total"]:
            errors.append("candidate_block_id exceeds total block4 cells")
        if ids.size and (np.any(rows != (ids.astype(np.int64) // grid["block_w"])) or np.any(cols != (ids.astype(np.int64) % grid["block_w"]))):
            errors.append("candidate_block row/col mapping mismatch")
        group_lengths = ends - starts
        if group_lengths.size and (np.any(group_lengths < 1) or np.any(group_lengths > grid["scale"] * grid["scale"])):
            errors.append("group lengths must be between 1 and 16")
        if raw_block.shape != order.shape:
            errors.append("raw_candidate_block_id and sort_order shapes differ")
        if ids.shape[0] > raw_block.shape[0]:
            errors.append("candidate blocks exceed candidate raw cells")
        n_candidate_blocks = int(ids.shape[0])
        n_candidate_raw_cells = int(raw_block.shape[0])
        max_group = int(group_lengths.max(initial=0))
    except Exception as exc:
        errors.append(f"load_error={exc!r}")
        n_candidate_blocks = None
        n_candidate_raw_cells = None
        max_group = None
    return {
        "season_year": year,
        "exists": True,
        "ok": not errors,
        "path": str(block4_year_dir(cfg, year)),
        "n_candidate_blocks": n_candidate_blocks,
        "n_candidate_raw_cells": n_candidate_raw_cells,
        "max_candidate_raw_cells_per_block": max_group,
        "errors": errors,
        "warnings": [],
    }


def validate_block4_grouping_store(
    config: PipelineConfig | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    rows = [validate_block4_grouping_for_year(cfg, year, require_exists=require_exists) for year in years]
    errors = [f"season_year={row['season_year']}: {error}" for row in rows for error in row.get("errors", [])]
    warnings = [f"season_year={row['season_year']}: {warning}" for row in rows for warning in row.get("warnings", [])]
    return {
        "root": str(shared_block4_root(cfg)),
        "exists": shared_block4_root(cfg).exists(),
        "ok": not errors,
        "require_exists": require_exists,
        "year_rows": rows,
        "errors": errors,
        "warnings": warnings,
    }
