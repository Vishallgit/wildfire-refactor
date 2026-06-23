from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import pandas as pd

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_save_npy, atomic_write_csv, atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.path_resolver import resolve_output_root
from wildfire_pipeline.target_cube import get_target_netcdf_path, read_target_calendar


def block4_monthly_burn_cache_root(config: PipelineConfig | None = None) -> Path:
    cfg = config or load_pipeline_config()
    root_name = str(cfg.global_config["paths"].get("block4_monthly_burn_cache_root", "block4_monthly_burn_cache_v1"))
    return resolve_output_root(cfg) / root_name


def block4_monthly_burn_path(config: PipelineConfig | None, year: int, month: int) -> Path:
    return block4_monthly_burn_cache_root(config) / f"burned_block4_{int(year):04d}-{int(month):02d}.uint8.npy"


def _parse_yyyymm(text: str) -> tuple[int, int]:
    year, month = str(text).split("-", 1)
    return int(year), int(month)


def _month_key(year: int, month: int) -> int:
    return int(year) * 12 + int(month)


def _select_calendar_rows(calendar: pd.DataFrame, start_month: str | None, end_month: str | None) -> pd.DataFrame:
    out = calendar.copy()
    if start_month:
        sy, sm = _parse_yyyymm(start_month)
        out = out.loc[out.apply(lambda row: _month_key(row.calendar_year, row.calendar_month) >= _month_key(sy, sm), axis=1)]
    if end_month:
        ey, em = _parse_yyyymm(end_month)
        out = out.loc[out.apply(lambda row: _month_key(row.calendar_year, row.calendar_month) <= _month_key(ey, em), axis=1)]
    return out.sort_values(["calendar_year", "calendar_month"]).reset_index(drop=True)


def _array_stats(arr: np.ndarray) -> dict[str, Any]:
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "positive_blocks": int(arr.sum(dtype=np.uint64)),
        "positive_fraction": float(arr.mean()) if arr.size else 0.0,
        "finite_fraction": 1.0,
    }


def _build_one_month(task: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    target_path = Path(task["target_path"])
    out_path = Path(task["out_path"])
    band_index = int(task["band_index"])
    raw_shape = tuple(int(x) for x in task["raw_grid_shape"])
    block_shape = tuple(int(x) for x in task["block_grid_shape"])
    scale = int(task["block_scale"])
    if raw_shape[0] != block_shape[0] * scale or raw_shape[1] != block_shape[1] * scale:
        raise ValueError(f"Raw/block shape mismatch: raw={raw_shape} block={block_shape} scale={scale}")
    if out_path.exists() and not bool(task["force"]):
        arr = np.load(out_path, mmap_mode="r", allow_pickle=False)
        return {
            "yyyymm": task["yyyymm"],
            "calendar_year": int(task["calendar_year"]),
            "calendar_month": int(task["calendar_month"]),
            "band_index": band_index,
            "path": str(out_path),
            "reused": True,
            **_array_stats(np.asarray(arr)),
        }
    with h5py.File(target_path, "r") as h5:
        raw = np.asarray(h5["burned_area"][band_index, :, :])
    if raw.shape != raw_shape:
        raise ValueError(f"Unexpected raw target shape for {task['yyyymm']}: {raw.shape} vs {raw_shape}")
    burned = np.isfinite(raw) & (raw > 0)
    block = burned.reshape(block_shape[0], scale, block_shape[1], scale).any(axis=(1, 3)).astype(np.uint8, copy=False)
    atomic_save_npy(out_path, block)
    return {
        "yyyymm": task["yyyymm"],
        "calendar_year": int(task["calendar_year"]),
        "calendar_month": int(task["calendar_month"]),
        "band_index": band_index,
        "path": str(out_path),
        "reused": False,
        **_array_stats(block),
    }


def build_block4_monthly_burn_cache_plan(
    config: PipelineConfig | None = None,
    start_month: str | None = None,
    end_month: str | None = "2022-12",
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    root = block4_monthly_burn_cache_root(cfg)
    target_path = get_target_netcdf_path(cfg)
    if not target_path.exists():
        return {
            "root": str(root),
            "target_netcdf": str(target_path),
            "target_exists": False,
            "start_month": start_month,
            "end_month": end_month,
            "month_count": None,
            "first_month": None,
            "last_month": None,
            "block_grid_shape": list(cfg.global_config["grid"]["block_grid_shape"]),
            "raw_grid_shape": list(cfg.global_config["grid"]["raw_grid_shape"]),
            "block_scale": int(cfg.global_config["grid"]["block_scale"]),
            "writes_dense_full_domain_monthly_labels": True,
            "used_for_lagged_burn_history_features": True,
            "plan_warning": "Target NetCDF is not visible from this machine; execute this step on Lambda.",
        }
    calendar = _select_calendar_rows(read_target_calendar(cfg), start_month, end_month)
    return {
        "root": str(root),
        "target_netcdf": str(target_path),
        "target_exists": True,
        "start_month": start_month,
        "end_month": end_month,
        "month_count": int(len(calendar)),
        "first_month": str(calendar["yyyymm"].iloc[0]) if len(calendar) else None,
        "last_month": str(calendar["yyyymm"].iloc[-1]) if len(calendar) else None,
        "block_grid_shape": list(cfg.global_config["grid"]["block_grid_shape"]),
        "raw_grid_shape": list(cfg.global_config["grid"]["raw_grid_shape"]),
        "block_scale": int(cfg.global_config["grid"]["block_scale"]),
        "writes_dense_full_domain_monthly_labels": True,
        "used_for_lagged_burn_history_features": True,
    }


def build_block4_monthly_burn_cache(
    config: PipelineConfig | None = None,
    start_month: str | None = None,
    end_month: str | None = "2022-12",
    workers: int = 4,
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    plan = build_block4_monthly_burn_cache_plan(cfg, start_month=start_month, end_month=end_month)
    if not execute:
        return {"execute": False, "plan": plan}
    root = ensure_dir(block4_monthly_burn_cache_root(cfg))
    calendar = _select_calendar_rows(read_target_calendar(cfg), start_month, end_month)
    target_path = get_target_netcdf_path(cfg)
    tasks = []
    for row in calendar.itertuples(index=False):
        tasks.append(
            {
                "target_path": str(target_path),
                "yyyymm": str(row.yyyymm),
                "calendar_year": int(row.calendar_year),
                "calendar_month": int(row.calendar_month),
                "band_index": int(row.band_index),
                "out_path": str(root / f"burned_block4_{row.yyyymm}.uint8.npy"),
                "raw_grid_shape": list(cfg.global_config["grid"]["raw_grid_shape"]),
                "block_grid_shape": list(cfg.global_config["grid"]["block_grid_shape"]),
                "block_scale": int(cfg.global_config["grid"]["block_scale"]),
                "force": bool(force),
            }
        )
    rows: list[dict[str, Any]] = []
    if int(workers) <= 1:
        for task in tasks:
            rows.append(_build_one_month(task))
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            futures = [pool.submit(_build_one_month, task) for task in tasks]
            for future in as_completed(futures):
                rows.append(future.result())
    rows = sorted(rows, key=lambda row: (int(row["calendar_year"]), int(row["calendar_month"])))
    inventory = atomic_write_csv(pd.DataFrame(rows), root / "block4_monthly_burn_inventory.csv")
    manifest = {
        "schema_version": 1,
        "created_at_utc": timestamp_utc(),
        "execute": True,
        "root": str(root),
        "target_netcdf": str(target_path),
        "start_month": start_month,
        "end_month": end_month,
        "month_count": len(rows),
        "first_month": rows[0]["yyyymm"] if rows else None,
        "last_month": rows[-1]["yyyymm"] if rows else None,
        "workers": int(workers),
        "force": bool(force),
        "inventory": str(inventory),
        "block_grid_shape": list(cfg.global_config["grid"]["block_grid_shape"]),
        "raw_grid_shape": list(cfg.global_config["grid"]["raw_grid_shape"]),
        "block_scale": int(cfg.global_config["grid"]["block_scale"]),
    }
    atomic_write_json(root / "block4_monthly_burn_cache_manifest.json", manifest)
    return {"manifest": manifest, "rows": rows}


def validate_block4_monthly_burn_cache(
    config: PipelineConfig | None = None,
    months: Iterable[str] | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    root = block4_monthly_burn_cache_root(cfg)
    expected_shape = tuple(int(x) for x in cfg.global_config["grid"]["block_grid_shape"])
    requested = list(months or [])
    if not requested:
        calendar = _select_calendar_rows(read_target_calendar(cfg), None, "2022-12")
        requested = [str(row.yyyymm) for row in calendar.itertuples(index=False)]
    rows = []
    errors: list[str] = []
    for yyyymm in requested:
        y, m = _parse_yyyymm(yyyymm)
        path = block4_monthly_burn_path(cfg, y, m)
        exists = path.exists()
        ok = exists or not require_exists
        row: dict[str, Any] = {"yyyymm": yyyymm, "path": str(path), "exists": exists, "ok": ok}
        if exists:
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            row.update({"shape": list(arr.shape), "dtype": str(arr.dtype)})
            if tuple(arr.shape) != expected_shape:
                ok = False
                errors.append(f"{yyyymm}: shape {arr.shape} != {expected_shape}")
            if arr.dtype != np.uint8:
                ok = False
                errors.append(f"{yyyymm}: dtype {arr.dtype} != uint8")
            row["ok"] = ok
        elif require_exists:
            errors.append(f"missing {path}")
        rows.append(row)
    return {"ok": not errors, "root": str(root), "require_exists": bool(require_exists), "rows": rows, "errors": errors}
