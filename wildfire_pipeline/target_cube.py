from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import pandas as pd

from wildfire_pipeline.config import MonthSpec, PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.path_resolver import resolve_output_root
from wildfire_pipeline.target_calendar import season_year_to_target_date


FIRESEASON_MONTH_ORDER = [8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7]
ASO_MONTH_ORDER = [8, 9, 10]
TARGET_VARIABLE = "burned_area"


def _cfg(config: PipelineConfig | None = None) -> PipelineConfig:
    return config or load_pipeline_config()


def get_target_netcdf_path(config: PipelineConfig | None = None) -> Path:
    pipeline_config = _cfg(config)
    paths = pipeline_config.global_config["paths"]
    root = Path(str(paths["raw_data_root"]))
    relative = Path(str(paths.get("target_netcdf_relative_path", "0.Target_variable/MODIS_BA_nc_005_Aus.nc")))
    return relative if relative.is_absolute() else root / relative


def shared_target_root(config: PipelineConfig | None = None) -> Path:
    pipeline_config = _cfg(config)
    return resolve_output_root(pipeline_config) / str(pipeline_config.global_config["paths"]["shared_target_root"])


def fireseason_cube_path(config: PipelineConfig | None = None) -> Path:
    return shared_target_root(config) / "burned_fireseason_cube_2005_2022_bool.npy"


def aso_cube_path(config: PipelineConfig | None = None) -> Path:
    return shared_target_root(config) / "burned_aso_cube_2005_2022_bool.npy"


def _decode_band(value: Any) -> str | None:
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = str(value)
    text = text.strip()
    if len(text) >= 7 and text[4] in {"-", "_"}:
        return text[:7].replace("_", "-")
    return None


def read_target_calendar(config: PipelineConfig | None = None) -> pd.DataFrame:
    path = get_target_netcdf_path(config)
    if not path.exists():
        raise FileNotFoundError(f"Target NetCDF missing: {path}")
    rows = []
    with h5py.File(path, "r") as ds:
        if "band" not in ds:
            raise ValueError(f"Target NetCDF has no band coordinate: {path}")
        bands = ds["band"][:]
        for band_index, value in enumerate(bands):
            yyyymm = _decode_band(value)
            if not yyyymm:
                continue
            year, month = yyyymm.split("-")
            rows.append(
                {
                    "band_index": int(band_index),
                    "yyyymm": yyyymm,
                    "calendar_year": int(year),
                    "calendar_month": int(month),
                }
            )
    return pd.DataFrame(rows)


def season_year_month_to_calendar_year_month(season_year: int, month_spec: MonthSpec) -> tuple[int, int]:
    target = season_year_to_target_date(int(season_year), month_spec)
    return target.year, target.month


def fireseason_month_index(month_number: int) -> int:
    month = int(month_number)
    if month not in FIRESEASON_MONTH_ORDER:
        raise KeyError(f"Month {month} is not in fire-season order")
    return FIRESEASON_MONTH_ORDER.index(month)


def aso_month_index(month_number: int) -> int:
    month = int(month_number)
    if month not in ASO_MONTH_ORDER:
        raise KeyError(f"Month {month} is not an ASO month")
    return ASO_MONTH_ORDER.index(month)


def _target_calendar_lookup(target_calendar: pd.DataFrame) -> dict[str, int]:
    return {str(row.yyyymm): int(row.band_index) for row in target_calendar.itertuples(index=False)}


def build_fireseason_calendar(config: PipelineConfig | None = None) -> pd.DataFrame:
    pipeline_config = _cfg(config)
    target_calendar = read_target_calendar(pipeline_config)
    lookup = _target_calendar_lookup(target_calendar)
    rows = []
    for season_year in range(2005, 2023):
        for month in FIRESEASON_MONTH_ORDER:
            month_spec = pipeline_config.get_month_spec(month)
            cal_year, cal_month = season_year_month_to_calendar_year_month(season_year, month_spec)
            yyyymm = f"{cal_year:04d}-{cal_month:02d}"
            rows.append(
                {
                    "season_year": season_year,
                    "fireseason_month_index": fireseason_month_index(month),
                    "target_month": month,
                    "target_month_name": month_spec.month_name,
                    "calendar_year": cal_year,
                    "calendar_month": cal_month,
                    "yyyymm": yyyymm,
                    "band_index": lookup.get(yyyymm),
                    "band_exists": yyyymm in lookup,
                }
            )
    return pd.DataFrame(rows)


def build_aso_calendar(config: PipelineConfig | None = None) -> pd.DataFrame:
    target_calendar = read_target_calendar(config)
    lookup = _target_calendar_lookup(target_calendar)
    rows = []
    for season_year in range(2005, 2023):
        for month in ASO_MONTH_ORDER:
            yyyymm = f"{season_year:04d}-{month:02d}"
            rows.append(
                {
                    "season_year": season_year,
                    "aso_month_index": aso_month_index(month),
                    "target_month": month,
                    "calendar_year": season_year,
                    "calendar_month": month,
                    "yyyymm": yyyymm,
                    "band_index": lookup.get(yyyymm),
                    "band_exists": yyyymm in lookup,
                }
            )
    return pd.DataFrame(rows)


def validate_target_calendar_coverage(config: PipelineConfig | None = None) -> dict[str, Any]:
    pipeline_config = _cfg(config)
    path = get_target_netcdf_path(pipeline_config)
    errors: list[str] = []
    metadata: dict[str, Any] = {"target_path": str(path), "target_exists": path.exists()}
    if not path.exists():
        errors.append(f"Target NetCDF missing: {path}")
        return {"ok": False, "errors": errors, **metadata}

    expected_shape = tuple(int(x) for x in pipeline_config.global_config["grid"]["raw_grid_shape"])
    with h5py.File(path, "r") as ds:
        if TARGET_VARIABLE not in ds:
            errors.append(f"Variable {TARGET_VARIABLE!r} missing")
            target_shape = None
            dtype = None
        else:
            var = ds[TARGET_VARIABLE]
            target_shape = tuple(int(x) for x in var.shape)
            dtype = str(var.dtype)
            if len(target_shape) != 3:
                errors.append(f"Target variable must be 3D, got {target_shape}")
            elif tuple(target_shape[-2:]) != expected_shape:
                errors.append(f"Target raw grid shape mismatch: {target_shape[-2:]} vs {expected_shape}")
    metadata.update({"target_variable": TARGET_VARIABLE, "target_shape": target_shape, "target_dtype": dtype})

    calendar = read_target_calendar(pipeline_config)
    fireseason = build_fireseason_calendar(pipeline_config)
    aso = build_aso_calendar(pipeline_config)
    missing_fireseason = fireseason.loc[~fireseason["band_exists"], "yyyymm"].tolist()
    missing_aso = aso.loc[~aso["band_exists"], "yyyymm"].tolist()
    if missing_fireseason:
        errors.append(f"Missing fire-season target bands: {missing_fireseason[:20]}")
    if missing_aso:
        errors.append(f"Missing ASO target bands: {missing_aso[:20]}")

    metadata.update(
        {
            "calendar_count": int(len(calendar)),
            "calendar_first": str(calendar["yyyymm"].iloc[0]) if len(calendar) else None,
            "calendar_last": str(calendar["yyyymm"].iloc[-1]) if len(calendar) else None,
            "fireseason_rows": int(len(fireseason)),
            "fireseason_missing_count": int(len(missing_fireseason)),
            "aso_rows": int(len(aso)),
            "aso_missing_count": int(len(missing_aso)),
            "required_fireseason_first": "2005-08",
            "required_fireseason_last": "2023-07",
            "required_aso_first": "2005-08",
            "required_aso_last": "2022-10",
        }
    )
    return {"ok": not errors, "errors": errors, **metadata}


def _target_years() -> range:
    return range(2005, 2023)


def _cube_shape(month_count: int, config: PipelineConfig | None = None) -> tuple[int, int, int]:
    pipeline_config = _cfg(config)
    raw_shape = tuple(int(x) for x in pipeline_config.global_config["grid"]["raw_grid_shape"])
    return (18, month_count, raw_shape[0] * raw_shape[1])


def _build_cube(
    calendar_df: pd.DataFrame,
    path: Path,
    month_count: int,
    config: PipelineConfig,
    force: bool,
    execute: bool,
) -> dict[str, Any]:
    if not execute:
        return {"execute": False, "would_write": str(path), "shape": _cube_shape(month_count, config), "dtype": "bool"}
    if path.exists() and not force:
        return {"execute": True, "reused": True, "path": str(path)}

    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    ensure_dir(path.parent)
    building = Path(str(path) + ".building")
    if building.exists():
        building.unlink()
    target_path = get_target_netcdf_path(config)
    shape = _cube_shape(month_count, config)
    cube = np.lib.format.open_memmap(building, mode="w+", dtype=np.bool_, shape=shape)
    counts = []
    with h5py.File(target_path, "r") as ds:
        var = ds[TARGET_VARIABLE]
        for row in calendar_df.itertuples(index=False):
            year_idx = int(row.season_year) - 2005
            month_idx = int(getattr(row, "fireseason_month_index", getattr(row, "aso_month_index", 0)))
            band = np.asarray(var[int(row.band_index), :, :], dtype=np.bool_)
            flat = band.reshape(-1)
            cube[year_idx, month_idx, :] = flat
            counts.append(
                {
                    "season_year": int(row.season_year),
                    "month_index": month_idx,
                    "target_month": int(row.target_month),
                    "yyyymm": row.yyyymm,
                    "positive_raw_cells": int(flat.sum(dtype=np.uint64)),
                }
            )
    del cube
    os.replace(building, path)
    return {"execute": True, "reused": False, "path": str(path), "counts": counts}


def build_fireseason_cube(
    config: PipelineConfig | None = None,
    force: bool = False,
    execute: bool = False,
    workers: int | None = None,
) -> dict[str, Any]:
    pipeline_config = _cfg(config)
    calendar = build_fireseason_calendar(pipeline_config)
    path = fireseason_cube_path(pipeline_config)
    result = _build_cube(calendar, path, 12, pipeline_config, force=force, execute=execute)
    if execute and result.get("counts") is not None:
        root = shared_target_root(pipeline_config)
        atomic_write_csv(pd.DataFrame(result["counts"]), root / "fireseason_monthly_counts_2005_2022.csv")
        atomic_write_csv(read_target_calendar(pipeline_config), root / "raw_target_band_calendar_used.csv")
        atomic_write_csv(calendar, root / "fireseason_selected_band_calendar_2005_2022.csv")
        atomic_write_json(
            root / "target_cube_manifest.json",
            {
                "stage": "fireseason_cube",
                "created_at_utc": timestamp_utc(),
                "path": str(path),
                "shape": list(_cube_shape(12, pipeline_config)),
                "dtype": "bool",
                "month_order": FIRESEASON_MONTH_ORDER,
                "workers_requested": workers,
            },
        )
    return result


def build_aso_cube(
    config: PipelineConfig | None = None,
    force: bool = False,
    execute: bool = False,
    workers: int | None = None,
) -> dict[str, Any]:
    pipeline_config = _cfg(config)
    calendar = build_aso_calendar(pipeline_config)
    path = aso_cube_path(pipeline_config)
    result = _build_cube(calendar, path, 3, pipeline_config, force=force, execute=execute)
    if execute and result.get("counts") is not None:
        root = shared_target_root(pipeline_config)
        atomic_write_csv(calendar, root / "aso_selected_band_calendar_2005_2022.csv")
        atomic_write_json(
            root / "aso_cube_manifest.json",
            {
                "stage": "aso_cube",
                "created_at_utc": timestamp_utc(),
                "path": str(path),
                "shape": list(_cube_shape(3, pipeline_config)),
                "dtype": "bool",
                "month_order": ASO_MONTH_ORDER,
                "workers_requested": workers,
            },
        )
    return result


def _validate_cube_metadata(path: Path, expected_shape: tuple[int, int, int], require_exists: bool) -> dict[str, Any]:
    if not path.exists():
        return {
            "path": str(path),
            "exists": False,
            "ok": not require_exists,
            "warnings": ["missing"] if not require_exists else [],
            "errors": ["missing"] if require_exists else [],
        }
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    errors = []
    if tuple(arr.shape) != expected_shape:
        errors.append(f"shape {tuple(arr.shape)} != {expected_shape}")
    if arr.dtype != np.bool_:
        errors.append(f"dtype {arr.dtype} != bool")
    return {"path": str(path), "exists": True, "ok": not errors, "shape": tuple(arr.shape), "dtype": str(arr.dtype), "errors": errors}


def validate_fireseason_cube_metadata(
    path: str | Path | None = None,
    config: PipelineConfig | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    pipeline_config = _cfg(config)
    target = Path(path) if path is not None else fireseason_cube_path(pipeline_config)
    return _validate_cube_metadata(target, _cube_shape(12, pipeline_config), require_exists)


def validate_aso_cube_metadata(
    path: str | Path | None = None,
    config: PipelineConfig | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    pipeline_config = _cfg(config)
    target = Path(path) if path is not None else aso_cube_path(pipeline_config)
    return _validate_cube_metadata(target, _cube_shape(3, pipeline_config), require_exists)


def load_fireseason_cube(path: str | Path, mmap_mode: str = "r") -> np.ndarray:
    return np.load(path, mmap_mode=mmap_mode, allow_pickle=False)


def load_aso_cube(path: str | Path, mmap_mode: str = "r") -> np.ndarray:
    return np.load(path, mmap_mode=mmap_mode, allow_pickle=False)
