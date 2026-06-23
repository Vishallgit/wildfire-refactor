from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import h5py
except Exception:  # pragma: no cover
    h5py = None

from wildfire_pipeline.candidate_universe import (
    load_candidate_index,
    load_candidate_rows_cols,
    load_prior_counts,
    season_year_dir as candidate_year_dir,
    shared_candidate_universe_root,
    validate_universe_year_bundle,
)
from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.feature_engineering import (
    compute_schema_hash,
    expected_static_history_feature_names,
    expected_static_netcdf_feature_names,
    validate_static_history_feature_names,
)
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir, load_json
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.path_resolver import resolve_output_root
from wildfire_pipeline.static_catalog import STATIC_SOURCES, build_static_source_catalog, validate_static_source_catalog
from wildfire_pipeline.target_cube import get_target_netcdf_path


def static_history_root(config: PipelineConfig | None = None) -> Path:
    cfg = config or load_pipeline_config()
    root_name = str(cfg.global_config["paths"].get("shared_static_history_root", "raw_cell_static_history_fireseason_v1"))
    return resolve_output_root(cfg) / root_name


def static_history_audit_root(config: PipelineConfig | None = None) -> Path:
    return static_history_root(config) / "audits"


def static_history_schema_path(config: PipelineConfig | None = None) -> Path:
    return static_history_root(config) / "feature_schema_static_history.json"


def static_history_year_dir(config: PipelineConfig | None, season_year: int) -> Path:
    return static_history_root(config) / f"season_year_{int(season_year)}"


def static_history_matrix_path(config: PipelineConfig | None, season_year: int) -> Path:
    return static_history_year_dir(config, season_year) / "x_static_history_float32.npy"


def _season_years(config: PipelineConfig, season_years: list[int] | tuple[int, ...] | range | None = None) -> list[int]:
    if season_years is None:
        start, end = config.global_config["years"]["build_years"]
        return list(range(int(start), int(end) + 1))
    years = [int(y) for y in season_years]
    if len(years) == 2 and years[0] < years[1] and max(years) - min(years) > 1:
        return list(range(years[0], years[1] + 1))
    return years


def _raw_shape(config: PipelineConfig) -> tuple[int, int]:
    return tuple(int(x) for x in config.global_config["grid"]["raw_grid_shape"])


def _require_h5py() -> None:
    if h5py is None:
        raise RuntimeError("h5py is required for static feature reads")


def _extract_attr(dataset: Any, name: str, default: float | None = None) -> float | None:
    if name not in dataset.attrs:
        return default
    try:
        return float(np.asarray(dataset.attrs[name]).reshape(-1)[0])
    except Exception:
        return default


def _fill_values(dataset: Any) -> list[float]:
    out: list[float] = []
    for name in ["_FillValue", "missing_value"]:
        if name not in dataset.attrs:
            continue
        try:
            for value in np.asarray(dataset.attrs[name]).reshape(-1):
                out.append(float(value))
        except Exception:
            pass
    return out


def _apply_scale_fill(arr: np.ndarray, dataset: Any) -> np.ndarray:
    data = np.asarray(arr)
    out = data.astype(np.float32, copy=False)
    if out is data and out.dtype != np.float32:
        out = data.astype(np.float32)
    if not out.flags.writeable:
        out = out.copy()
    for fill in _fill_values(dataset):
        try:
            if np.isnan(fill):
                out[~np.isfinite(out)] = np.nan
            else:
                out[data == np.asarray(fill, dtype=data.dtype)] = np.nan
        except Exception:
            pass
    scale = _extract_attr(dataset, "scale_factor", 1.0)
    offset = _extract_attr(dataset, "add_offset", 0.0)
    if scale not in {None, 1.0}:
        out *= np.float32(scale)
    if offset not in {None, 0.0}:
        out += np.float32(offset)
    out[~np.isfinite(out)] = np.nan
    return out


def _read_raw_lat_lon(config: PipelineConfig) -> tuple[np.ndarray, np.ndarray]:
    _require_h5py()
    path = get_target_netcdf_path(config)
    with h5py.File(path, "r") as f:
        lat = np.asarray(f["lat"][:], dtype=np.float32)
        lon = np.asarray(f["lon"][:], dtype=np.float32)
    expected_h, expected_w = _raw_shape(config)
    if lat.shape != (expected_h,) or lon.shape != (expected_w,):
        raise ValueError(f"Unexpected lat/lon shapes from {path}: {lat.shape}, {lon.shape}")
    return lat, lon


def _static_source_rows(config: PipelineConfig) -> list[dict[str, Any]]:
    expected_names = expected_static_netcdf_feature_names()
    rows = []
    for i, (catalog_name, relative_file, variable, categorical) in enumerate(STATIC_SOURCES):
        rows.append(
            {
                "catalog_feature_name": catalog_name,
                "feature_name": expected_names[i],
                "relative_file": relative_file,
                "path": str(Path(config.global_config["paths"]["raw_data_root"]) / relative_file),
                "variable": variable,
                "categorical": bool(categorical),
            }
        )
    return rows


def read_static_values_for_candidates(static_grid: np.ndarray, candidate_idx: np.ndarray) -> np.ndarray:
    flat = np.asarray(static_grid).reshape(-1)
    return flat[np.asarray(candidate_idx, dtype=np.intp)].astype(np.float32, copy=False)


def _read_static_grid(path: Path, variable: str, categorical: bool, config: PipelineConfig) -> np.ndarray:
    _require_h5py()
    expected_h, expected_w = _raw_shape(config)
    with h5py.File(path, "r") as f:
        if variable not in f:
            raise KeyError(f"{variable!r} not found in {path}")
        dataset = f[variable]
        arr = _apply_scale_fill(dataset[:], dataset)
    arr = np.squeeze(arr)
    if arr.shape == (expected_h, expected_w):
        pass
    elif arr.shape == (expected_w, expected_h):
        arr = arr.T
    else:
        raise ValueError(f"Static feature {path} variable={variable} shape={arr.shape}; expected {(expected_h, expected_w)}")
    if categorical:
        arr = np.where(np.isfinite(arr), np.rint(arr), -1).astype(np.float32, copy=False)
    return arr.astype(np.float32, copy=False)


def load_static_grids(config: PipelineConfig | None = None) -> list[dict[str, Any]]:
    cfg = config or load_pipeline_config()
    rows = _static_source_rows(cfg)
    out = []
    for row in rows:
        grid = _read_static_grid(Path(row["path"]), str(row["variable"]), bool(row["categorical"]), cfg)
        out.append({**row, "grid": grid, "dtype": str(grid.dtype), "shape": grid.shape})
    return out


def compute_base_history_features(
    config: PipelineConfig,
    season_year: int,
    candidate_idx: np.ndarray,
    candidate_row: np.ndarray,
    candidate_col: np.ndarray,
    prior_counts: dict[str, np.ndarray],
) -> np.ndarray:
    lat, lon = _read_raw_lat_lon(config)
    n_rows = int(np.asarray(candidate_idx).shape[0])
    raw_h, raw_w = _raw_shape(config)
    out = np.empty((n_rows, 21), dtype=np.float32)
    row_i = np.asarray(candidate_row, dtype=np.intp)
    col_i = np.asarray(candidate_col, dtype=np.intp)
    n_history_years = int(season_year) - 2005
    prior_arrays = [
        np.asarray(prior_counts["prior_aso_count"], dtype=np.float32),
        np.asarray(prior_counts["prior_aug_count"], dtype=np.float32),
        np.asarray(prior_counts["prior_sep_count"], dtype=np.float32),
        np.asarray(prior_counts["prior_oct_count"], dtype=np.float32),
        np.asarray(prior_counts["prior_aug_or_oct_count"], dtype=np.float32),
    ]
    col = 0
    out[:, col] = lat[row_i]
    col += 1
    out[:, col] = lon[col_i]
    col += 1
    out[:, col] = row_i.astype(np.float32) / np.float32(max(raw_h - 1, 1))
    col += 1
    out[:, col] = col_i.astype(np.float32) / np.float32(max(raw_w - 1, 1))
    col += 1
    out[:, col] = np.float32(season_year)
    col += 1
    out[:, col] = np.float32(n_history_years)
    col += 1
    for arr in prior_arrays:
        out[:, col] = arr
        col += 1
    for arr in prior_arrays:
        out[:, col] = np.log1p(arr).astype(np.float32)
        col += 1
    out[:, col] = prior_arrays[0] / np.float32(max(3 * n_history_years, 1))
    col += 1
    out[:, col] = prior_arrays[1] / np.float32(max(n_history_years, 1))
    col += 1
    out[:, col] = prior_arrays[2] / np.float32(max(n_history_years, 1))
    col += 1
    out[:, col] = prior_arrays[3] / np.float32(max(n_history_years, 1))
    col += 1
    out[:, col] = prior_arrays[4] / np.float32(max(2 * n_history_years, 1))
    col += 1
    if col != 21:
        raise RuntimeError(f"Internal base/history column mismatch: wrote {col}")
    if not np.isfinite(out).all():
        raise ValueError(f"Base/history features contain NaN or inf for season_year={season_year}")
    return out


def build_static_history_matrix(
    config: PipelineConfig,
    season_year: int,
    candidate_idx: np.ndarray,
    candidate_row: np.ndarray,
    candidate_col: np.ndarray,
    prior_counts: dict[str, np.ndarray],
    static_grids: list[dict[str, Any]],
    out_path: Path,
) -> dict[str, Any]:
    feature_names = expected_static_history_feature_names()
    ensure_dir(out_path.parent)
    build_path = out_path.with_name(out_path.name + ".building")
    if build_path.exists():
        build_path.unlink()
    n_rows = int(np.asarray(candidate_idx).shape[0])
    matrix = np.lib.format.open_memmap(build_path, mode="w+", dtype=np.float32, shape=(n_rows, len(feature_names)))
    base = compute_base_history_features(config, season_year, candidate_idx, candidate_row, candidate_col, prior_counts)
    matrix[:, : base.shape[1]] = base
    candidate_idx_intp = np.asarray(candidate_idx, dtype=np.intp)
    col = base.shape[1]
    for row in static_grids:
        matrix[:, col] = read_static_values_for_candidates(row["grid"], candidate_idx_intp)
        col += 1
    if col != len(feature_names):
        raise RuntimeError(f"Feature column mismatch for season_year={season_year}: wrote {col}, expected {len(feature_names)}")
    matrix.flush()
    del matrix
    os.replace(build_path, out_path)
    return {"path": str(out_path), "n_rows": n_rows, "n_features": len(feature_names), "dtype": "float32"}


def write_static_history_schema(config: PipelineConfig | None = None, feature_names: list[str] | None = None) -> Path:
    cfg = config or load_pipeline_config()
    names = feature_names or expected_static_history_feature_names()
    validation = validate_static_history_feature_names(names)
    schema = {
        "created_at_utc": timestamp_utc(),
        "feature_names": names,
        "n_features": len(names),
        "base_feature_names": names[:21],
        "static_feature_names": names[21:],
        "categorical_feature_names": [
            row["feature_name"] for row in _static_source_rows(cfg) if bool(row["categorical"])
        ],
        "categorical_feature_handling": "finite values are rounded to numeric category IDs; missing values become -1; matrix dtype remains float32",
        "schema_hash": compute_schema_hash(names),
        "validation": validation,
    }
    return atomic_write_json(static_history_schema_path(cfg), schema)


def load_static_history_schema(config: PipelineConfig | None = None) -> dict[str, Any]:
    return load_json(static_history_schema_path(config))


def build_static_history_for_year(
    config: PipelineConfig | None,
    season_year: int,
    static_grids: list[dict[str, Any]] | None = None,
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    out_path = static_history_matrix_path(cfg, year)
    candidate_validation = validate_universe_year_bundle(year, cfg, require_exists=execute)
    if not execute:
        return {
            "season_year": year,
            "execute": False,
            "candidate_universe": candidate_validation,
            "would_write": str(out_path),
            "n_static_history_features": 37,
        }
    if not candidate_validation["ok"] or not candidate_validation["exists"]:
        raise FileNotFoundError(f"Stage 3 candidate universe is required before static/history execute: {candidate_year_dir(year, cfg)}")
    if out_path.exists() and not force:
        meta = validate_static_history_year(cfg, year, require_exists=True)
        if meta["ok"]:
            return {"season_year": year, "status": "reused_complete", **meta}
    candidate_idx = load_candidate_index(year, cfg)
    candidate_row, candidate_col = load_candidate_rows_cols(year, cfg)
    prior_counts = load_prior_counts(year, cfg)
    grids = static_grids if static_grids is not None else load_static_grids(cfg)
    result = build_static_history_matrix(cfg, year, candidate_idx, candidate_row, candidate_col, prior_counts, grids, out_path)
    manifest = {
        "created_at_utc": timestamp_utc(),
        "season_year": year,
        "n_candidate_raw_cells": result["n_rows"],
        "n_static_history_features": result["n_features"],
        "x_static_history_path": str(out_path),
        "candidate_universe_year_dir": str(candidate_year_dir(year, cfg)),
        "feature_schema_hash": compute_schema_hash(expected_static_history_feature_names()),
        "force_rebuild": bool(force),
        "code_stage": "stage4_static_history",
    }
    atomic_write_json(static_history_year_dir(cfg, year) / "static_history_manifest.json", manifest)
    return {"season_year": year, "status": "built", **result}


def build_static_history_store(
    config: PipelineConfig | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    force: bool = False,
    execute: bool = False,
    workers: int | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    root = static_history_root(cfg)
    catalog = build_static_source_catalog(cfg)
    catalog_validation = validate_static_source_catalog(catalog, cfg)
    feature_names = expected_static_history_feature_names()
    feature_validation = validate_static_history_feature_names(feature_names)
    if not execute:
        return {
            "execute": False,
            "root": str(root),
            "season_years": years,
            "n_static_history_features": len(feature_names),
            "schema_validation": feature_validation,
            "static_source_catalog": catalog_validation,
            "candidate_universe_root": str(shared_candidate_universe_root(cfg)),
        }
    if not catalog_validation["ok"]:
        raise RuntimeError(f"Static source catalog validation failed: {catalog_validation}")
    ensure_dir(root)
    ensure_dir(static_history_audit_root(cfg))
    write_static_history_schema(cfg, feature_names)
    catalog_used = catalog.copy()
    catalog_used["legacy_stage4_feature_name"] = expected_static_netcdf_feature_names()
    atomic_write_csv(catalog_used, root / "static_source_catalog_used.csv")
    static_grids = load_static_grids(cfg)
    rows = []
    for year in years:
        rows.append(build_static_history_for_year(cfg, int(year), static_grids=static_grids, force=force, execute=True))
    validation = validate_static_history_store(cfg, years, require_exists=True)
    atomic_write_csv(pd.DataFrame(validation["year_rows"]), static_history_audit_root(cfg) / "static_history_feature_store_validation.csv")
    manifest = {
        "created_at_utc": timestamp_utc(),
        "root": str(root),
        "season_years": years,
        "n_static_history_features": len(feature_names),
        "feature_schema_hash": compute_schema_hash(feature_names),
        "candidate_universe_root": str(shared_candidate_universe_root(cfg)),
        "workers_requested": workers,
        "force_rebuild": bool(force),
        "code_stage": "stage4_static_history",
    }
    atomic_write_json(root / "manifest.json", manifest)
    return {"execute": True, "root": str(root), "year_rows": rows, "validation": validation}


def validate_static_history_year(
    config: PipelineConfig | None,
    season_year: int,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    path = static_history_matrix_path(cfg, year)
    candidate = validate_universe_year_bundle(year, cfg, require_exists=False)
    expected_rows = candidate.get("candidate_count")
    errors: list[str] = []
    warnings_: list[str] = []
    if not path.exists():
        msg = "missing"
        if require_exists:
            errors.append(msg)
        else:
            warnings_.append(msg)
        return {
            "season_year": year,
            "path": str(path),
            "exists": False,
            "ok": not errors,
            "expected_rows": expected_rows,
            "expected_features": 37,
            "errors": errors,
            "warnings": warnings_,
        }
    try:
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        if x.dtype != np.float32:
            errors.append(f"dtype is {x.dtype}, expected float32")
        if x.ndim != 2 or x.shape[1] != 37:
            errors.append(f"shape is {x.shape}, expected (*, 37)")
        if expected_rows is not None and x.shape[0] != int(expected_rows):
            errors.append(f"row count is {x.shape[0]}, expected {expected_rows}")
        shape = tuple(int(v) for v in x.shape)
        dtype = str(x.dtype)
    except Exception as exc:
        errors.append(f"load_error={exc!r}")
        shape = None
        dtype = None
    return {
        "season_year": year,
        "path": str(path),
        "exists": True,
        "ok": not errors,
        "shape": shape,
        "dtype": dtype,
        "expected_rows": expected_rows,
        "expected_features": 37,
        "errors": errors,
        "warnings": warnings_,
    }


def validate_static_history_store(
    config: PipelineConfig | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    feature_names = expected_static_history_feature_names()
    schema_validation = validate_static_history_feature_names(feature_names)
    catalog = build_static_source_catalog(cfg)
    catalog_validation = validate_static_source_catalog(catalog, cfg)
    year_rows = [validate_static_history_year(cfg, year, require_exists=require_exists) for year in years]
    errors = []
    warnings_ = []
    if not schema_validation["ok"]:
        errors.extend(schema_validation["errors"])
    if not catalog_validation["ok"]:
        errors.append(f"static source catalog validation failed: {catalog_validation}")
    for row in year_rows:
        errors.extend(row.get("errors", []))
        warnings_.extend([f"season_year={row['season_year']}: {w}" for w in row.get("warnings", [])])
    return {
        "root": str(static_history_root(cfg)),
        "exists": static_history_root(cfg).exists(),
        "ok": not errors,
        "require_exists": require_exists,
        "n_static_history_features": len(feature_names),
        "slope_feature_present": "Slope_nc_Aus_005_slope" in feature_names,
        "schema_validation": schema_validation,
        "static_source_catalog_validation": catalog_validation,
        "year_rows": year_rows,
        "errors": errors,
        "warnings": warnings_,
    }

