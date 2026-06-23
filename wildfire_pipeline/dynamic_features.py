from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import re
import time
from datetime import datetime, timedelta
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
    season_year_dir as candidate_year_dir,
    shared_candidate_universe_root,
    validate_universe_year_bundle,
)
from wildfire_pipeline.config import MonthSpec, PipelineConfig, load_pipeline_config
from wildfire_pipeline.dynamic_catalog import (
    DYNAMIC_SOURCES,
    build_dynamic_source_catalog,
    check_dynamic_calendar_coverage,
    validate_dynamic_source_catalog,
)
from wildfire_pipeline.feature_engineering import (
    build_dynamic_source_features as compute_dynamic_source_features,
    compute_schema_hash,
    expected_dynamic_defs,
    expected_dynamic_feature_names,
    months_for_template,
    required_months_for_dynamic_defs,
    sanitize_feature_name,
    validate_dynamic_feature_names,
)
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir, load_json
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.path_resolver import resolve_output_root
from wildfire_pipeline.target_calendar import season_year_to_anchor_date, season_year_to_target_date


_DYNAMIC_SOURCE_INFO_CACHE: dict[tuple[str, str, tuple[int, int]], dict[str, Any]] = {}


def dynamic_anchor_root(config: PipelineConfig | None = None) -> Path:
    cfg = config or load_pipeline_config()
    root_name = str(cfg.global_config["paths"].get("shared_dynamic_anchor_root", "raw_cell_dynamic_anchor_fireseason_v1"))
    return resolve_output_root(cfg) / root_name


def dynamic_anchor_feature_store_root(config: PipelineConfig | None = None) -> Path:
    return dynamic_anchor_root(config) / "feature_store"


def dynamic_anchor_audit_root(config: PipelineConfig | None = None) -> Path:
    return dynamic_anchor_root(config) / "audits"


def dynamic_feature_schema_path(config: PipelineConfig | None = None) -> Path:
    return dynamic_anchor_root(config) / "dynamic_feature_schema.json"


def dynamic_anchor_dir(config: PipelineConfig | None, season_year: int, anchor_month: int) -> Path:
    return (
        dynamic_anchor_feature_store_root(config)
        / f"season_year_{int(season_year)}"
        / f"anchor_month_{int(anchor_month):02d}"
    )


def dynamic_anchor_matrix_path(config: PipelineConfig | None, season_year: int, anchor_month: int) -> Path:
    return dynamic_anchor_dir(config, season_year, anchor_month) / "x_dynamic_anchor_float32.npy"


def dynamic_anchor_manifest_path(config: PipelineConfig | None, season_year: int, anchor_month: int) -> Path:
    return dynamic_anchor_dir(config, season_year, anchor_month) / "dynamic_anchor_manifest.json"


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
        raise RuntimeError("h5py is required for dynamic feature reads")


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "item"):
        try:
            return _decode(value.item())
        except Exception:
            pass
    return str(value)


def _parse_yyyymm(value: Any) -> str | None:
    text = _decode(value)
    match = re.search(r"(19\d{2}|20\d{2})\D*(0?[1-9]|1[0-2])", text)
    if match:
        return f"{int(match.group(1)):04d}-{int(match.group(2)):02d}"
    digits = re.sub(r"\D", "", text)
    if len(digits) >= 6:
        year = int(digits[:4])
        month = int(digits[4:6])
        if 1900 <= year <= 2100 and 1 <= month <= 12:
            return f"{year:04d}-{month:02d}"
    return None


def _calendar_from_file(handle: Any, n_time: int) -> tuple[list[str], str]:
    for coord in ["time", "band", "month", "date"]:
        if coord not in handle:
            continue
        coord_var = handle[coord]
        values = coord_var[:]
        months = [_parse_yyyymm(v) for v in values]
        months = [m for m in months if m is not None]
        if len(months) == n_time:
            return months, f"parsed_{coord}"
        units = _decode(coord_var.attrs.get("units", ""))
        match = re.search(r"days since (\d{4})-(\d{2})-(\d{2})", units)
        if match:
            origin = datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
            try:
                months = []
                for value in np.asarray(values, dtype=float):
                    dt = origin + timedelta(days=float(value))
                    months.append(f"{dt.year:04d}-{dt.month:02d}")
                if len(months) == n_time:
                    return months, f"netcdf_units:{units}"
            except Exception:
                pass
    if n_time == 281:
        months = []
        year, month = 2000, 11
        for _ in range(n_time):
            months.append(f"{year:04d}-{month:02d}")
            month += 1
            if month == 13:
                month = 1
                year += 1
        return months, "manual_2000_11_for_281_month_cube"
    raise ValueError("Could not decode dynamic calendar")


def _dynamic_source_records(config: PipelineConfig) -> list[dict[str, Any]]:
    root = Path(str(config.global_config["paths"]["raw_data_root"]))
    rows = []
    for source_name, relative_file, variable, generated, family in DYNAMIC_SOURCES:
        rows.append(
            {
                "source_name": sanitize_feature_name(source_name),
                "relative_file": relative_file,
                "path": str(root / relative_file),
                "variable": variable,
                "expected_generated_features": int(generated),
                "family": family,
            }
        )
    return rows


def _inspect_dynamic_source(path: Path, variable: str, config: PipelineConfig) -> dict[str, Any]:
    key = (str(path), str(variable), _raw_shape(config))
    cached = _DYNAMIC_SOURCE_INFO_CACHE.get(key)
    if cached is not None:
        return cached
    _require_h5py()
    raw_h, raw_w = _raw_shape(config)
    with h5py.File(path, "r") as f:
        if variable not in f:
            raise KeyError(f"{variable!r} not found in {path}")
        dataset = f[variable]
        shape = tuple(int(x) for x in dataset.shape)
        lat_axes = [i for i, value in enumerate(shape) if value == raw_h]
        lon_axes = [i for i, value in enumerate(shape) if value == raw_w]
        if not lat_axes or not lon_axes or len(shape) < 3:
            raise ValueError(f"Dynamic source {path} has incompatible shape {shape}")
        lat_axis = int(lat_axes[0])
        lon_axis = int(lon_axes[0])
        time_axes = [i for i in range(len(shape)) if i not in {lat_axis, lon_axis} and shape[i] > 1]
        if not time_axes:
            raise ValueError(f"Dynamic source {path} has no time axis in shape {shape}")
        time_axis = int(time_axes[0])
        calendar, method = _calendar_from_file(f, shape[time_axis])
        attrs = {str(k): dataset.attrs[k] for k in dataset.attrs.keys()}
    out = {
        "path": str(path),
        "variable": variable,
        "shape": shape,
        "time_axis": time_axis,
        "lat_axis": lat_axis,
        "lon_axis": lon_axis,
        "calendar": calendar,
        "calendar_method": method,
        "attrs": attrs,
    }
    _DYNAMIC_SOURCE_INFO_CACHE[key] = out
    return out


def _fill_values(attrs: dict[str, Any]) -> list[float]:
    out: list[float] = []
    for name in ["_FillValue", "missing_value"]:
        if name not in attrs:
            continue
        try:
            for value in np.asarray(attrs[name]).reshape(-1):
                out.append(float(value))
        except Exception:
            pass
    return out


def _attr_float(attrs: dict[str, Any], name: str, default: float) -> float:
    if name not in attrs:
        return float(default)
    try:
        return float(np.asarray(attrs[name]).reshape(-1)[0])
    except Exception:
        return float(default)


def _apply_dynamic_scale_fill(raw: np.ndarray, source_info: dict[str, Any]) -> np.ndarray:
    data = np.asarray(raw)
    out = data.astype(np.float32, copy=False)
    if out is data and out.dtype != np.float32:
        out = data.astype(np.float32)
    if not out.flags.writeable:
        out = out.copy()
    attrs = source_info.get("attrs", {})
    for fill in _fill_values(attrs):
        try:
            if np.isnan(fill):
                out[~np.isfinite(out)] = np.nan
            else:
                out[data == np.asarray(fill, dtype=data.dtype)] = np.nan
        except Exception:
            pass
    scale = _attr_float(attrs, "scale_factor", 1.0)
    offset = _attr_float(attrs, "add_offset", 0.0)
    if scale != 1.0:
        out *= np.float32(scale)
    if offset != 0.0:
        out += np.float32(offset)
    out[~np.isfinite(out)] = np.nan
    return out


def _orient_time_lat_lon(arr: np.ndarray, source_info: dict[str, Any], n_t: int, config: PipelineConfig) -> np.ndarray:
    raw_h, raw_w = _raw_shape(config)
    arr = np.asarray(arr)
    arr_s = np.squeeze(arr)
    if n_t == 1 and arr_s.ndim == 2:
        if arr_s.shape == (raw_h, raw_w):
            return arr_s.reshape(1, raw_h, raw_w)
        if arr_s.shape == (raw_w, raw_h):
            return arr_s.T.reshape(1, raw_h, raw_w)
    if arr_s.ndim != 3:
        raise ValueError(f"Could not normalize dynamic block shape {arr.shape}")
    if arr_s.shape[0] != n_t:
        axes = [i for i, value in enumerate(arr_s.shape) if value == n_t]
        if not axes:
            raise ValueError(f"No time axis of length {n_t} in shape {arr_s.shape}")
        arr_s = np.moveaxis(arr_s, axes[0], 0)
    if arr_s.shape == (n_t, raw_h, raw_w):
        return arr_s
    if arr_s.shape == (n_t, raw_w, raw_h):
        return arr_s.transpose(0, 2, 1)
    raise ValueError(f"Unexpected dynamic block shape after normalization: {arr_s.shape}")


def read_dynamic_source_window(
    config: PipelineConfig,
    source_record: dict[str, Any],
    required_months: list[str],
    candidate_idx: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    _require_h5py()
    path = Path(source_record["path"])
    source_info = _inspect_dynamic_source(path, str(source_record["variable"]), config)
    calendar = {month: i for i, month in enumerate(source_info["calendar"])}
    raw_h, raw_w = _raw_shape(config)
    candidate_idx_intp = np.asarray(candidate_idx, dtype=np.intp)
    values = np.empty((len(required_months), candidate_idx_intp.shape[0]), dtype=np.float32)
    missing = []
    with h5py.File(path, "r") as f:
        dataset = f[str(source_record["variable"])]
        for row_i, month in enumerate(required_months):
            if month not in calendar:
                values[row_i, :] = np.nan
                missing.append(month)
                continue
            slices = [slice(None)] * len(dataset.shape)
            slices[int(source_info["time_axis"])] = slice(calendar[month], calendar[month] + 1)
            raw = dataset[tuple(slices)]
            arr = _apply_dynamic_scale_fill(raw, source_info)
            arr3 = _orient_time_lat_lon(arr, source_info, 1, config)
            flat = arr3.reshape(raw_h * raw_w)
            values[row_i, :] = flat[candidate_idx_intp].astype(np.float32, copy=False)
            del raw, arr, arr3, flat
    return values, {"source_info": {k: v for k, v in source_info.items() if k != "attrs"}, "missing_months": missing}


def build_dynamic_source_features(
    config: PipelineConfig,
    source_record: dict[str, Any],
    anchor_year: int,
    anchor_month: int,
    candidate_idx: np.ndarray,
    source_defs: list[dict[str, Any]],
) -> tuple[np.ndarray, dict[str, Any]]:
    required_months = sorted({m for row in source_defs for m in months_for_template(anchor_year, anchor_month, row["template"])})
    values, metadata = read_dynamic_source_window(config, source_record, required_months, candidate_idx)
    required_month_to_pos = {month: i for i, month in enumerate(required_months)}
    features = compute_dynamic_source_features(values, required_month_to_pos, anchor_year, anchor_month, source_defs)
    metadata.update({"required_months": required_months, "n_source_features": int(features.shape[1])})
    return features, metadata


def _requested_month_specs(
    config: PipelineConfig,
    requested_months: list[str] | None = None,
    anchor_months: list[int] | None = None,
) -> list[MonthSpec]:
    if requested_months:
        return config.resolve_requested_months(requested_months)
    specs = list(config.months.values())
    if anchor_months:
        wanted = {int(month) for month in anchor_months}
        specs = [spec for spec in specs if int(spec.anchor_month) in wanted]
    return sorted(specs, key=lambda spec: int(spec.target_month_number))


def resolve_anchor_specs(
    config: PipelineConfig | None = None,
    requested_months: list[str] | None = None,
    anchor_months: list[int] | None = None,
) -> list[dict[str, Any]]:
    cfg = config or load_pipeline_config()
    grouped: dict[tuple[int, int], list[MonthSpec]] = {}
    for spec in _requested_month_specs(cfg, requested_months, anchor_months):
        grouped.setdefault(
            (int(spec.anchor_month), int(spec.anchor_calendar_year_offset_from_season_year)), []
        ).append(spec)
    out = []
    for (anchor_month, offset), month_specs in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][0])):
        out.append(
            {
                "anchor_month": int(anchor_month),
                "anchor_calendar_year_offset_from_season_year": int(offset),
                "target_months_that_use_this_anchor": [m.month_id for m in month_specs],
                "target_month_numbers": [int(m.target_month_number) for m in month_specs],
                "target_month_names": [m.month_name for m in month_specs],
            }
        )
    return out


def write_dynamic_feature_schema(config: PipelineConfig | None = None, feature_names: list[str] | None = None) -> Path:
    cfg = config or load_pipeline_config()
    names = feature_names or expected_dynamic_feature_names()
    defs = expected_dynamic_defs()
    schema = {
        "created_at_utc": timestamp_utc(),
        "n_dynamic_features": len(names),
        "dynamic_feature_names": names,
        "dynamic_defs": defs,
        "schema_hash": compute_schema_hash(names),
        "generic_relative_feature_names": True,
        "windows_are_anchor_relative": True,
        "validation": validate_dynamic_feature_names(names),
    }
    return atomic_write_json(dynamic_feature_schema_path(cfg), schema)


def load_dynamic_feature_schema(config: PipelineConfig | None = None) -> dict[str, Any]:
    return load_json(dynamic_feature_schema_path(config))


def _source_defs_by_name() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for row in expected_dynamic_defs():
        out.setdefault(row["source_name"], []).append(row)
    return out


def build_dynamic_anchor_matrix(
    config: PipelineConfig,
    season_year: int,
    anchor_spec: dict[str, Any],
    candidate_idx: np.ndarray,
    out_path: Path,
) -> dict[str, Any]:
    feature_names = expected_dynamic_feature_names()
    defs_by_source = _source_defs_by_name()
    source_records = _dynamic_source_records(config)
    source_files = []
    ensure_dir(out_path.parent)
    build_path = out_path.with_name(out_path.name + ".building")
    if build_path.exists():
        build_path.unlink()
    n_rows = int(np.asarray(candidate_idx).shape[0])
    matrix = np.lib.format.open_memmap(build_path, mode="w+", dtype=np.float32, shape=(n_rows, len(feature_names)))
    anchor_year = int(season_year) + int(anchor_spec["anchor_calendar_year_offset_from_season_year"])
    anchor_month = int(anchor_spec["anchor_month"])
    source_metadata = []
    for record in source_records:
        source_name = sanitize_feature_name(record["source_name"])
        defs = defs_by_source[source_name]
        features, metadata = build_dynamic_source_features(config, record, anchor_year, anchor_month, candidate_idx, defs)
        cols = [int(row["col"]) for row in defs]
        col_start = min(cols)
        col_end = max(cols) + 1
        if features.shape != (n_rows, col_end - col_start):
            raise RuntimeError(f"Source {source_name} feature block shape mismatch: {features.shape}")
        matrix[:, col_start:col_end] = features
        source_files.append(str(record["path"]))
        source_metadata.append(
            {
                "source_name": source_name,
                "path": str(record["path"]),
                "col_start": int(col_start),
                "col_end_exclusive": int(col_end),
                **metadata,
            }
        )
        del features
    matrix.flush()
    del matrix
    os.replace(build_path, out_path)
    return {
        "path": str(out_path),
        "n_rows": n_rows,
        "n_dynamic_features": len(feature_names),
        "dtype": "float32",
        "source_files": source_files,
        "source_metadata": source_metadata,
    }


def build_dynamic_anchor_for_year(
    config: PipelineConfig | None,
    season_year: int,
    anchor_spec: dict[str, Any],
    candidate_idx: np.ndarray | None = None,
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    anchor_month = int(anchor_spec["anchor_month"])
    anchor_year = year + int(anchor_spec["anchor_calendar_year_offset_from_season_year"])
    out_path = dynamic_anchor_matrix_path(cfg, year, anchor_month)
    candidate_validation = validate_universe_year_bundle(year, cfg, require_exists=execute)
    if not execute:
        return {
            "season_year": year,
            "anchor_month": anchor_month,
            "anchor_calendar_year": anchor_year,
            "anchor_yyyymm": f"{anchor_year:04d}-{anchor_month:02d}",
            "execute": False,
            "candidate_universe": candidate_validation,
            "would_write": str(out_path),
            "n_dynamic_features": 288,
        }
    if not candidate_validation["ok"] or not candidate_validation["exists"]:
        raise FileNotFoundError(f"Stage 3 candidate universe is required before dynamic execute: {candidate_year_dir(year, cfg)}")
    if out_path.exists() and not force:
        validation = validate_dynamic_anchor_year(cfg, year, anchor_spec, require_exists=True)
        if validation["ok"]:
            return {"season_year": year, "anchor_month": anchor_month, "status": "reused_complete", **validation}
    idx = candidate_idx if candidate_idx is not None else load_candidate_index(year, cfg)
    result = build_dynamic_anchor_matrix(cfg, year, anchor_spec, idx, out_path)
    manifest = {
        "season_year": year,
        "anchor_month": anchor_month,
        "anchor_calendar_year": anchor_year,
        "anchor_yyyymm": f"{anchor_year:04d}-{anchor_month:02d}",
        "target_months_that_use_this_anchor": anchor_spec["target_months_that_use_this_anchor"],
        "n_candidate_raw_cells": result["n_rows"],
        "n_dynamic_features": result["n_dynamic_features"],
        "source_files": result["source_files"],
        "feature_schema_hash": compute_schema_hash(expected_dynamic_feature_names()),
        "created_at": timestamp_utc(),
        "force_rebuild": bool(force),
        "code_stage": "stage4_dynamic_anchor",
    }
    atomic_write_json(dynamic_anchor_manifest_path(cfg, year, anchor_month), manifest)
    return {"season_year": year, "anchor_month": anchor_month, "status": "built", **result}


def _dynamic_anchor_worker_init() -> None:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def _build_dynamic_anchor_worker(task: dict[str, Any]) -> dict[str, Any]:
    _dynamic_anchor_worker_init()
    started = time.monotonic()
    cfg = load_pipeline_config(task["config_dir"])
    result = build_dynamic_anchor_for_year(
        cfg,
        int(task["season_year"]),
        task["anchor_spec"],
        candidate_idx=None,
        force=bool(task["force"]),
        execute=True,
    )
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return result


def _dynamic_bundle_workers(workers: int | None) -> int:
    override = os.environ.get("WILDFIRE_DYNAMIC_BUNDLE_WORKERS")
    if override:
        return max(1, int(override))
    if workers is None:
        return max(1, int(os.environ.get("WILDFIRE_DYNAMIC_ASSEMBLY_WORKERS", "2")))
    return max(1, int(workers))


def build_dynamic_anchor_store(
    config: PipelineConfig | None = None,
    requested_months: list[str] | None = None,
    anchor_specs: list[dict[str, Any]] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    force: bool = False,
    execute: bool = False,
    workers: int | None = None,
) -> dict[str, Any]:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    os.environ.setdefault("WILDFIRE_DYNAMIC_SOURCE_WORKERS", "1")
    os.environ.setdefault("WILDFIRE_DYNAMIC_ASSEMBLY_WORKERS", "2")
    os.environ.setdefault("WILDFIRE_DYNAMIC_MONTH_CHUNK", "24")
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    specs = anchor_specs or resolve_anchor_specs(cfg, requested_months=requested_months)
    feature_names = expected_dynamic_feature_names()
    feature_validation = validate_dynamic_feature_names(feature_names)
    catalog = build_dynamic_source_catalog(cfg)
    catalog_validation = validate_dynamic_source_catalog(catalog, cfg)
    month_specs = []
    for spec in specs:
        for month_id in spec["target_months_that_use_this_anchor"]:
            month_specs.append(cfg.get_month_spec(month_id))
    calendar_validation = check_dynamic_calendar_coverage(catalog, month_specs, years)
    if not execute:
        return {
            "execute": False,
            "root": str(dynamic_anchor_root(cfg)),
            "season_years": years,
            "anchor_specs": specs,
            "n_dynamic_features": len(feature_names),
            "schema_validation": feature_validation,
            "dynamic_source_catalog": catalog_validation,
            "calendar_coverage": calendar_validation,
            "candidate_universe_root": str(shared_candidate_universe_root(cfg)),
        }
    if not feature_validation["ok"]:
        raise RuntimeError(f"Dynamic feature schema validation failed: {feature_validation}")
    if not catalog_validation["ok"]:
        raise RuntimeError(f"Dynamic source catalog validation failed: {catalog_validation}")
    if not calendar_validation["ok"]:
        raise RuntimeError(f"Dynamic calendar coverage failed: {calendar_validation}")
    ensure_dir(dynamic_anchor_root(cfg))
    ensure_dir(dynamic_anchor_feature_store_root(cfg))
    ensure_dir(dynamic_anchor_audit_root(cfg))
    write_dynamic_feature_schema(cfg, feature_names)
    atomic_write_csv(catalog, dynamic_anchor_root(cfg) / "dynamic_source_catalog_used.csv")
    rows = []
    tasks: list[dict[str, Any]] = []
    for year in years:
        for spec in specs:
            if not force:
                existing = validate_dynamic_anchor_year(cfg, year, spec, require_exists=True)
                if existing["ok"]:
                    rows.append({"season_year": year, "anchor_month": int(spec["anchor_month"]), "status": "reused_complete", **existing})
                    continue
            tasks.append(
                {
                    "config_dir": str(cfg.config_dir),
                    "season_year": int(year),
                    "anchor_spec": spec,
                    "force": bool(force),
                }
            )

    bundle_workers = min(_dynamic_bundle_workers(workers), max(1, len(tasks))) if tasks else 0
    reused = sum(1 for row in rows if row.get("status") == "reused_complete")
    print(
        f"Dynamic anchor bundles: reused={reused} build_needed={len(tasks)} workers={bundle_workers}",
        flush=True,
    )
    if tasks and bundle_workers <= 1:
        for i, task in enumerate(tasks, start=1):
            result = _build_dynamic_anchor_worker(task)
            rows.append(result)
            print(
                "Dynamic anchor bundle "
                f"{i}/{len(tasks)} {result.get('season_year')} "
                f"anchor_month_{int(result.get('anchor_month')):02d} "
                f"{result.get('status')} elapsed={result.get('elapsed_seconds')}s",
                flush=True,
            )
    elif tasks:
        with ProcessPoolExecutor(max_workers=bundle_workers, initializer=_dynamic_anchor_worker_init) as pool:
            future_to_task = {pool.submit(_build_dynamic_anchor_worker, task): task for task in tasks}
            completed = 0
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                try:
                    result = future.result()
                except Exception as exc:
                    for pending in future_to_task:
                        pending.cancel()
                    raise RuntimeError(
                        "Dynamic anchor bundle failed: "
                        f"season_year={task['season_year']} "
                        f"anchor_month={int(task['anchor_spec']['anchor_month']):02d}"
                    ) from exc
                rows.append(result)
                completed += 1
                print(
                    "Dynamic anchor bundle "
                    f"{completed}/{len(tasks)} {result.get('season_year')} "
                    f"anchor_month_{int(result.get('anchor_month')):02d} "
                    f"{result.get('status')} elapsed={result.get('elapsed_seconds')}s",
                    flush=True,
                )
    validation = validate_dynamic_anchor_store(cfg, requested_months=requested_months, season_years=years, require_exists=True)
    atomic_write_csv(pd.DataFrame(validation["year_anchor_rows"]), dynamic_anchor_audit_root(cfg) / "dynamic_anchor_feature_store_validation.csv")
    atomic_write_csv(pd.DataFrame([]), dynamic_anchor_audit_root(cfg) / "dynamic_source_shard_inventory.csv")
    manifest = {
        "created_at_utc": timestamp_utc(),
        "root": str(dynamic_anchor_root(cfg)),
        "season_years": years,
        "anchor_specs": specs,
        "n_dynamic_features": len(feature_names),
        "feature_schema_hash": compute_schema_hash(feature_names),
        "candidate_universe_root": str(shared_candidate_universe_root(cfg)),
        "workers_requested": workers,
        "dynamic_bundle_workers": int(bundle_workers),
        "dynamic_source_workers": int(os.environ.get("WILDFIRE_DYNAMIC_SOURCE_WORKERS", "1")),
        "dynamic_assembly_workers": int(os.environ.get("WILDFIRE_DYNAMIC_ASSEMBLY_WORKERS", "2")),
        "force_rebuild": bool(force),
        "code_stage": "stage4_dynamic_anchor",
    }
    atomic_write_json(dynamic_anchor_root(cfg) / "manifest.json", manifest)
    return {"execute": True, "root": str(dynamic_anchor_root(cfg)), "year_anchor_rows": rows, "validation": validation}


def _anchor_no_leakage(config: PipelineConfig, season_year: int, anchor_spec: dict[str, Any]) -> dict[str, Any]:
    anchor_year = int(season_year) + int(anchor_spec["anchor_calendar_year_offset_from_season_year"])
    anchor_month = int(anchor_spec["anchor_month"])
    errors = []
    targets = []
    for month_id in anchor_spec["target_months_that_use_this_anchor"]:
        month_spec = config.get_month_spec(month_id)
        target = season_year_to_target_date(int(season_year), month_spec)
        anchor = season_year_to_anchor_date(int(season_year), month_spec)
        ok = anchor < target
        if not ok:
            errors.append(f"anchor {anchor.yyyymm} is not before target {target.yyyymm} for {month_id}")
        targets.append({"month_id": month_id, "target_yyyymm": target.yyyymm})
    return {
        "ok": not errors,
        "anchor_yyyymm": f"{anchor_year:04d}-{anchor_month:02d}",
        "targets": targets,
        "errors": errors,
    }


def validate_dynamic_anchor_year(
    config: PipelineConfig | None,
    season_year: int,
    anchor_spec: dict[str, Any],
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    anchor_month = int(anchor_spec["anchor_month"])
    path = dynamic_anchor_matrix_path(cfg, year, anchor_month)
    candidate = validate_universe_year_bundle(year, cfg, require_exists=False)
    expected_rows = candidate.get("candidate_count")
    leakage = _anchor_no_leakage(cfg, year, anchor_spec)
    errors = list(leakage["errors"])
    warnings_: list[str] = []
    if not path.exists():
        if require_exists:
            errors.append("missing")
        else:
            warnings_.append("missing")
        return {
            "season_year": year,
            "anchor_month": anchor_month,
            "path": str(path),
            "exists": False,
            "ok": not errors,
            "expected_rows": expected_rows,
            "expected_features": 288,
            "leakage": leakage,
            "errors": errors,
            "warnings": warnings_,
        }
    try:
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        if x.dtype != np.float32:
            errors.append(f"dtype is {x.dtype}, expected float32")
        if x.ndim != 2 or x.shape[1] != 288:
            errors.append(f"shape is {x.shape}, expected (*, 288)")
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
        "anchor_month": anchor_month,
        "path": str(path),
        "exists": True,
        "ok": not errors,
        "shape": shape,
        "dtype": dtype,
        "expected_rows": expected_rows,
        "expected_features": 288,
        "leakage": leakage,
        "errors": errors,
        "warnings": warnings_,
    }


def validate_dynamic_anchor_store(
    config: PipelineConfig | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    specs = resolve_anchor_specs(cfg, requested_months=requested_months)
    feature_names = expected_dynamic_feature_names()
    schema_validation = validate_dynamic_feature_names(feature_names)
    catalog = build_dynamic_source_catalog(cfg)
    catalog_validation = validate_dynamic_source_catalog(catalog, cfg)
    month_specs = [cfg.get_month_spec(m) for spec in specs for m in spec["target_months_that_use_this_anchor"]]
    calendar_validation = check_dynamic_calendar_coverage(catalog, month_specs, years)
    rows = [validate_dynamic_anchor_year(cfg, year, spec, require_exists=require_exists) for year in years for spec in specs]
    errors = []
    warnings_ = []
    if not schema_validation["ok"]:
        errors.extend(schema_validation["errors"])
    if not catalog_validation["ok"]:
        errors.append(f"dynamic source catalog validation failed: {catalog_validation}")
    if not calendar_validation["ok"]:
        errors.append(f"dynamic calendar coverage failed: {calendar_validation}")
    for row in rows:
        errors.extend(row.get("errors", []))
        warnings_.extend([f"season_year={row['season_year']} anchor={row['anchor_month']}: {w}" for w in row.get("warnings", [])])
    return {
        "root": str(dynamic_anchor_root(cfg)),
        "exists": dynamic_anchor_root(cfg).exists(),
        "ok": not errors,
        "require_exists": require_exists,
        "n_dynamic_features": len(feature_names),
        "schema_validation": schema_validation,
        "dynamic_source_catalog_validation": catalog_validation,
        "calendar_coverage": calendar_validation,
        "anchor_specs": specs,
        "year_anchor_rows": rows,
        "errors": errors,
        "warnings": warnings_,
    }
