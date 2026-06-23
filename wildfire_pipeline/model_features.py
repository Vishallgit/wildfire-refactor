from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.block_features import expected_dynamic_block_feature_names, expected_static_block_feature_names
from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.feature_engineering import compute_schema_hash
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.model_store import monthly_feature_dir, prediction_score_path, resolve_model_paths, season_years_from_arg
from wildfire_pipeline.path_resolver import resolve_pair_paths


def _pair_feature_root(config: PipelineConfig, pair_id: str) -> Path:
    return resolve_pair_paths(pair_id, config)["block4_feature_root"]


def _pair_feature_year_dir(config: PipelineConfig, pair_id: str, season_year: int) -> Path:
    return _pair_feature_root(config, pair_id) / "feature_store" / f"target_year_{int(season_year)}"


def _month_feature_name(config: PipelineConfig, pair_id: str) -> str:
    first, second = config.get_pair_spec(pair_id).months
    return f"target_month_category_{first}0_{second}1"


def _month_label_name(config: PipelineConfig, month_id: str | int) -> str:
    month = config.get_month_spec(month_id)
    return f"y_{month.month_name}_uint8.npy"


def _static_categorical_indices() -> list[int]:
    return [
        i
        for i, name in enumerate(expected_static_block_feature_names())
        if name.endswith("__block4_first_category_code")
    ]


def expected_model_feature_names(pair_id: str, config: PipelineConfig | None = None) -> list[str]:
    cfg = config or load_pipeline_config()
    cfg.get_pair_spec(pair_id)
    return expected_static_block_feature_names() + expected_dynamic_block_feature_names() + [_month_feature_name(cfg, pair_id)]


def expected_model_categorical_indices(pair_id: str, config: PipelineConfig | None = None) -> list[int]:
    names = expected_model_feature_names(pair_id, config)
    return _static_categorical_indices() + [len(names) - 1]


def _schema_payload(config: PipelineConfig, pair_id: str, input_schema: dict[str, Any] | None = None) -> dict[str, Any]:
    pair = config.get_pair_spec(pair_id)
    month_specs = [config.get_month_spec(month) for month in pair.months]
    feature_names = expected_model_feature_names(pair_id, config)
    categorical_indices = expected_model_categorical_indices(pair_id, config)
    static_names = expected_static_block_feature_names()
    dynamic_names = expected_dynamic_block_feature_names()
    return {
        "created_at_utc": timestamp_utc(),
        "pair_id": pair_id,
        "months": list(pair.months),
        "target_month_configs": [month.to_dict() for month in month_specs],
        "input_block4_schema": input_schema or {},
        "input_block4_feature_root": str(_pair_feature_root(config, pair_id)),
        "n_static_block_features": len(static_names),
        "n_dynamic_block_features": len(dynamic_names),
        "month_category_features": 1,
        "n_model_features": len(feature_names),
        "static_block_feature_names": static_names,
        "dynamic_block_feature_names": dynamic_names,
        "model_feature_names": feature_names,
        "month_category_feature_name": feature_names[-1],
        "static_categorical_indices": _static_categorical_indices(),
        "model_categorical_indices": categorical_indices,
        "model_categorical_feature_names": [feature_names[i] for i in categorical_indices],
        "feature_order": "static block features, dynamic block features for the target month anchor, then month category",
        "month_category_mapping": {month.month_name: float(month.month_category) for month in month_specs},
        "feature_schema_hash": compute_schema_hash(feature_names),
        "label_policy": "Stage 5 block label is 1 if any raw burned cell exists anywhere inside the full 4x4 block for the target month.",
        "training_split": {
            "train": list(range(int(config.global_config["years"]["train_years"][0]), int(config.global_config["years"]["train_years"][1]) + 1)),
            "calibration": [int(v) for v in config.global_config["years"]["calibration_years"]],
            "test": [int(v) for v in config.global_config["years"]["test_years"]],
        },
    }


def load_pair_block_schema(config: PipelineConfig | None, pair_id: str) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    path = _pair_feature_root(cfg, pair_id) / "block4_feature_schema.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage 5 pair block schema: {path}")
    import json

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_pair_block_schema_for_model(
    config: PipelineConfig | None, pair_id: str, require_exists: bool = False
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    root = _pair_feature_root(cfg, pair_id)
    schema_path = root / "block4_feature_schema.json"
    validation_path = root / "audits" / "block4_feature_store_validation.csv"
    errors: list[str] = []
    warnings: list[str] = []
    schema: dict[str, Any] | None = None
    if not schema_path.exists():
        message = f"missing Stage 5 pair schema: {schema_path}"
        if require_exists:
            errors.append(message)
        else:
            warnings.append(message)
    else:
        try:
            schema = load_pair_block_schema(cfg, pair_id)
            n_static = int(schema.get("n_static_block_features", len(schema.get("static_block_feature_names", []))))
            n_dynamic = int(schema.get("n_dynamic_block_features", len(schema.get("dynamic_block_feature_names", []))))
            if n_static != 128:
                errors.append(f"Stage 5 static feature count {n_static} != 128")
            if n_dynamic != 1152:
                errors.append(f"Stage 5 dynamic feature count {n_dynamic} != 1152")
        except Exception as exc:
            errors.append(f"schema load error: {exc!r}")
    label_mismatch_columns: list[str] = []
    label_mismatch_sum = 0
    if validation_path.exists():
        try:
            validation_df = pd.read_csv(validation_path)
            label_mismatch_columns = [c for c in validation_df.columns if "label_mismatch" in c]
            for col in label_mismatch_columns:
                label_mismatch_sum += int(pd.to_numeric(validation_df[col], errors="coerce").fillna(0).sum())
            if label_mismatch_sum != 0:
                errors.append(f"Stage 5 label mismatch count is nonzero: {label_mismatch_sum}")
        except Exception as exc:
            errors.append(f"Stage 5 validation CSV load error: {exc!r}")
    else:
        message = f"missing Stage 5 pair validation CSV: {validation_path}"
        if require_exists:
            errors.append(message)
        else:
            warnings.append(message)
    payload = _schema_payload(cfg, pair_id, input_schema=schema)
    return {
        "pair_id": pair_id,
        "root": str(root),
        "schema_path": str(schema_path),
        "validation_path": str(validation_path),
        "exists": schema_path.exists(),
        "ok": not errors,
        "require_exists": require_exists,
        "model_schema": payload,
        "label_mismatch_columns": label_mismatch_columns,
        "label_mismatch_count": int(label_mismatch_sum),
        "errors": errors,
        "warnings": warnings,
    }


def _npy_shape_dtype(path: Path) -> tuple[tuple[int, ...], np.dtype] | None:
    if not path.exists():
        return None
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    return tuple(int(v) for v in arr.shape), np.dtype(arr.dtype)


def _link_or_copy(src: Path, dst: Path, force: bool = False) -> str:
    if not src.exists():
        raise FileNotFoundError(f"Cannot link/copy missing source: {src}")
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        if not force:
            return "reused_existing"
        if dst.is_dir() and not dst.is_symlink():
            raise IsADirectoryError(f"Refusing to replace directory: {dst}")
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        pass
    try:
        dst.symlink_to(src)
        return "symlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def build_monthly_feature_sidecars(
    config: PipelineConfig | None,
    pair_id: str,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = season_years_from_arg(cfg, season_years)
    pair = cfg.get_pair_spec(pair_id)
    paths = resolve_model_paths(cfg, pair_id)
    schema_validation = validate_pair_block_schema_for_model(cfg, pair_id, require_exists=execute)
    if not execute:
        return {
            "execute": False,
            "pair_id": pair_id,
            "season_years": years,
            "months": list(pair.months),
            "model_root": str(paths["root"]),
            "would_write_schema": str(paths["schema"]),
            "would_write_inventory": str(paths["monthly_feature_inventory_csv"]),
            "schema_validation": schema_validation,
        }
    if not schema_validation["ok"]:
        raise RuntimeError(f"Cannot build monthly sidecars until Stage 5 schema validates: {schema_validation['errors']}")
    ensure_dir(paths["monthly_feature_store"])
    ensure_dir(paths["audits"])
    atomic_write_json(paths["schema"], schema_validation["model_schema"])
    rows: list[dict[str, Any]] = []
    for year in years:
        source_dir = _pair_feature_year_dir(cfg, pair_id, year)
        static_path = source_dir / "x_static_block4_float32.npy"
        for month_id in pair.months:
            month = cfg.get_month_spec(month_id)
            out_dir = monthly_feature_dir(cfg, pair_id, year, month.month_id)
            dynamic_src = source_dir / f"anchor_month_{month.anchor_month:02d}" / "x_dynamic_block4_anchor_float32.npy"
            label_src = source_dir / _month_label_name(cfg, month.month_id)
            link_status = {
                "candidate_block_id_status": _link_or_copy(source_dir / "candidate_block_id_int32.npy", out_dir / "candidate_block_id_int32.npy", force=force),
                "candidate_block_row_status": _link_or_copy(source_dir / "candidate_block_row_uint16.npy", out_dir / "candidate_block_row_uint16.npy", force=force),
                "candidate_block_col_status": _link_or_copy(source_dir / "candidate_block_col_uint16.npy", out_dir / "candidate_block_col_uint16.npy", force=force),
                "y_status": _link_or_copy(label_src, out_dir / "y_month_uint8.npy", force=force),
                "x_dynamic_status": _link_or_copy(dynamic_src, out_dir / "x_dynamic_block4_anchor_float32.npy", force=force),
            }
            ids = np.load(out_dir / "candidate_block_id_int32.npy", mmap_mode="r", allow_pickle=False)
            y = np.load(out_dir / "y_month_uint8.npy", mmap_mode="r", allow_pickle=False)
            x_dyn = np.load(out_dir / "x_dynamic_block4_anchor_float32.npy", mmap_mode="r", allow_pickle=False)
            if ids.shape != y.shape:
                raise ValueError(f"Candidate/y length mismatch for {pair_id} {year}-{month.target_month_number:02d}: {ids.shape} vs {y.shape}")
            if x_dyn.shape != (ids.shape[0], 1152) or x_dyn.dtype != np.float32:
                raise ValueError(f"Dynamic sidecar mismatch for {pair_id} {year}-{month.target_month_number:02d}: {x_dyn.shape} {x_dyn.dtype}")
            if y.dtype != np.uint8:
                raise ValueError(f"Label dtype mismatch for {pair_id} {year}-{month.target_month_number:02d}: {y.dtype}")
            manifest = {
                "created_at_utc": timestamp_utc(),
                "pair_id": pair_id,
                "season_year": int(year),
                "target_month": int(month.target_month_number),
                "target_month_name": month.month_name,
                "month_category": float(month.month_category),
                "anchor_month": int(month.anchor_month),
                "n_candidate_blocks": int(ids.shape[0]),
                "n_dynamic_features": 1152,
                "candidate_block_id_path": str(out_dir / "candidate_block_id_int32.npy"),
                "candidate_block_row_path": str(out_dir / "candidate_block_row_uint16.npy"),
                "candidate_block_col_path": str(out_dir / "candidate_block_col_uint16.npy"),
                "y_month_path": str(out_dir / "y_month_uint8.npy"),
                "x_dynamic_block4_anchor_path": str(out_dir / "x_dynamic_block4_anchor_float32.npy"),
                "x_static_block4_reference_path": str(static_path),
                "source_stage5_pair_year_dir": str(source_dir),
                "link_status": link_status,
            }
            atomic_write_json(out_dir / "monthly_feature_manifest.json", manifest)
            rows.append(
                {
                    "pair_id": pair_id,
                    "season_year": int(year),
                    "target_month": int(month.target_month_number),
                    "target_month_name": month.month_name,
                    "month_id": month.month_id,
                    "anchor_month": int(month.anchor_month),
                    "month_category": float(month.month_category),
                    "n_candidate_blocks": int(ids.shape[0]),
                    "positive_blocks_candidate": int(y.sum(dtype=np.uint64)),
                    "x_dynamic_shape": str(tuple(int(v) for v in x_dyn.shape)),
                    "x_dynamic_dtype": str(x_dyn.dtype),
                    "candidate_block_id_path": str(out_dir / "candidate_block_id_int32.npy"),
                    "y_month_path": str(out_dir / "y_month_uint8.npy"),
                    "x_dynamic_path": str(out_dir / "x_dynamic_block4_anchor_float32.npy"),
                    **link_status,
                }
            )
    atomic_write_csv(pd.DataFrame(rows), paths["monthly_feature_inventory_csv"])
    return {"execute": True, "pair_id": pair_id, "rows": rows, "schema_path": str(paths["schema"])}


def validate_monthly_feature_sidecars(
    config: PipelineConfig | None,
    pair_id: str,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = season_years_from_arg(cfg, season_years)
    pair = cfg.get_pair_spec(pair_id)
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    for year in years:
        for month_id in pair.months:
            month = cfg.get_month_spec(month_id)
            out_dir = monthly_feature_dir(cfg, pair_id, year, month.month_id)
            required = {
                "candidate_block_id": out_dir / "candidate_block_id_int32.npy",
                "candidate_block_row": out_dir / "candidate_block_row_uint16.npy",
                "candidate_block_col": out_dir / "candidate_block_col_uint16.npy",
                "y_month": out_dir / "y_month_uint8.npy",
                "x_dynamic": out_dir / "x_dynamic_block4_anchor_float32.npy",
                "manifest": out_dir / "monthly_feature_manifest.json",
            }
            missing = [name for name, path in required.items() if not path.exists()]
            row_errors: list[str] = []
            row_warnings: list[str] = []
            if missing:
                message = f"missing {','.join(missing)}"
                if require_exists:
                    row_errors.append(message)
                else:
                    row_warnings.append(message)
            n_rows: int | None = None
            if not missing:
                try:
                    ids = np.load(required["candidate_block_id"], mmap_mode="r", allow_pickle=False)
                    y = np.load(required["y_month"], mmap_mode="r", allow_pickle=False)
                    x_dyn = np.load(required["x_dynamic"], mmap_mode="r", allow_pickle=False)
                    n_rows = int(ids.shape[0])
                    if ids.dtype != np.int32:
                        row_errors.append(f"candidate_block_id dtype {ids.dtype} != int32")
                    if y.shape != (n_rows,) or y.dtype != np.uint8:
                        row_errors.append(f"y shape/dtype mismatch: {y.shape} {y.dtype}")
                    if x_dyn.shape != (n_rows, 1152) or x_dyn.dtype != np.float32:
                        row_errors.append(f"dynamic shape/dtype mismatch: {x_dyn.shape} {x_dyn.dtype}")
                    score_path = prediction_score_path(cfg, pair_id, year, month.month_id)
                    if score_path.exists():
                        scores = np.load(score_path, mmap_mode="r", allow_pickle=False)
                        if scores.shape != (n_rows,) or scores.dtype != np.float32:
                            row_errors.append(f"score shape/dtype mismatch: {scores.shape} {scores.dtype}")
                except Exception as exc:
                    row_errors.append(f"load_error={exc!r}")
            rows.append(
                {
                    "pair_id": pair_id,
                    "season_year": int(year),
                    "month_id": month.month_id,
                    "target_month": int(month.target_month_number),
                    "exists": not missing,
                    "ok": not row_errors,
                    "n_candidate_blocks": n_rows,
                    "path": str(out_dir),
                    "errors": ";".join(row_errors),
                    "warnings": ";".join(row_warnings),
                }
            )
            errors.extend([f"{pair_id} {year}-{month.target_month_number:02d}: {e}" for e in row_errors])
            warnings.extend([f"{pair_id} {year}-{month.target_month_number:02d}: {w}" for w in row_warnings])
    return {"pair_id": pair_id, "ok": not errors, "rows": rows, "errors": errors, "warnings": warnings}


def load_month_feature_arrays(config: PipelineConfig | None, pair_id: str, season_year: int, month_id: str | int) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    month = cfg.get_month_spec(month_id)
    out_dir = monthly_feature_dir(cfg, pair_id, season_year, month.month_id)
    static_path = _pair_feature_year_dir(cfg, pair_id, season_year) / "x_static_block4_float32.npy"
    return {
        "candidate_block_id": np.load(out_dir / "candidate_block_id_int32.npy", mmap_mode="r", allow_pickle=False),
        "candidate_block_row": np.load(out_dir / "candidate_block_row_uint16.npy", mmap_mode="r", allow_pickle=False),
        "candidate_block_col": np.load(out_dir / "candidate_block_col_uint16.npy", mmap_mode="r", allow_pickle=False),
        "y": np.load(out_dir / "y_month_uint8.npy", mmap_mode="r", allow_pickle=False),
        "x_static": np.load(static_path, mmap_mode="r", allow_pickle=False),
        "x_dynamic": np.load(out_dir / "x_dynamic_block4_anchor_float32.npy", mmap_mode="r", allow_pickle=False),
        "month_category": np.float32(month.month_category),
        "month": month,
        "monthly_dir": out_dir,
        "static_path": static_path,
    }


def build_model_feature_chunk(x_static_chunk: np.ndarray, x_dynamic_chunk: np.ndarray, month_category: float) -> np.ndarray:
    x_static = np.asarray(x_static_chunk, dtype=np.float32)
    x_dynamic = np.asarray(x_dynamic_chunk, dtype=np.float32)
    if x_static.ndim != 2 or x_static.shape[1] != 128:
        raise ValueError(f"Expected static chunk shape (*, 128), got {x_static.shape}")
    if x_dynamic.ndim != 2 or x_dynamic.shape[1] != 1152:
        raise ValueError(f"Expected dynamic chunk shape (*, 1152), got {x_dynamic.shape}")
    if x_static.shape[0] != x_dynamic.shape[0]:
        raise ValueError(f"Static/dynamic row mismatch: {x_static.shape[0]} vs {x_dynamic.shape[0]}")
    out = np.empty((x_static.shape[0], 1281), dtype=np.float32)
    out[:, :128] = x_static
    out[:, 128:1280] = x_dynamic
    out[:, 1280] = np.float32(month_category)
    return out
