from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_write_json
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.path_resolver import resolve_output_root, resolve_pair_paths


PAIR_ORDER = ["augsep", "octnov", "decjan", "febmar", "aprmay", "junjul"]
SPLIT_DEFS = {
    "train": "train_2010_2018",
    "calibration": "calibration_2019_2020",
    "test": "test_2021_2022",
    "all": "all_2010_2022",
}


def season_years_from_arg(config: PipelineConfig, season_years: list[int] | tuple[int, ...] | range | None = None) -> list[int]:
    if season_years is None:
        start, end = config.global_config["years"]["build_years"]
        return list(range(int(start), int(end) + 1))
    years = [int(year) for year in season_years]
    if len(years) == 2 and years[0] < years[1] and max(years) - min(years) > 1:
        return list(range(years[0], years[1] + 1))
    return years


def resolve_requested_pairs(
    config: PipelineConfig, requested_pairs: list[str] | tuple[str, ...] | None = None
) -> list[str]:
    pairs = [str(pair).lower() for pair in requested_pairs] if requested_pairs else list(PAIR_ORDER)
    for pair in pairs:
        config.get_pair_spec(pair)
    return pairs


def resolve_requested_months_for_pairs(
    config: PipelineConfig,
    requested_pairs: list[str] | tuple[str, ...] | None = None,
    requested_months: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    if requested_months:
        months = [config.get_month_spec(month).month_id for month in requested_months]
        return months
    months: list[str] = []
    for pair_id in resolve_requested_pairs(config, requested_pairs):
        months.extend(config.get_pair_spec(pair_id).months)
    return months


def split_years(config: PipelineConfig) -> dict[str, list[int]]:
    years = config.global_config["years"]
    train_start, train_end = [int(v) for v in years["train_years"]]
    train = list(range(train_start, train_end + 1))
    calibration = [int(v) for v in years["calibration_years"]]
    test = [int(v) for v in years["test_years"]]
    return {
        "train": train,
        "calibration": calibration,
        "test": test,
        "all": train + calibration + test,
    }


def split_name_for_year(config: PipelineConfig, season_year: int) -> str:
    splits = split_years(config)
    year = int(season_year)
    if year in splits["train"]:
        return SPLIT_DEFS["train"]
    if year in splits["calibration"]:
        return SPLIT_DEFS["calibration"]
    if year in splits["test"]:
        return SPLIT_DEFS["test"]
    return "other"


def resolve_model_root(config: PipelineConfig | None, pair_id: str) -> Path:
    cfg = config or load_pipeline_config()
    pair_paths = resolve_pair_paths(pair_id, cfg)
    return pair_paths["model_root"]


def resolve_model_paths(config: PipelineConfig | None, pair_id: str) -> dict[str, Path]:
    cfg = config or load_pipeline_config()
    pair = cfg.get_pair_spec(pair_id)
    root = resolve_model_root(cfg, pair_id)
    model_name = f"anchor_aware_{pair.pair_id}_block4_lgbm.txt"
    schema_name = f"anchor_aware_{pair.pair_id}_block4_feature_schema.json"
    training = root / "training_matrices"
    audits = root / "audits"
    return {
        "output_root": resolve_output_root(cfg),
        "stage5_pair_root": resolve_pair_paths(pair_id, cfg)["block4_feature_root"],
        "root": root,
        "schema": root / schema_name,
        "manifest": root / "manifest.json",
        "model_dir": root / "model",
        "model_txt": root / "model" / model_name,
        "monthly_feature_store": root / "monthly_feature_store",
        "training_matrices": training,
        "predictions": root / "predictions",
        "audits": audits,
        "monthly_feature_inventory_csv": audits / "monthly_feature_store_inventory.csv",
        "training_matrix_inventory_csv": audits / "training_matrix_inventory.csv",
        "training_weight_audit_csv": audits / "training_weight_audit.csv",
        "training_summary_json": audits / "model_training_summary.json",
        "training_matrix_manifest": training / "training_matrix_manifest.json",
        "train_X": training / "train_X_float32.npy",
        "train_y": training / "train_y_uint8.npy",
        "train_weight": training / "train_weight_float32.npy",
        "calib_X": training / "calib_X_float32.npy",
        "calib_y": training / "calib_y_uint8.npy",
        "calib_weight": training / "calib_weight_float32.npy",
        "monthly_prediction_manifest_csv": audits / "monthly_prediction_manifest.csv",
        "metrics_by_year_csv": audits / "model_monthly_metrics_by_year.csv",
        "metrics_by_split_csv": audits / "model_monthly_metrics_by_split.csv",
        "percentiles_by_year_csv": audits / "model_score_percentiles_by_year.csv",
        "percentiles_by_split_csv": audits / "model_score_percentiles_by_split.csv",
        "feature_importance_gain_csv": audits / "model_feature_importance_gain.csv",
        "feature_importance_split_csv": audits / "model_feature_importance_split.csv",
    }


def monthly_feature_dir(config: PipelineConfig | None, pair_id: str, season_year: int, month_id: str | int) -> Path:
    cfg = config or load_pipeline_config()
    month = cfg.get_month_spec(month_id)
    return resolve_model_paths(cfg, pair_id)["monthly_feature_store"] / f"target_year_{int(season_year)}" / f"target_month_{month.target_month_number:02d}"


def prediction_dir(config: PipelineConfig | None, pair_id: str, season_year: int, month_id: str | int) -> Path:
    cfg = config or load_pipeline_config()
    month = cfg.get_month_spec(month_id)
    return resolve_model_paths(cfg, pair_id)["predictions"] / f"target_year_{int(season_year)}" / f"target_month_{month.target_month_number:02d}"


def prediction_score_path(config: PipelineConfig | None, pair_id: str, season_year: int, month_id: str | int) -> Path:
    return prediction_dir(config, pair_id, season_year, month_id) / "score_monthly_block4_lgbm_float32.npy"


def build_model_manifest(config: PipelineConfig | None, pair_id: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    paths = resolve_model_paths(cfg, pair_id)
    pair = cfg.get_pair_spec(pair_id)
    manifest = {
        "created_at_utc": timestamp_utc(),
        "pair_id": pair_id,
        "months": list(pair.months),
        "output_root": str(resolve_output_root(cfg)),
        "stage5_pair_root": str(paths["stage5_pair_root"]),
        "model_root": str(paths["root"]),
        "schema_path": str(paths["schema"]),
        "model_txt_path": str(paths["model_txt"]),
        "monthly_feature_store": str(paths["monthly_feature_store"]),
        "training_matrices": str(paths["training_matrices"]),
        "predictions": str(paths["predictions"]),
        "warning": "Local output roots such as /home/ubuntu/model_outputs may be lost after Lambda restart; never write outputs under operational-seasonal.",
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_model_manifest(config: PipelineConfig | None, pair_id: str, extra: dict[str, Any] | None = None) -> Path:
    cfg = config or load_pipeline_config()
    paths = resolve_model_paths(cfg, pair_id)
    return atomic_write_json(paths["manifest"], build_model_manifest(cfg, pair_id, extra=extra))


def load_model_schema(config: PipelineConfig | None, pair_id: str) -> dict[str, Any]:
    import json

    path = resolve_model_paths(config, pair_id)["schema"]
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _npy_meta(path: Path) -> tuple[tuple[int, ...], str] | None:
    if not path.exists():
        return None
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    return tuple(int(v) for v in arr.shape), str(arr.dtype)


def validate_model_artifacts(config: PipelineConfig | None, pair_id: str, require_exists: bool = False) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    paths = resolve_model_paths(cfg, pair_id)
    required = {
        "schema": paths["schema"],
        "manifest": paths["manifest"],
        "model_txt": paths["model_txt"],
        "training_matrix_manifest": paths["training_matrix_manifest"],
    }
    rows = []
    errors: list[str] = []
    warnings: list[str] = []
    for name, path in required.items():
        exists = path.exists()
        rows.append({"pair_id": pair_id, "artifact": name, "path": str(path), "exists": exists, "ok": exists or not require_exists})
        if not exists:
            message = f"missing {name}: {path}"
            if require_exists:
                errors.append(message)
            else:
                warnings.append(message)
    return {"pair_id": pair_id, "ok": not errors, "rows": rows, "errors": errors, "warnings": warnings}


def list_model_artifacts(config: PipelineConfig | None = None, requested_pairs: list[str] | None = None) -> pd.DataFrame:
    cfg = config or load_pipeline_config()
    rows = []
    for pair_id in resolve_requested_pairs(cfg, requested_pairs):
        paths = resolve_model_paths(cfg, pair_id)
        for name, path in paths.items():
            if isinstance(path, Path):
                rows.append({"pair_id": pair_id, "name": name, "path": str(path), "exists": path.exists()})
    return pd.DataFrame(rows)
