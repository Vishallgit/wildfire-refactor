from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.path_resolver import resolve_pair_paths
from wildfire_pipeline.threshold_context import load_candidate_context
from wildfire_pipeline.threshold_learning import threshold_grid_from_config


def alert_package_schema() -> dict[str, Any]:
    return {
        "columns": [
            "pair_id",
            "month_id",
            "season_year",
            "candidate_block_id",
            "block_row",
            "block_col",
            "supercell_id",
            "score",
            "y_true",
            "selected_threshold",
            "policy_name",
        ],
        "formats": ["csv", "npz"],
    }


def _alert_root(config: PipelineConfig, pair_id: str) -> Path:
    return resolve_pair_paths(pair_id, config)["threshold_audit_root"] / "alert_packages"


def _json_safe_metadata(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        summary: dict[str, Any] = {"dtype": str(value.dtype), "shape": [int(v) for v in value.shape]}
        if value.size:
            with np.errstate(invalid="ignore"):
                if np.issubdtype(value.dtype, np.number):
                    summary["min"] = _json_safe_metadata(np.nanmin(value))
                    summary["max"] = _json_safe_metadata(np.nanmax(value))
        return summary
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe_metadata(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_metadata(v) for v in value]
    return value


def write_alert_package(
    config: PipelineConfig | None,
    pair_id: str,
    month_id: str,
    season_year: int,
    policy_name: str,
    selected_candidate_block_ids: np.ndarray,
    scores: np.ndarray,
    y_true: np.ndarray,
    extra_metadata: dict[str, Any],
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    month = cfg.get_month_spec(month_id)
    out_dir = _alert_root(cfg, pair_id) / policy_name / f"target_year_{int(season_year)}" / f"target_month_{month.target_month_number:02d}"
    ensure_dir(out_dir)
    selected_ids = np.asarray(selected_candidate_block_ids, dtype=np.int32)
    selected_scores = np.asarray(scores, dtype=np.float32)
    selected_y = np.asarray(y_true, dtype=np.uint8)
    max_csv = int(cfg.global_config.get("threshold_audit", {}).get("alert_package_max_csv_rows", 250000))
    metadata = {
        "created_at_utc": timestamp_utc(),
        "pair_id": pair_id,
        "month_id": month.month_id,
        "season_year": int(season_year),
        "target_month": int(month.target_month_number),
        "policy_name": policy_name,
        "n_alerts": int(selected_ids.shape[0]),
        "schema": alert_package_schema(),
        "extra_metadata": _json_safe_metadata(extra_metadata),
    }
    if selected_ids.shape[0] <= max_csv:
        df = pd.DataFrame(
            {
                "pair_id": pair_id,
                "month_id": month.month_id,
                "season_year": int(season_year),
                "candidate_block_id": selected_ids,
                "block_row": np.asarray(extra_metadata.get("block_row", []), dtype=np.uint16),
                "block_col": np.asarray(extra_metadata.get("block_col", []), dtype=np.uint16),
                "supercell_id": np.asarray(extra_metadata.get("supercell_id", []), dtype=np.int32),
                "score": selected_scores,
                "y_true": selected_y,
                "selected_threshold": np.asarray(extra_metadata.get("selected_threshold", []), dtype=np.float32),
                "policy_name": policy_name,
            }
        )
        path = out_dir / f"{pair_id}_{month.month_id}_{int(season_year)}_alerts.csv"
        atomic_write_csv(df, path)
        metadata["format"] = "csv"
        metadata["path"] = str(path)
    else:
        path = out_dir / f"{pair_id}_{month.month_id}_{int(season_year)}_alerts.npz"
        np.savez_compressed(
            path,
            candidate_block_id=selected_ids,
            block_row=np.asarray(extra_metadata.get("block_row", []), dtype=np.uint16),
            block_col=np.asarray(extra_metadata.get("block_col", []), dtype=np.uint16),
            supercell_id=np.asarray(extra_metadata.get("supercell_id", []), dtype=np.int32),
            score=selected_scores,
            y_true=selected_y,
            selected_threshold=np.asarray(extra_metadata.get("selected_threshold", []), dtype=np.float32),
        )
        metadata["format"] = "npz"
        metadata["path"] = str(path)
    atomic_write_json(out_dir / "alert_package_manifest.json", metadata)
    return metadata


def write_alert_packages_for_policy(
    config: PipelineConfig | None,
    pair_id: str,
    month_id: str,
    policy_name: str,
    selected_threshold_indices_by_supercell: np.ndarray,
    season_years: list[int],
) -> list[dict[str, Any]]:
    cfg = config or load_pipeline_config()
    threshold_info = threshold_grid_from_config(cfg)
    values = np.asarray(threshold_info["apply_values"], dtype=np.float32)
    rows = []
    for year in season_years:
        context = load_candidate_context(cfg, pair_id, int(year), month_id)
        selected_idx = np.asarray(selected_threshold_indices_by_supercell, dtype=np.int16)[np.asarray(context["supercell_id"], dtype=np.int32)]
        selected_threshold = values[selected_idx]
        alert_mask = np.asarray(context["score"], dtype=np.float32) >= selected_threshold
        if not np.any(alert_mask):
            selected_ids = np.asarray([], dtype=np.int32)
            scores = np.asarray([], dtype=np.float32)
            y_true = np.asarray([], dtype=np.uint8)
            extra = {"block_row": [], "block_col": [], "supercell_id": [], "selected_threshold": []}
        else:
            selected_ids = np.asarray(context["candidate_block_id"][alert_mask], dtype=np.int32)
            scores = np.asarray(context["score"][alert_mask], dtype=np.float32)
            y_true = np.asarray(context["y_true"][alert_mask], dtype=np.uint8)
            extra = {
                "block_row": np.asarray(context["candidate_block_row"][alert_mask], dtype=np.uint16),
                "block_col": np.asarray(context["candidate_block_col"][alert_mask], dtype=np.uint16),
                "supercell_id": np.asarray(context["supercell_id"][alert_mask], dtype=np.int32),
                "selected_threshold": np.asarray(selected_threshold[alert_mask], dtype=np.float32),
            }
        rows.append(write_alert_package(cfg, pair_id, month_id, int(year), policy_name, selected_ids, scores, y_true, extra))
    return rows


def validate_alert_packages(config: PipelineConfig | None, pair_id: str, require_exists: bool = False) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    root = _alert_root(cfg, pair_id)
    errors: list[str] = []
    warnings: list[str] = []
    rows = []
    if not root.exists():
        message = f"missing alert package root: {root}"
        if require_exists:
            errors.append(message)
        else:
            warnings.append(message)
        return {"pair_id": pair_id, "ok": not errors, "rows": rows, "errors": errors, "warnings": warnings}
    for manifest in root.rglob("alert_package_manifest.json"):
        try:
            import json

            payload = json.loads(manifest.read_text())
            path = Path(payload.get("path", ""))
            exists = path.exists()
            rows.append(
                {
                    "pair_id": pair_id,
                    "policy_name": payload.get("policy_name"),
                    "month_id": payload.get("month_id"),
                    "season_year": payload.get("season_year"),
                    "manifest": str(manifest),
                    "path": str(path),
                    "exists": exists,
                    "n_alerts": payload.get("n_alerts"),
                    "format": payload.get("format"),
                }
            )
            if not exists:
                errors.append(f"alert package payload missing: {path}")
        except Exception as exc:
            errors.append(f"alert package manifest load error {manifest}: {exc!r}")
    if require_exists and not rows:
        errors.append(f"no alert package manifests found under {root}")
    return {"pair_id": pair_id, "ok": not errors, "rows": rows, "errors": errors, "warnings": warnings}
