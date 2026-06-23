#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wildfire_pipeline.config import load_pipeline_config
from wildfire_pipeline.dynamic_catalog import build_dynamic_source_catalog
from wildfire_pipeline.feature_engineering import (
    dropped_static_history_feature_names,
    expected_dynamic_defs,
    expected_static_history_feature_names,
    kept_static_history_feature_names,
    sanitize_feature_name,
)
from wildfire_pipeline.io_utils import ensure_dir
from wildfire_pipeline.path_resolver import resolve_output_root
from wildfire_pipeline.static_catalog import STATIC_SOURCES, build_static_source_catalog, validate_static_source_catalog
from wildfire_pipeline.target_cube import get_target_netcdf_path, read_target_calendar


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write a metadata-only inventory of target, static, and dynamic feature "
            "date coverage. This does not build features or train models."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    return parser.parse_args()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def yyyymm_to_key(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    year, month = str(value).split("-")
    return int(year), int(month)


def shift_yyyymm(value: str, delta_months: int) -> str:
    key = yyyymm_to_key(value)
    if key is None:
        raise ValueError(f"Invalid yyyymm: {value!r}")
    year, month = key
    idx = year * 12 + (month - 1) + int(delta_months)
    return f"{idx // 12:04d}-{idx % 12 + 1:02d}"


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> Path:
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def source_status(row: dict[str, Any]) -> str:
    checks = [
        bool(row.get("file_exists")),
        bool(row.get("variable_exists")),
        bool(row.get("shape_compatible")),
        bool(row.get("start_yyyymm")),
        bool(row.get("end_yyyymm")),
    ]
    return "ok" if all(checks) else "missing_or_invalid"


def dynamic_source_map(dynamic_catalog_rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in dynamic_catalog_rows:
        out[(str(row["source_name"]), str(row["relative_file"]), str(row["variable"]))] = row
    return out


def static_source_map(static_catalog_rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in static_catalog_rows:
        out[(str(row["relative_file"]), str(row["variable"]))] = row
    return out


def dynamic_complete_coverage(dynamic_catalog_rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid_rows = [row for row in dynamic_catalog_rows if source_status(row) == "ok"]
    starts = [str(row["start_yyyymm"]) for row in valid_rows]
    ends = [str(row["end_yyyymm"]) for row in valid_rows]
    latest_start = max(starts, key=lambda value: yyyymm_to_key(value) or (0, 0)) if starts else None
    earliest_end = min(ends, key=lambda value: yyyymm_to_key(value) or (9999, 99)) if ends else None
    return {
        "valid_dynamic_source_count": len(valid_rows),
        "dynamic_source_count": len(dynamic_catalog_rows),
        "complete_dynamic_source_start": latest_start,
        "complete_dynamic_source_end": earliest_end,
        "first_valid_anchor_after_11_month_lookback": shift_yyyymm(latest_start, 11) if latest_start else None,
        "limiting_start_sources": [
            row["source_name"] for row in valid_rows if latest_start and row.get("start_yyyymm") == latest_start
        ],
        "limiting_end_sources": [
            row["source_name"] for row in valid_rows if earliest_end and row.get("end_yyyymm") == earliest_end
        ],
    }


def main() -> int:
    args = parse_args()
    cfg = load_pipeline_config(args.config_dir)
    out_dir = args.output_dir or (resolve_output_root(cfg) / "audits" / "feature_date_inventory")
    ensure_dir(out_dir)

    created_at = iso_now()
    target_calendar = read_target_calendar(cfg)
    target_path = get_target_netcdf_path(cfg)
    dynamic_catalog = build_dynamic_source_catalog(cfg)
    static_catalog = build_static_source_catalog(cfg)
    static_validation = validate_static_source_catalog(static_catalog, cfg)
    dynamic_rows = dynamic_catalog.to_dict("records")
    static_rows = static_catalog.to_dict("records")
    dyn_by_key = dynamic_source_map(dynamic_rows)
    static_by_key = static_source_map(static_rows)
    dynamic_coverage = dynamic_complete_coverage(dynamic_rows)

    source_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []

    target_first = str(target_calendar["yyyymm"].min()) if len(target_calendar) else None
    target_last = str(target_calendar["yyyymm"].max()) if len(target_calendar) else None
    source_rows.append(
        {
            "created_at_utc": created_at,
            "feature_group": "target",
            "source_name": "target_burned_area",
            "source_family": "target_label",
            "relative_file": str(Path(str(cfg.global_config["paths"].get("target_netcdf_relative_path")))),
            "variable": "burned_area",
            "temporal_type": "monthly",
            "start_yyyymm": target_first,
            "end_yyyymm": target_last,
            "calendar_count": int(len(target_calendar)),
            "file_exists": bool(target_path.exists()),
            "variable_exists": True,
            "shape_compatible": None,
            "status": "ok" if len(target_calendar) else "missing_or_invalid",
            "notes": "Raw target label calendar from NetCDF band coordinate.",
        }
    )
    feature_rows.append(
        {
            "created_at_utc": created_at,
            "feature_group": "target",
            "feature_name": "burned_area_target_label",
            "model_feature_status": "target_not_input_feature",
            "source_name": "target_burned_area",
            "source_family": "target_label",
            "relative_file": str(Path(str(cfg.global_config["paths"].get("target_netcdf_relative_path")))),
            "variable": "burned_area",
            "temporal_type": "monthly",
            "start_yyyymm": target_first,
            "end_yyyymm": target_last,
            "effective_first_valid_anchor_yyyymm": None,
            "calendar_count": int(len(target_calendar)),
            "status": "ok" if len(target_calendar) else "missing_or_invalid",
            "notes": "Prediction target. Not used as an input feature for the same target month.",
        }
    )

    for row in dynamic_rows:
        source_rows.append(
            {
                "created_at_utc": created_at,
                "feature_group": "dynamic_source",
                "source_name": row.get("source_name"),
                "source_family": row.get("family"),
                "relative_file": row.get("relative_file"),
                "variable": row.get("variable"),
                "temporal_type": "monthly",
                "start_yyyymm": row.get("start_yyyymm"),
                "end_yyyymm": row.get("end_yyyymm"),
                "calendar_count": row.get("calendar_count"),
                "file_exists": row.get("file_exists"),
                "variable_exists": row.get("variable_exists"),
                "shape_compatible": row.get("shape_compatible"),
                "status": source_status(row),
                "notes": (
                    "Limiting start source. "
                    if row.get("source_name") in dynamic_coverage["limiting_start_sources"]
                    else ""
                )
                + (
                    "Limiting end source."
                    if row.get("source_name") in dynamic_coverage["limiting_end_sources"]
                    else ""
                ),
            }
        )

    static_model_feature_names: set[str] = set()
    for source_name, relative_file, variable, categorical in STATIC_SOURCES:
        feature_name = sanitize_feature_name(f"{Path(relative_file).stem}__{variable}")
        static_model_feature_names.add(feature_name)
        row = static_by_key.get((relative_file, variable), {})
        feature_rows.append(
            {
                "created_at_utc": created_at,
                "feature_group": "static_netcdf",
                "feature_name": feature_name,
                "model_feature_status": "input_feature",
                "source_name": source_name,
                "source_family": "static_categorical" if categorical else "static_numeric",
                "relative_file": relative_file,
                "variable": variable,
                "temporal_type": "static",
                "start_yyyymm": "not_time_varying",
                "end_yyyymm": "not_time_varying",
                "effective_first_valid_anchor_yyyymm": "not_time_varying",
                "calendar_count": None,
                "status": "ok"
                if row.get("file_exists") and row.get("variable_exists") and row.get("shape_compatible")
                else "missing_or_invalid",
                "notes": "Static spatial source; no monthly calendar.",
            }
        )
        source_rows.append(
            {
                "created_at_utc": created_at,
                "feature_group": "static_source",
                "source_name": source_name,
                "source_family": "static_categorical" if categorical else "static_numeric",
                "relative_file": relative_file,
                "variable": variable,
                "temporal_type": "static",
                "start_yyyymm": "not_time_varying",
                "end_yyyymm": "not_time_varying",
                "calendar_count": None,
                "file_exists": row.get("file_exists"),
                "variable_exists": row.get("variable_exists"),
                "shape_compatible": row.get("shape_compatible"),
                "status": "ok"
                if row.get("file_exists") and row.get("variable_exists") and row.get("shape_compatible")
                else "missing_or_invalid",
                "notes": "Static spatial source; no monthly calendar.",
            }
        )

    dropped = set(dropped_static_history_feature_names())
    kept = set(kept_static_history_feature_names())
    for feature_name in expected_static_history_feature_names():
        if feature_name in static_model_feature_names:
            continue
        feature_rows.append(
            {
                "created_at_utc": created_at,
                "feature_group": "static_history",
                "feature_name": feature_name,
                "model_feature_status": "dropped_from_final_model" if feature_name in dropped else "input_feature",
                "source_name": "target_burn_history" if "prior" in feature_name or "history" in feature_name else "grid_geometry",
                "source_family": "lagged_target_history_or_geometry",
                "relative_file": str(Path(str(cfg.global_config["paths"].get("target_netcdf_relative_path"))))
                if ("prior" in feature_name or "history" in feature_name)
                else "derived_from_grid",
                "variable": "burned_area" if ("prior" in feature_name or "history" in feature_name) else "grid_coordinate",
                "temporal_type": "history_by_season_year" if ("prior" in feature_name or "history" in feature_name) else "static",
                "start_yyyymm": target_first if ("prior" in feature_name or "history" in feature_name) else "not_time_varying",
                "end_yyyymm": "row_cutoff: season_year-1" if ("prior" in feature_name or "history" in feature_name) else "not_time_varying",
                "effective_first_valid_anchor_yyyymm": None,
                "calendar_count": int(len(target_calendar)) if ("prior" in feature_name or "history" in feature_name) else None,
                "status": "ok" if feature_name in kept or feature_name in dropped else "unknown",
                "notes": (
                    "Uses only prior target history before the row season year."
                    if ("prior" in feature_name or "history" in feature_name)
                    else "Derived grid coordinate feature."
                ),
            }
        )

    for dyn_def in expected_dynamic_defs():
        row = dyn_by_key.get(
            (str(dyn_def["source_name"]), str(dyn_def["relative_file"]), str(dyn_def["variable"])),
            {},
        )
        start = row.get("start_yyyymm")
        end = row.get("end_yyyymm")
        first_anchor = shift_yyyymm(str(start), 11) if start else None
        feature_rows.append(
            {
                "created_at_utc": created_at,
                "feature_group": "dynamic_engineered",
                "feature_name": dyn_def["feature_name"],
                "model_feature_status": "input_feature",
                "source_name": dyn_def["source_name"],
                "source_family": dyn_def["source_family"],
                "relative_file": dyn_def["relative_file"],
                "variable": dyn_def["variable"],
                "temporal_type": "monthly_windowed",
                "start_yyyymm": start,
                "end_yyyymm": end,
                "effective_first_valid_anchor_yyyymm": first_anchor,
                "calendar_count": row.get("calendar_count"),
                "status": source_status(row),
                "notes": (
                    "Engineered from monthly source. Effective first valid anchor assumes max 11-month lookback; "
                    "shorter windows may be valid earlier, but the production feature set requires the full schema."
                ),
            }
        )

    feature_rows.append(
        {
            "created_at_utc": created_at,
            "feature_group": "month_category",
            "feature_name": "month_category",
            "model_feature_status": "input_feature",
            "source_name": "months.yaml",
            "source_family": "calendar_encoding",
            "relative_file": "configs/months.yaml",
            "variable": "month_category",
            "temporal_type": "calendar_metadata",
            "start_yyyymm": "not_data_source",
            "end_yyyymm": "not_data_source",
            "effective_first_valid_anchor_yyyymm": "not_data_source",
            "calendar_count": None,
            "status": "ok",
            "notes": "Pair/month categorical indicator, not a raw data source.",
        }
    )

    feature_fieldnames = [
        "created_at_utc",
        "feature_group",
        "feature_name",
        "model_feature_status",
        "source_name",
        "source_family",
        "relative_file",
        "variable",
        "temporal_type",
        "start_yyyymm",
        "end_yyyymm",
        "effective_first_valid_anchor_yyyymm",
        "calendar_count",
        "status",
        "notes",
    ]
    source_fieldnames = [
        "created_at_utc",
        "feature_group",
        "source_name",
        "source_family",
        "relative_file",
        "variable",
        "temporal_type",
        "start_yyyymm",
        "end_yyyymm",
        "calendar_count",
        "file_exists",
        "variable_exists",
        "shape_compatible",
        "status",
        "notes",
    ]
    feature_csv = write_csv(out_dir / "feature_date_inventory.csv", feature_rows, feature_fieldnames)
    source_csv = write_csv(out_dir / "feature_source_date_summary.csv", source_rows, source_fieldnames)
    manifest = {
        "created_at_utc": created_at,
        "output_dir": str(out_dir),
        "feature_date_inventory_csv": str(feature_csv),
        "feature_source_date_summary_csv": str(source_csv),
        "row_counts": {"feature_rows": len(feature_rows), "source_rows": len(source_rows)},
        "dynamic_complete_coverage": dynamic_coverage,
        "target_calendar": {"start_yyyymm": target_first, "end_yyyymm": target_last, "calendar_count": int(len(target_calendar))},
        "static_validation": static_validation,
        "notes": [
            "This is metadata-only and does not build Stage3/Stage4/Stage5 arrays.",
            "Static sources are not time-varying; their start/end are marked not_time_varying.",
            "Dynamic engineered features inherit source start/end from their raw monthly source.",
        ],
    }
    manifest_path = out_dir / "feature_date_inventory_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
