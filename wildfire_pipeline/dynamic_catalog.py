from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from wildfire_pipeline.netcdf_utils import (
    infer_calendar_month_range,
    inspect_netcdf_variable,
    list_netcdf_variables,
    validate_grid_shape_from_var,
)
from wildfire_pipeline.target_calendar import season_year_to_anchor_date


DYNAMIC_SOURCES = [
    ("fuel_e0", "2.Fuel_data/AWRA-L_e0_monthly_005_Aus.nc", "e0", 20, "fuel"),
    ("fuel_etot", "2.Fuel_data/AWRA-L_etot_monthly_005_Aus.nc", "etot", 20, "fuel"),
    ("fuel_qtot", "2.Fuel_data/AWRA-L_qtot_monthly_005_Aus.nc", "qtot", 20, "fuel"),
    ("fuel_s0", "2.Fuel_data/AWRA-L_s0_monthly_005_Aus.nc", "S0", 20, "fuel"),
    ("fuel_sd", "2.Fuel_data/AWRA-L_sd_monthly_005_Aus.nc", "Sd", 20, "fuel"),
    ("fuel_ss", "2.Fuel_data/AWRA-L_ss_monthly_005_Aus.nc", "SS", 20, "fuel"),
    ("fuel_kndvi", "2.Fuel_data/kNDVI_monthly_005_Aus.nc", "kNDVI", 20, "fuel"),
    ("fuel_ndvi", "2.Fuel_data/NDVI_monthly_005_Aus.nc", "NDVI", 20, "fuel"),
    ("fuel_mag", "2.Fuel_data/mag_monthly_005_Aus.nc", "mag", 20, "fuel"),
    ("fuel_tsp", "2.Fuel_data/tsp_monthly_005_Aus.nc", "tsp", 20, "fuel"),
    # Completed legacy notebooks use 4.Climate_data for climate and lightning sources.
    ("clim_precip", "4.Climate_data/precip_monthly_005_Aus.nc", "precip", 12, "climate_event"),
    ("clim_tmax", "4.Climate_data/tmax_monthly_005_Aus.nc", "tmax", 13, "climate_stress"),
    ("clim_tmin", "4.Climate_data/tmin_monthly_005_Aus.nc", "tmin", 13, "climate_stress"),
    ("clim_vp09", "4.Climate_data/vapourpresh09_monthly_005_Aus.nc", "vapourpres", 13, "climate_stress"),
    ("clim_vp15", "4.Climate_data/vapourpresh15_monthly_005_Aus.nc", "vapourpres", 13, "climate_stress"),
    ("clim_lightning", "4.Climate_data/Llightning_nc_005_Aus.nc", "lightning", 12, "climate_event"),
    ("ign_observed", "3.Ignition_data/Ignitions_monthly_005_Aus.nc", "ignition", 12, "ignition"),
]


def _raw_data_root(config: Any) -> Path:
    global_config = getattr(config, "global_config", config)
    return Path(str(global_config["paths"]["raw_data_root"]))


def expected_dynamic_sources() -> list[dict[str, Any]]:
    return [
        {
            "source_name": source_name,
            "relative_file": relative_file,
            "variable": variable,
            "expected_generated_features": generated,
            "family": family,
        }
        for source_name, relative_file, variable, generated, family in DYNAMIC_SOURCES
    ]


def expected_dynamic_feature_count() -> int:
    return sum(int(row[3]) for row in DYNAMIC_SOURCES)


def _nearby_alternatives(root: Path, relative_file: str, variable: str) -> list[str]:
    filename = Path(relative_file).name
    alternatives: list[str] = []
    for child in sorted(root.iterdir()) if root.exists() else []:
        if not child.is_dir():
            continue
        candidate = child / filename
        if candidate.exists():
            try:
                variables = list_netcdf_variables(candidate)
                if variable in variables:
                    alternatives.append(str(candidate.relative_to(root)))
            except Exception:
                alternatives.append(str(candidate.relative_to(root)))
    return alternatives


def build_dynamic_source_catalog(config: Any) -> pd.DataFrame:
    root = _raw_data_root(config)
    expected_shape = tuple(getattr(config, "global_config", config)["grid"]["raw_grid_shape"])
    rows = []
    for source_name, relative_file, variable, generated, family in DYNAMIC_SOURCES:
        path = root / relative_file
        row = {
            "source_name": source_name,
            "family": family,
            "relative_file": relative_file,
            "path": str(path),
            "variable": variable,
            "expected_generated_features": int(generated),
            "file_exists": path.exists(),
            "variable_exists": False,
            "available_variables": "",
            "shape": "",
            "dtype": "",
            "orientation": "missing_file",
            "shape_compatible": False,
            "calendar_axis": None,
            "calendar_count": 0,
            "start_yyyymm": None,
            "end_yyyymm": None,
            "likely_alternatives": "",
            "notes": "",
        }
        if not path.exists():
            row["likely_alternatives"] = ";".join(_nearby_alternatives(root, relative_file, variable))
        else:
            try:
                variables = list_netcdf_variables(path)
                row["available_variables"] = ",".join(sorted(variables))
                row["variable_exists"] = variable in variables
                if variable in variables:
                    shape_result = validate_grid_shape_from_var(path, variable, expected_shape)
                    var_info = inspect_netcdf_variable(path, variable)
                    cal_info = infer_calendar_month_range(path, variable)
                    row["shape"] = "x".join(str(x) for x in shape_result["shape"])
                    row["dtype"] = var_info.get("dtype", "")
                    row["orientation"] = shape_result["orientation"]
                    row["shape_compatible"] = bool(shape_result["compatible"])
                    row["calendar_axis"] = cal_info["calendar_axis"]
                    row["calendar_count"] = int(cal_info["calendar_count"])
                    row["start_yyyymm"] = cal_info["start_yyyymm"]
                    row["end_yyyymm"] = cal_info["end_yyyymm"]
            except Exception as exc:
                row["notes"] = f"metadata_error={exc}"
        rows.append(row)
    return pd.DataFrame(rows)


def _yyyymm_key(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    year, month = str(value).split("-")
    return int(year), int(month)


def _shift_yyyymm(value: str, delta_months: int) -> str:
    year, month = _yyyymm_key(value) or (0, 0)
    if not year:
        raise ValueError(f"Invalid yyyymm: {value!r}")
    idx = year * 12 + (month - 1) + int(delta_months)
    return f"{idx // 12:04d}-{idx % 12 + 1:02d}"


def _month_range_required(month_specs: Iterable[Any], build_years: Iterable[int]) -> dict[str, Any]:
    required = []
    for month in month_specs:
        for season_year in build_years:
            anchor = season_year_to_anchor_date(int(season_year), month)
            required.append(anchor.yyyymm)
    earliest_anchor = min(required)
    latest_anchor = max(required)
    max_lookback_months = 11
    earliest_source = _shift_yyyymm(earliest_anchor, -max_lookback_months)
    return {
        "required_count": len(required),
        "earliest_required_anchor": earliest_anchor,
        "latest_required_anchor": latest_anchor,
        "earliest_required_source_month": earliest_source,
        "latest_required_source_month": latest_anchor,
        "max_lookback_months_from_anchor": max_lookback_months,
        "required_anchors": sorted(set(required)),
    }


def check_dynamic_calendar_coverage(
    catalog_df: pd.DataFrame,
    month_specs: Iterable[Any],
    build_years: Iterable[int],
) -> dict[str, Any]:
    required = _month_range_required(month_specs, build_years)
    earliest = _yyyymm_key(required["earliest_required_source_month"])
    latest = _yyyymm_key(required["latest_required_source_month"])
    failures = []
    for row in catalog_df.to_dict("records"):
        start = _yyyymm_key(row.get("start_yyyymm"))
        end = _yyyymm_key(row.get("end_yyyymm"))
        ok = bool(start and end and start <= earliest and end >= latest)
        if not ok:
            failures.append(
                {
                    "source_name": row["source_name"],
                    "start_yyyymm": row.get("start_yyyymm"),
                    "end_yyyymm": row.get("end_yyyymm"),
                    "earliest_required_anchor": required["earliest_required_anchor"],
                    "latest_required_anchor": required["latest_required_anchor"],
                    "earliest_required_source_month": required["earliest_required_source_month"],
                    "latest_required_source_month": required["latest_required_source_month"],
                    "max_lookback_months_from_anchor": required["max_lookback_months_from_anchor"],
                }
            )
    return {
        "ok": not failures,
        "earliest_required_anchor": required["earliest_required_anchor"],
        "latest_required_anchor": required["latest_required_anchor"],
        "earliest_required_source_month": required["earliest_required_source_month"],
        "latest_required_source_month": required["latest_required_source_month"],
        "max_lookback_months_from_anchor": required["max_lookback_months_from_anchor"],
        "failures": failures,
    }


def validate_dynamic_source_catalog(catalog_df: pd.DataFrame, config: Any) -> dict[str, Any]:
    missing_files = catalog_df.loc[~catalog_df["file_exists"], "relative_file"].tolist()
    missing_variables = catalog_df.loc[catalog_df["file_exists"] & ~catalog_df["variable_exists"], "source_name"].tolist()
    bad_shapes = catalog_df.loc[catalog_df["variable_exists"] & ~catalog_df["shape_compatible"], "source_name"].tolist()
    feature_count = int(catalog_df["expected_generated_features"].sum())
    build_year_pair = getattr(config, "global_config", config)["years"]["build_years"]
    build_years = range(int(build_year_pair[0]), int(build_year_pair[1]) + 1)
    calendar = check_dynamic_calendar_coverage(catalog_df, config.months.values(), build_years)
    ok = (
        len(catalog_df) == 17
        and feature_count == 288
        and not missing_files
        and not missing_variables
        and not bad_shapes
        and bool(calendar["ok"])
    )
    return {
        "ok": bool(ok),
        "source_count": int(len(catalog_df)),
        "expected_source_count": 17,
        "feature_count": feature_count,
        "expected_feature_count": 288,
        "missing_files": missing_files,
        "missing_variables": missing_variables,
        "bad_shapes": bad_shapes,
        "calendar_coverage": calendar,
        "likely_alternatives": catalog_df.loc[
            catalog_df["likely_alternatives"].astype(str) != "", ["source_name", "likely_alternatives"]
        ].to_dict("records"),
    }
