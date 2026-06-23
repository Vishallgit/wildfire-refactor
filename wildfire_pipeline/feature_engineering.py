from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from wildfire_pipeline.dynamic_catalog import DYNAMIC_SOURCES
from wildfire_pipeline.schema_utils import compare_feature_name_lists
from wildfire_pipeline.static_catalog import STATIC_SOURCES


WINDOWS: dict[str, list[int]] = {
    "anchor": [0],
    "prev1_anchor_2m": [-1, 0],
    "prev2_anchor_3m": [-2, -1, 0],
    "prev5_anchor_6m": [-5, -4, -3, -2, -1, 0],
    "prev11_anchor_12m": [-11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0],
    "growth_prev7_prev2_6m": [-7, -6, -5, -4, -3, -2],
    "dry_prev1_anchor_2m": [-1, 0],
}

DROP_STATIC_FEATURE_NAMES = {"target_year"}


def sanitize_feature_name(value: Any) -> str:
    text = str(value)
    text = re.sub(r"[^0-9a-zA-Z_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        text = "feature"
    if text[0].isdigit():
        text = f"f_{text}"
    return text


def expected_base_history_feature_names() -> list[str]:
    return [
        "lat",
        "lon",
        "row_norm",
        "col_norm",
        "target_year",
        "n_history_years",
        "prior_aso_count",
        "prior_aug_count",
        "prior_sep_count",
        "prior_oct_count",
        "prior_aug_or_oct_count",
        "log1p_prior_aso_count",
        "log1p_prior_aug_count",
        "log1p_prior_sep_count",
        "log1p_prior_oct_count",
        "log1p_prior_aug_or_oct_count",
        "prior_aso_rate_per_month",
        "prior_aug_rate_per_year",
        "prior_sep_rate_per_year",
        "prior_oct_rate_per_year",
        "prior_aug_or_oct_rate_per_year",
    ]


def _static_feature_name(relative_file: str, variable: str) -> str:
    return sanitize_feature_name(f"{Path(relative_file).stem}__{variable}")


def expected_static_netcdf_feature_names() -> list[str]:
    return [_static_feature_name(relative_file, variable) for _name, relative_file, variable, _cat in STATIC_SOURCES]


def expected_static_history_feature_names() -> list[str]:
    return expected_base_history_feature_names() + expected_static_netcdf_feature_names()


def dropped_static_history_feature_names() -> list[str]:
    return sorted(DROP_STATIC_FEATURE_NAMES)


def kept_static_history_feature_names() -> list[str]:
    return [name for name in expected_static_history_feature_names() if name not in DROP_STATIC_FEATURE_NAMES]


def _normalize_dynamic_family(family: str) -> str:
    family = str(family).strip().lower()
    if family == "fuel":
        return "fuel"
    if family in {"stress", "climate_stress"}:
        return "stress"
    if family in {"event", "climate_event", "ignition"}:
        return "event"
    raise ValueError(f"Unknown dynamic family: {family!r}")


def templates_for_family(family: str) -> list[dict[str, Any]]:
    family = _normalize_dynamic_family(family)
    if family == "fuel":
        return [
            {"kind": "stat", "window": "anchor", "stat": "last"},
            {"kind": "stat", "window": "prev1_anchor_2m", "stat": "mean"},
            {"kind": "stat", "window": "prev1_anchor_2m", "stat": "min"},
            {"kind": "stat", "window": "prev1_anchor_2m", "stat": "max"},
            {"kind": "stat", "window": "prev2_anchor_3m", "stat": "mean"},
            {"kind": "stat", "window": "prev2_anchor_3m", "stat": "min"},
            {"kind": "stat", "window": "prev2_anchor_3m", "stat": "max"},
            {"kind": "stat", "window": "prev2_anchor_3m", "stat": "std"},
            {"kind": "stat", "window": "prev5_anchor_6m", "stat": "mean"},
            {"kind": "stat", "window": "prev5_anchor_6m", "stat": "min"},
            {"kind": "stat", "window": "prev5_anchor_6m", "stat": "max"},
            {"kind": "stat", "window": "prev5_anchor_6m", "stat": "std"},
            {"kind": "stat", "window": "prev11_anchor_12m", "stat": "mean"},
            {"kind": "stat", "window": "prev11_anchor_12m", "stat": "min"},
            {"kind": "stat", "window": "prev11_anchor_12m", "stat": "max"},
            {"kind": "stat", "window": "prev11_anchor_12m", "stat": "std"},
            {"kind": "stat", "window": "growth_prev7_prev2_6m", "stat": "mean"},
            {"kind": "stat", "window": "growth_prev7_prev2_6m", "stat": "max"},
            {
                "kind": "contrast",
                "name": "anchor_minus_prev5_anchor_mean",
                "left": ("anchor", "last"),
                "right": ("prev5_anchor_6m", "mean"),
            },
            {
                "kind": "contrast",
                "name": "dry_mean_minus_growth_mean",
                "left": ("dry_prev1_anchor_2m", "mean"),
                "right": ("growth_prev7_prev2_6m", "mean"),
            },
        ]
    if family == "stress":
        return [
            {"kind": "stat", "window": "anchor", "stat": "last"},
            {"kind": "stat", "window": "prev1_anchor_2m", "stat": "mean"},
            {"kind": "stat", "window": "prev1_anchor_2m", "stat": "max"},
            {"kind": "stat", "window": "prev2_anchor_3m", "stat": "mean"},
            {"kind": "stat", "window": "prev2_anchor_3m", "stat": "min"},
            {"kind": "stat", "window": "prev2_anchor_3m", "stat": "max"},
            {"kind": "stat", "window": "prev5_anchor_6m", "stat": "mean"},
            {"kind": "stat", "window": "prev5_anchor_6m", "stat": "min"},
            {"kind": "stat", "window": "prev5_anchor_6m", "stat": "max"},
            {"kind": "stat", "window": "prev11_anchor_12m", "stat": "mean"},
            {"kind": "stat", "window": "prev11_anchor_12m", "stat": "min"},
            {"kind": "stat", "window": "prev11_anchor_12m", "stat": "max"},
            {
                "kind": "contrast",
                "name": "anchor_minus_prev11_anchor_mean",
                "left": ("anchor", "last"),
                "right": ("prev11_anchor_12m", "mean"),
            },
        ]
    if family == "event":
        return [
            {"kind": "stat", "window": "anchor", "stat": "last"},
            {"kind": "stat", "window": "prev1_anchor_2m", "stat": "sum"},
            {"kind": "stat", "window": "prev1_anchor_2m", "stat": "max"},
            {"kind": "stat", "window": "prev2_anchor_3m", "stat": "sum"},
            {"kind": "stat", "window": "prev2_anchor_3m", "stat": "max"},
            {"kind": "stat", "window": "prev5_anchor_6m", "stat": "sum"},
            {"kind": "stat", "window": "prev5_anchor_6m", "stat": "max"},
            {"kind": "stat", "window": "prev11_anchor_12m", "stat": "sum"},
            {"kind": "stat", "window": "prev11_anchor_12m", "stat": "max"},
            {"kind": "stat", "window": "growth_prev7_prev2_6m", "stat": "sum"},
            {"kind": "stat", "window": "dry_prev1_anchor_2m", "stat": "sum"},
            {
                "kind": "contrast",
                "name": "dry_sum_minus_growth_sum",
                "left": ("dry_prev1_anchor_2m", "sum"),
                "right": ("growth_prev7_prev2_6m", "sum"),
            },
        ]
    raise ValueError(f"Unknown dynamic family: {family!r}")


def template_suffix(template: dict[str, Any]) -> str:
    if template["kind"] == "stat":
        return f"{template['window']}__{template['stat']}"
    if template["kind"] == "contrast":
        return str(template["name"])
    raise ValueError(f"Unknown dynamic template: {template!r}")


def expected_dynamic_defs() -> list[dict[str, Any]]:
    defs: list[dict[str, Any]] = []
    col = 0
    for source_name, relative_file, variable, _generated, family in DYNAMIC_SOURCES:
        sanitized_source = sanitize_feature_name(source_name)
        sanitized_variable = sanitize_feature_name(variable)
        prefix = f"{sanitized_source}__{sanitized_variable}"
        for template in templates_for_family(family):
            feature_name = sanitize_feature_name(f"{prefix}__{template_suffix(template)}")
            defs.append(
                {
                    "col": int(col),
                    "feature_name": feature_name,
                    "source_name": sanitized_source,
                    "source_family": _normalize_dynamic_family(family),
                    "relative_file": relative_file,
                    "variable": variable,
                    "template": template,
                }
            )
            col += 1
    return defs


def expected_dynamic_feature_names() -> list[str]:
    return [row["feature_name"] for row in expected_dynamic_defs()]


def expected_dynamic_feature_names_by_source() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for row in expected_dynamic_defs():
        out.setdefault(row["source_name"], []).append(row["feature_name"])
    return out


def validate_static_history_feature_names(feature_names: list[str]) -> dict[str, Any]:
    expected = expected_static_history_feature_names()
    comparison = compare_feature_name_lists(expected, feature_names)
    errors: list[str] = []
    if len(feature_names) != 37:
        errors.append(f"static/history feature count must be 37, got {len(feature_names)}")
    if "target_year" not in feature_names:
        errors.append("static/history schema missing target_year")
    if "Slope_nc_Aus_005_slope" not in feature_names:
        errors.append("static/history schema missing exact slope feature Slope_nc_Aus_005_slope")
    if not comparison["matches"]:
        errors.append(f"static/history feature order mismatch: {comparison['first_mismatch']}")
    return {"ok": not errors, "errors": errors, **comparison}


def validate_dynamic_feature_names(feature_names: list[str]) -> dict[str, Any]:
    expected = expected_dynamic_feature_names()
    comparison = compare_feature_name_lists(expected, feature_names)
    errors: list[str] = []
    if len(feature_names) != 288:
        errors.append(f"dynamic feature count must be 288, got {len(feature_names)}")
    if not comparison["matches"]:
        errors.append(f"dynamic feature order mismatch: {comparison['first_mismatch']}")
    return {"ok": not errors, "errors": errors, **comparison}


def compute_schema_hash(feature_names: list[str]) -> str:
    payload = json.dumps([str(name) for name in feature_names], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def month_from_anchor(anchor_year: int, anchor_month: int, offset: int) -> tuple[int, int]:
    year = int(anchor_year)
    month = int(anchor_month) + int(offset)
    while month < 1:
        month += 12
        year -= 1
    while month > 12:
        month -= 12
        year += 1
    return year, month


def yyyymm(year: int, month: int) -> str:
    return f"{int(year):04d}-{int(month):02d}"


def months_for_window(anchor_year: int, anchor_month: int, window_name: str) -> list[str]:
    return [yyyymm(*month_from_anchor(anchor_year, anchor_month, offset)) for offset in WINDOWS[window_name]]


def months_for_template(anchor_year: int, anchor_month: int, template: dict[str, Any]) -> list[str]:
    if template["kind"] == "stat":
        return months_for_window(anchor_year, anchor_month, template["window"])
    if template["kind"] == "contrast":
        left_window, _left_stat = template["left"]
        right_window, _right_stat = template["right"]
        return months_for_window(anchor_year, anchor_month, left_window) + months_for_window(
            anchor_year, anchor_month, right_window
        )
    raise ValueError(f"Unknown dynamic template: {template!r}")


def required_months_for_dynamic_defs(
    anchor_year: int,
    anchor_month: int,
    dynamic_defs: list[dict[str, Any]] | None = None,
) -> list[str]:
    months: set[str] = set()
    for row in dynamic_defs or expected_dynamic_defs():
        months.update(months_for_template(anchor_year, anchor_month, row["template"]))
    return sorted(months)


def compute_stat(block: np.ndarray, stat: str) -> np.ndarray:
    if block.ndim != 2:
        raise ValueError(f"Expected 2D time-by-candidate block, got {block.shape}")
    if stat == "last":
        return block[-1].astype(np.float32, copy=True)
    all_nan = np.isnan(block).all(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        if stat == "mean":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                out = np.nanmean(block, axis=0).astype(np.float32)
        elif stat == "min":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                out = np.nanmin(block, axis=0).astype(np.float32)
        elif stat == "max":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                out = np.nanmax(block, axis=0).astype(np.float32)
        elif stat == "std":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                out = np.nanstd(block, axis=0).astype(np.float32)
        elif stat == "sum":
            out = np.nansum(block, axis=0).astype(np.float32)
        else:
            raise ValueError(f"Unknown stat: {stat}")
    out[all_nan] = np.nan
    return out


def build_dynamic_source_features(
    values_by_month: np.ndarray,
    required_month_to_pos: dict[str, int],
    anchor_year: int,
    anchor_month: int,
    source_defs: list[dict[str, Any]],
) -> np.ndarray:
    n_rows = int(values_by_month.shape[1])
    out = np.empty((n_rows, len(source_defs)), dtype=np.float32)
    stat_cache: dict[tuple[str, str], np.ndarray] = {}

    def get_stat(window_name: str, stat_name: str) -> np.ndarray:
        key = (window_name, stat_name)
        if key not in stat_cache:
            months = months_for_window(anchor_year, anchor_month, window_name)
            rows = [required_month_to_pos[m] for m in months]
            stat_cache[key] = compute_stat(values_by_month[rows, :], stat_name)
        return stat_cache[key]

    for j, row in enumerate(source_defs):
        template = row["template"]
        if template["kind"] == "stat":
            feature = get_stat(template["window"], template["stat"])
        elif template["kind"] == "contrast":
            left_window, left_stat = template["left"]
            right_window, right_stat = template["right"]
            feature = (get_stat(left_window, left_stat) - get_stat(right_window, right_stat)).astype(
                np.float32, copy=False
            )
        else:
            raise ValueError(f"Unknown dynamic template: {template!r}")
        out[:, j] = feature
    return out

