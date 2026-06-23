from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from wildfire_pipeline.candidate_universe import shared_candidate_universe_root, validate_universe_year_bundle
from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.dynamic_features import (
    build_dynamic_anchor_store,
    dynamic_anchor_matrix_path,
    dynamic_anchor_root,
    resolve_anchor_specs,
    validate_dynamic_anchor_store,
)
from wildfire_pipeline.feature_engineering import (
    expected_dynamic_feature_names,
    expected_static_history_feature_names,
    validate_dynamic_feature_names,
    validate_static_history_feature_names,
)
from wildfire_pipeline.io_utils import atomic_write_json
from wildfire_pipeline.path_resolver import resolve_output_root
from wildfire_pipeline.static_features import (
    build_static_history_store,
    static_history_matrix_path,
    static_history_root,
    validate_static_history_store,
)


FIRESEASON_MONTH_IDS = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]


def _season_years(config: PipelineConfig, season_years: list[int] | tuple[int, ...] | range | None = None) -> list[int]:
    if season_years is None:
        start, end = config.global_config["years"]["build_years"]
        return list(range(int(start), int(end) + 1))
    years = [int(y) for y in season_years]
    if len(years) == 2 and years[0] < years[1] and max(years) - min(years) > 1:
        return list(range(years[0], years[1] + 1))
    return years


def build_raw_feature_plan(
    config: PipelineConfig | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    anchors = resolve_anchor_specs(cfg, requested_months=requested_months)
    static_features = expected_static_history_feature_names()
    dynamic_features = expected_dynamic_feature_names()
    candidate_rows = []
    for year in years:
        validation = validate_universe_year_bundle(year, cfg, require_exists=False)
        candidate_rows.append(
            {
                "season_year": int(year),
                "candidate_universe_exists": bool(validation.get("exists", False)),
                "candidate_count": validation.get("candidate_count"),
                "candidate_universe_ok": bool(validation.get("ok", False)),
                "candidate_universe_year_dir": str(shared_candidate_universe_root(cfg) / f"season_year_{int(year)}"),
            }
        )
    anchor_rows = []
    for year in years:
        for spec in anchors:
            anchor_year = int(year) + int(spec["anchor_calendar_year_offset_from_season_year"])
            anchor_rows.append(
                {
                    "season_year": int(year),
                    "anchor_month": int(spec["anchor_month"]),
                    "anchor_calendar_year": int(anchor_year),
                    "anchor_yyyymm": f"{anchor_year:04d}-{int(spec['anchor_month']):02d}",
                    "target_months_that_use_this_anchor": list(spec["target_months_that_use_this_anchor"]),
                    "dynamic_matrix_path": str(dynamic_anchor_matrix_path(cfg, year, int(spec["anchor_month"]))),
                }
            )
    return {
        "output_root": str(resolve_output_root(cfg)),
        "warning": "Local output roots such as /home/ubuntu/model_outputs may be lost after Lambda restart; never write outputs under operational-seasonal.",
        "candidate_universe_root": str(shared_candidate_universe_root(cfg)),
        "static_history_root": str(static_history_root(cfg)),
        "dynamic_anchor_root": str(dynamic_anchor_root(cfg)),
        "season_years": years,
        "requested_months": requested_months or FIRESEASON_MONTH_IDS,
        "anchor_specs": anchors,
        "candidate_rows": candidate_rows,
        "anchor_rows": anchor_rows,
        "feature_contract": {
            "n_static_history_features": len(static_features),
            "n_kept_static_history_features": 36,
            "n_dynamic_features": len(dynamic_features),
            "static_schema_validation": validate_static_history_feature_names(static_features),
            "dynamic_schema_validation": validate_dynamic_feature_names(dynamic_features),
            "slope_feature_present": "Slope_nc_Aus_005_slope" in static_features,
        },
        "expected_paths": {
            "static_schema": str(static_history_root(cfg) / "feature_schema_static_history.json"),
            "dynamic_schema": str(dynamic_anchor_root(cfg) / "dynamic_feature_schema.json"),
            "static_matrix_example": str(static_history_matrix_path(cfg, years[0],)) if years else None,
            "dynamic_matrix_example": str(dynamic_anchor_matrix_path(cfg, years[0], anchors[0]["anchor_month"])) if years and anchors else None,
        },
    }


def write_raw_feature_plan(path: str | Path, plan: dict[str, Any]) -> Path:
    return atomic_write_json(path, plan)


def build_raw_feature_stores(
    config: PipelineConfig | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    build_static: bool = True,
    build_dynamic: bool = True,
    force: bool = False,
    execute: bool = False,
    workers: int | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    result: dict[str, Any] = {
        "execute": bool(execute),
        "season_years": years,
        "build_static": bool(build_static),
        "build_dynamic": bool(build_dynamic),
        "static": None,
        "dynamic": None,
    }
    if build_static:
        result["static"] = build_static_history_store(cfg, years, force=force, execute=execute, workers=workers)
    if build_dynamic:
        result["dynamic"] = build_dynamic_anchor_store(
            cfg, requested_months=requested_months, season_years=years, force=force, execute=execute, workers=workers
        )
    return result


def validate_raw_feature_stores(
    config: PipelineConfig | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    static = validate_static_history_store(cfg, years, require_exists=require_exists)
    dynamic = validate_dynamic_anchor_store(cfg, requested_months=requested_months, season_years=years, require_exists=require_exists)
    errors = []
    warnings = []
    for section in [static, dynamic]:
        errors.extend(section.get("errors", []))
        warnings.extend(section.get("warnings", []))
    return {
        "ok": not errors,
        "require_exists": bool(require_exists),
        "season_years": years,
        "requested_months": requested_months or FIRESEASON_MONTH_IDS,
        "static": static,
        "dynamic": dynamic,
        "errors": errors,
        "warnings": warnings,
    }


def summarize_raw_feature_outputs(config: PipelineConfig | None = None) -> pd.DataFrame:
    cfg = config or load_pipeline_config()
    rows = [
        {"artifact": "candidate_universe_root", "path": str(shared_candidate_universe_root(cfg)), "exists": shared_candidate_universe_root(cfg).exists()},
        {"artifact": "static_history_root", "path": str(static_history_root(cfg)), "exists": static_history_root(cfg).exists()},
        {"artifact": "dynamic_anchor_root", "path": str(dynamic_anchor_root(cfg)), "exists": dynamic_anchor_root(cfg).exists()},
    ]
    return pd.DataFrame(rows)
