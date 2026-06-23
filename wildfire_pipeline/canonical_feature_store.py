from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from wildfire_pipeline.block_feature_store import build_block4_feature_store, validate_block4_feature_store
from wildfire_pipeline.block4_monthly_burn_cache import (
    block4_monthly_burn_cache_root,
    block4_monthly_burn_path,
    build_block4_monthly_burn_cache,
    validate_block4_monthly_burn_cache,
)
from wildfire_pipeline.block_features import dynamic_block4_anchor_path, static_block4_path
from wildfire_pipeline.block_grouping import (
    candidate_block_col_path,
    candidate_block_id_path,
    candidate_block_row_path,
    shared_block4_root,
)
from wildfire_pipeline.block_labels import (
    block4_month_label_path,
    outside_candidate_positive_block_path,
    validate_block_labels,
)
from wildfire_pipeline.candidate_universe import (
    build_shared_prior_aso_candidate_universe,
    shared_candidate_universe_root,
    validate_universe_year_bundle,
)
from wildfire_pipeline.config import MonthSpec, PipelineConfig, load_pipeline_config
from wildfire_pipeline.dynamic_features import (
    dynamic_anchor_matrix_path,
    dynamic_anchor_root,
    resolve_anchor_specs,
    validate_dynamic_anchor_store,
)
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.path_resolver import resolve_output_root
from wildfire_pipeline.raw_feature_store import build_raw_feature_stores, validate_raw_feature_stores
from wildfire_pipeline.static_features import static_history_matrix_path, static_history_root
from wildfire_pipeline.target_cube import (
    aso_cube_path,
    build_aso_cube,
    build_fireseason_cube,
    fireseason_cube_path,
    shared_target_root,
    validate_aso_cube_metadata,
    validate_fireseason_cube_metadata,
)
from wildfire_pipeline.target_labels import build_month_label_sidecars, validate_month_label_sidecars


FIRESEASON_MONTH_IDS = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]


def season_years_from_arg(config: PipelineConfig, season_years: Iterable[int] | None = None) -> list[int]:
    if season_years is None:
        start, end = config.global_config["years"]["build_years"]
        return list(range(int(start), int(end) + 1))
    years = [int(year) for year in season_years]
    if len(years) == 2 and years[0] < years[1] and (years[1] - years[0]) > 1:
        return list(range(years[0], years[1] + 1))
    return years


def canonical_feature_root(config: PipelineConfig | None = None) -> Path:
    cfg = config or load_pipeline_config()
    root_name = str(
        cfg.global_config["paths"].get("canonical_monthly_feature_root", "canonical_monthly_feature_store_v1")
    )
    return resolve_output_root(cfg) / root_name


def canonical_month_views_root(config: PipelineConfig | None = None) -> Path:
    return canonical_feature_root(config) / "month_views"


def canonical_drift_root(config: PipelineConfig | None = None) -> Path:
    return canonical_feature_root(config) / "drift"


def canonical_audit_root(config: PipelineConfig | None = None) -> Path:
    return canonical_feature_root(config) / "audits"


def resolve_month_specs(config: PipelineConfig, months: list[str] | None = None) -> list[MonthSpec]:
    if months:
        return config.resolve_requested_months(months)
    return [config.get_month_spec(month_id) for month_id in FIRESEASON_MONTH_IDS]


def _split_name(config: PipelineConfig, season_year: int) -> str:
    train_start, train_end = config.global_config["years"]["train_years"]
    calibration = {int(year) for year in config.global_config["years"]["calibration_years"]}
    test = {int(year) for year in config.global_config["years"]["test_years"]}
    year = int(season_year)
    if int(train_start) <= year <= int(train_end):
        return "train"
    if year in calibration:
        return "calibration"
    if year in test:
        return "test"
    return "other"


def _array_metadata(path: Path, sample_rows: int = 0) -> dict[str, Any]:
    row: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() and path.is_file() else None,
    }
    if not path.exists():
        return row
    try:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        row["shape"] = [int(v) for v in arr.shape]
        row["dtype"] = str(arr.dtype)
        row["ndim"] = int(arr.ndim)
        if sample_rows and arr.ndim >= 1 and arr.size:
            n_rows = int(arr.shape[0])
            take = min(int(sample_rows), n_rows)
            idx = np.linspace(0, n_rows - 1, take, dtype=np.int64) if take else np.array([], dtype=np.int64)
            sample = np.asarray(arr[idx], dtype=np.float32)
            finite = np.isfinite(sample)
            row["sample_rows"] = int(take)
            row["finite_fraction"] = float(finite.mean()) if finite.size else None
            if finite.any():
                values = sample[finite]
                row["sample_mean"] = float(np.mean(values))
                row["sample_std"] = float(np.std(values))
                row["sample_min"] = float(np.min(values))
                row["sample_p50"] = float(np.quantile(values, 0.50))
                row["sample_p95"] = float(np.quantile(values, 0.95))
                row["sample_max"] = float(np.max(values))
    except Exception as exc:
        row["load_error"] = repr(exc)
    return row


def build_canonical_feature_plan(
    config: PipelineConfig | None = None,
    months: list[str] | None = None,
    season_years: Iterable[int] | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    specs = resolve_month_specs(cfg, months)
    years = season_years_from_arg(cfg, season_years)
    anchors = resolve_anchor_specs(cfg, requested_months=[spec.month_id for spec in specs])
    return {
        "schema_version": 1,
        "created_at_utc": timestamp_utc(),
        "output_root": str(resolve_output_root(cfg)),
        "canonical_feature_root": str(canonical_feature_root(cfg)),
        "storage_note": (
            "The canonical root is a lightweight contract/view root. Production-light runs use the "
            "dense block4 monthly burn cache as the reusable parent substrate; full feature runs may "
            "also use shared Stage3/4/5 roots under the same output root."
        ),
        "requested_months": [spec.month_id for spec in specs],
        "season_years": years,
        "anchor_specs": anchors,
        "shared_roots": {
            "target": str(shared_target_root(cfg)),
            "candidate_universe": str(shared_candidate_universe_root(cfg)),
            "static_history": str(static_history_root(cfg)),
            "dynamic_anchor": str(dynamic_anchor_root(cfg)),
            "block4": str(shared_block4_root(cfg)),
            "block4_monthly_burn_cache": str(block4_monthly_burn_cache_root(cfg)),
        },
        "dense_monthly_burn_cache": {
            "root": str(block4_monthly_burn_cache_root(cfg)),
            "default_month_range": "first target band through 2022-12",
            "heavy_arrays_copied_into_month_views": False,
            "purpose": "dense full-domain monthly labels for lagged burn-history channels and visual truth maps",
        },
        "feature_contract": dict(cfg.global_config["feature_contract"]),
        "split_contract": {
            "train_years": list(range(int(cfg.global_config["years"]["train_years"][0]), int(cfg.global_config["years"]["train_years"][1]) + 1)),
            "calibration_years": [int(year) for year in cfg.global_config["years"]["calibration_years"]],
            "test_years": [int(year) for year in cfg.global_config["years"]["test_years"]],
            "test_labels_allowed_for_selection": False,
        },
    }


def write_month_view_manifests(
    config: PipelineConfig | None = None,
    months: list[str] | None = None,
    season_years: Iterable[int] | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    specs = resolve_month_specs(cfg, months)
    years = season_years_from_arg(cfg, season_years)
    ensure_dir(canonical_month_views_root(cfg))
    rows: list[dict[str, Any]] = []
    for year in years:
        for spec in specs:
            view_dir = canonical_month_views_root(cfg) / f"target_month_{int(spec.target_month_number):02d}" / f"season_year_{int(year)}"
            ensure_dir(view_dir)
            target_calendar_year = int(year) + int(spec.target_calendar_year_offset_from_season_year)
            target_calendar_month = int(spec.target_month_number)
            manifest = {
                "schema_version": 1,
                "created_at_utc": timestamp_utc(),
                "season_year": int(year),
                "split": _split_name(cfg, int(year)),
                "month_id": spec.month_id,
                "month_name": spec.month_name,
                "target_month": int(spec.target_month_number),
                "target_calendar_year_offset_from_season_year": int(spec.target_calendar_year_offset_from_season_year),
                "target_calendar_year": target_calendar_year,
                "target_calendar_month": target_calendar_month,
                "anchor_month": int(spec.anchor_month),
                "anchor_calendar_year_offset_from_season_year": int(spec.anchor_calendar_year_offset_from_season_year),
                "month_category": float(spec.month_category),
                "arrays": {
                    "candidate_block_id": str(candidate_block_id_path(cfg, int(year))),
                    "candidate_block_row": str(candidate_block_row_path(cfg, int(year))),
                    "candidate_block_col": str(candidate_block_col_path(cfg, int(year))),
                    "x_static_block4": str(static_block4_path(cfg, int(year))),
                    "x_dynamic_block4_anchor": str(dynamic_block4_anchor_path(cfg, int(year), int(spec.anchor_month))),
                    "y_block4": str(block4_month_label_path(cfg, int(year), spec)),
                    "outside_candidate_positive_blocks": str(outside_candidate_positive_block_path(cfg, int(year), spec)),
                    "dense_block4_monthly_burn": str(
                        block4_monthly_burn_path(cfg, target_calendar_year, target_calendar_month)
                    ),
                },
                "heavy_arrays_copied": False,
                "view_policy": "manifest-only view over canonical shared arrays and dense block4 monthly burn cache",
            }
            atomic_write_json(view_dir / "month_view_manifest.json", manifest)
            rows.append(
                {
                    "season_year": int(year),
                    "split": manifest["split"],
                    "month_id": spec.month_id,
                    "target_month": int(spec.target_month_number),
                    "anchor_month": int(spec.anchor_month),
                    "view_manifest": str(view_dir / "month_view_manifest.json"),
                }
            )
    atomic_write_csv(pd.DataFrame(rows), canonical_month_views_root(cfg) / "month_view_inventory.csv")
    return {"root": str(canonical_month_views_root(cfg)), "rows": rows}


def validate_canonical_feature_store(
    config: PipelineConfig | None = None,
    months: list[str] | None = None,
    season_years: Iterable[int] | None = None,
    require_exists: bool = False,
    check_stage3: bool = True,
    check_stage4: bool = True,
    check_burn_cache: bool = True,
    check_stage5: bool = True,
    check_block_labels: bool = True,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    specs = resolve_month_specs(cfg, months)
    years = season_years_from_arg(cfg, season_years)
    month_ids = [spec.month_id for spec in specs]
    errors: list[str] = []
    warnings: list[str] = []
    if check_stage3:
        stage3 = {
            "enabled": True,
            "fireseason_cube": validate_fireseason_cube_metadata(config=cfg, require_exists=require_exists),
            "aso_cube": validate_aso_cube_metadata(config=cfg, require_exists=require_exists),
            "candidate_years": [validate_universe_year_bundle(year, cfg, require_exists=require_exists) for year in years],
            "raw_label_sidecars": validate_month_label_sidecars(cfg, requested_pairs=sorted(cfg.pairs), require_exists=False),
        }
    else:
        stage3 = {"enabled": False, "skipped": True, "reason": "not required by this canonical feature-store mode"}
    if check_stage4:
        stage4 = validate_raw_feature_stores(cfg, requested_months=month_ids, season_years=years, require_exists=require_exists)
        stage4["enabled"] = True
    else:
        stage4 = {"enabled": False, "skipped": True, "reason": "not required by this canonical feature-store mode"}
    burn_cache_months = [
        f"{year:04d}-{month:02d}"
        for year in range(2005, 2023)
        for month in range(1, 13)
        if (year, month) <= (2022, 12)
    ]
    if check_burn_cache:
        burn_cache = validate_block4_monthly_burn_cache(cfg, months=burn_cache_months, require_exists=require_exists)
        burn_cache["enabled"] = True
    else:
        burn_cache = {"enabled": False, "skipped": True, "reason": "not required by this canonical feature-store mode"}
    if check_stage5:
        stage5 = validate_block4_feature_store(
            cfg,
            requested_pairs=sorted(cfg.pairs),
            requested_months=month_ids,
            season_years=years,
            require_exists=require_exists,
            require_pair_views=False,
        )
        stage5["enabled"] = True
    else:
        stage5 = {"enabled": False, "skipped": True, "reason": "not required by this canonical feature-store mode"}
    if check_block_labels:
        block_labels = validate_block_labels(cfg, requested_months=month_ids, season_years=years, require_exists=require_exists)
        block_labels["enabled"] = True
    else:
        block_labels = {"enabled": False, "skipped": True, "reason": "labels are supplied by dense block4 monthly burn cache"}
    sections: list[dict[str, Any]] = [burn_cache]
    if check_stage3:
        sections.extend([stage3["fireseason_cube"], stage3["aso_cube"], *stage3["candidate_years"]])
    if check_stage4:
        sections.append(stage4)
    if check_stage5:
        sections.append(stage5)
    if check_block_labels:
        sections.append(block_labels)
    for section in sections:
        errors.extend(str(error) for error in section.get("errors", []))
        warnings.extend(str(warning) for warning in section.get("warnings", []))
    return {
        "ok": not errors,
        "require_exists": bool(require_exists),
        "canonical_feature_root": str(canonical_feature_root(cfg)),
        "requested_months": month_ids,
        "season_years": years,
        "stage3": stage3,
        "stage4": stage4,
        "block4_monthly_burn_cache": burn_cache,
        "stage5": stage5,
        "block_labels": block_labels,
        "errors": errors,
        "warnings": warnings,
    }


def build_drift_profile(
    config: PipelineConfig | None = None,
    months: list[str] | None = None,
    season_years: Iterable[int] | None = None,
    sample_rows: int = 20000,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    specs = resolve_month_specs(cfg, months)
    years = season_years_from_arg(cfg, season_years)
    root = ensure_dir(canonical_drift_root(cfg))
    artifact_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []

    for year in years:
        artifact_rows.extend(
            [
                {"season_year": int(year), "artifact": "candidate_block_id", **_array_metadata(candidate_block_id_path(cfg, int(year)))},
                {"season_year": int(year), "artifact": "candidate_block_row", **_array_metadata(candidate_block_row_path(cfg, int(year)))},
                {"season_year": int(year), "artifact": "candidate_block_col", **_array_metadata(candidate_block_col_path(cfg, int(year)))},
                {"season_year": int(year), "artifact": "static_raw", **_array_metadata(static_history_matrix_path(cfg, int(year)), sample_rows=sample_rows)},
                {"season_year": int(year), "artifact": "static_block4", **_array_metadata(static_block4_path(cfg, int(year)), sample_rows=sample_rows)},
            ]
        )
        feature_rows.append(
            {
                "season_year": int(year),
                "split": _split_name(cfg, int(year)),
                "feature_kind": "static_block4",
                **_array_metadata(static_block4_path(cfg, int(year)), sample_rows=sample_rows),
            }
        )
        for spec in specs:
            cal_year = int(year) + int(spec.target_calendar_year_offset_from_season_year)
            cal_month = int(spec.target_month_number)
            y_path = block4_month_label_path(cfg, int(year), spec)
            outside_path = outside_candidate_positive_block_path(cfg, int(year), spec)
            dyn_raw = dynamic_anchor_matrix_path(cfg, int(year), int(spec.anchor_month))
            dyn_block = dynamic_block4_anchor_path(cfg, int(year), int(spec.anchor_month))
            dense_burn = block4_monthly_burn_path(cfg, cal_year, cal_month)
            artifact_rows.extend(
                [
                    {
                        "season_year": int(year),
                        "month_id": spec.month_id,
                        "target_month": int(spec.target_month_number),
                        "artifact": "dynamic_raw_anchor",
                        **_array_metadata(dyn_raw, sample_rows=sample_rows),
                    },
                    {
                        "season_year": int(year),
                        "month_id": spec.month_id,
                        "target_month": int(spec.target_month_number),
                        "artifact": "dynamic_block4_anchor",
                        **_array_metadata(dyn_block, sample_rows=sample_rows),
                    },
                    {
                        "season_year": int(year),
                        "month_id": spec.month_id,
                        "target_month": int(spec.target_month_number),
                        "artifact": "label_block4",
                        **_array_metadata(y_path),
                    },
                    {
                        "season_year": int(year),
                        "month_id": spec.month_id,
                        "target_month": int(spec.target_month_number),
                        "calendar_year": cal_year,
                        "calendar_month": cal_month,
                        "artifact": "dense_block4_monthly_burn",
                        **_array_metadata(dense_burn, sample_rows=sample_rows),
                    },
                ]
            )
            if y_path.exists():
                y = np.load(y_path, mmap_mode="r", allow_pickle=False)
                outside = np.load(outside_path, mmap_mode="r", allow_pickle=False) if outside_path.exists() else np.array([], dtype=np.int32)
                positives = int(np.asarray(y).sum(dtype=np.uint64))
                candidate_rows = int(y.shape[0])
                full_domain_positives = positives + int(outside.shape[0])
                label_rows.append(
                    {
                        "season_year": int(year),
                        "split": _split_name(cfg, int(year)),
                        "month_id": spec.month_id,
                        "target_month": int(spec.target_month_number),
                        "candidate_rows": candidate_rows,
                        "candidate_positive_blocks": positives,
                        "outside_candidate_positive_blocks": int(outside.shape[0]),
                        "full_domain_positive_blocks": full_domain_positives,
                        "candidate_positive_rate": positives / candidate_rows if candidate_rows else None,
                        "candidate_recall_ceiling": positives / full_domain_positives if full_domain_positives else 1.0,
                    }
                )
            feature_rows.append(
                {
                    "season_year": int(year),
                    "split": _split_name(cfg, int(year)),
                    "month_id": spec.month_id,
                    "target_month": int(spec.target_month_number),
                    "feature_kind": "dynamic_block4_anchor",
                    **_array_metadata(dyn_block, sample_rows=sample_rows),
                }
            )

    artifact_csv = atomic_write_csv(pd.DataFrame(artifact_rows), root / "canonical_artifact_inventory.csv")
    label_csv = atomic_write_csv(pd.DataFrame(label_rows), root / "canonical_label_profile.csv")
    feature_csv = atomic_write_csv(pd.DataFrame(feature_rows), root / "canonical_feature_distribution_profile.csv")
    manifest = {
        "schema_version": 1,
        "created_at_utc": timestamp_utc(),
        "profile_root": str(root),
        "requested_months": [spec.month_id for spec in specs],
        "season_years": years,
        "sample_rows": int(sample_rows),
        "outputs": {
            "artifact_inventory": str(artifact_csv),
            "label_profile": str(label_csv),
            "feature_distribution_profile": str(feature_csv),
        },
        "drift_comparison_thresholds": {
            "candidate_positive_rate_abs_change": 0.002,
            "candidate_recall_ceiling_abs_change": 0.02,
            "sample_mean_shift_std_units": 3.0,
            "finite_fraction_abs_change": 0.01,
        },
    }
    atomic_write_json(root / "canonical_drift_profile_manifest.json", manifest)
    return manifest


def build_canonical_feature_store(
    config: PipelineConfig | None = None,
    months: list[str] | None = None,
    season_years: Iterable[int] | None = None,
    build_stage3: bool = True,
    build_stage4: bool = True,
    build_burn_cache: bool = True,
    build_stage5: bool = True,
    build_views: bool = True,
    build_drift: bool = True,
    force: bool = False,
    execute: bool = False,
    workers: int | None = None,
    burn_cache_workers: int | None = None,
    dynamic_source_workers: int | None = None,
    dynamic_assembly_workers: int | None = None,
    block_workers: int | None = None,
    sample_rows: int = 20000,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    specs = resolve_month_specs(cfg, months)
    years = season_years_from_arg(cfg, season_years)
    month_ids = [spec.month_id for spec in specs]
    plan = build_canonical_feature_plan(cfg, months=month_ids, season_years=years)
    if not execute:
        return {"execute": False, "plan": plan}

    ensure_dir(canonical_feature_root(cfg))
    atomic_write_json(canonical_feature_root(cfg) / "canonical_feature_store_plan.json", plan)
    result: dict[str, Any] = {
        "execute": True,
        "created_at_utc": timestamp_utc(),
        "canonical_feature_root": str(canonical_feature_root(cfg)),
        "requested_months": month_ids,
        "season_years": years,
    }

    if build_stage3:
        result["stage3"] = {
            "fireseason_cube": build_fireseason_cube(cfg, force=force, execute=True, workers=workers),
            "aso_cube": build_aso_cube(cfg, force=force, execute=True, workers=workers),
            "candidate_universe": build_shared_prior_aso_candidate_universe(cfg, force=force, execute=True),
            "raw_label_sidecars": build_month_label_sidecars(cfg, requested_pairs=sorted(cfg.pairs), force=force, execute=True),
        }
    if build_stage4:
        if dynamic_source_workers is not None:
            import os

            os.environ["WILDFIRE_DYNAMIC_SOURCE_WORKERS"] = str(max(1, int(dynamic_source_workers)))
        if dynamic_assembly_workers is not None:
            import os

            os.environ["WILDFIRE_DYNAMIC_ASSEMBLY_WORKERS"] = str(max(1, int(dynamic_assembly_workers)))
        result["stage4"] = build_raw_feature_stores(
            cfg,
            requested_months=month_ids,
            season_years=years,
            build_static=True,
            build_dynamic=True,
            force=force,
            execute=True,
            workers=workers,
        )
    if build_burn_cache:
        result["block4_monthly_burn_cache"] = build_block4_monthly_burn_cache(
            cfg,
            start_month=None,
            end_month="2022-12",
            workers=burn_cache_workers if burn_cache_workers is not None else (workers if workers is not None else 4),
            force=force,
            execute=True,
        )
    if build_stage5:
        result["stage5"] = build_block4_feature_store(
            cfg,
            requested_pairs=sorted(cfg.pairs),
            requested_months=month_ids,
            season_years=years,
            build_grouping=True,
            build_static=True,
            build_dynamic=True,
            build_labels=True,
            build_pair_views=False,
            force=force,
            execute=True,
            workers=block_workers if block_workers is not None else workers,
        )
    if build_views:
        result["month_views"] = write_month_view_manifests(cfg, months=month_ids, season_years=years)
    validation = validate_canonical_feature_store(
        cfg,
        months=month_ids,
        season_years=years,
        require_exists=True,
        check_stage3=build_stage3,
        check_stage4=build_stage4,
        check_burn_cache=build_burn_cache,
        check_stage5=build_stage5,
        check_block_labels=build_stage5,
    )
    result["validation"] = validation
    atomic_write_json(canonical_audit_root(cfg) / "canonical_feature_store_validation.json", validation)
    if build_drift:
        result["drift_profile"] = build_drift_profile(cfg, months=month_ids, season_years=years, sample_rows=sample_rows)
    atomic_write_json(canonical_feature_root(cfg) / "canonical_feature_store_manifest.json", result)
    return result
