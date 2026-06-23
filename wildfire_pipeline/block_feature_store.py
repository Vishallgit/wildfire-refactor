from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.block_features import (
    block4_schema_path,
    build_shared_block_features,
    dynamic_block4_anchor_path,
    expected_block_feature_schema,
    static_block4_path,
    validate_shared_block_features,
    write_block4_schema,
)
from wildfire_pipeline.block_grouping import (
    block4_audit_root,
    build_block4_grouping_store,
    candidate_block_col_path,
    candidate_block_id_path,
    candidate_block_row_path,
    shared_block4_root,
    validate_block4_grouping_store,
)
from wildfire_pipeline.block_labels import (
    block4_month_label_path,
    build_block_labels,
    validate_block_labels,
)
from wildfire_pipeline.candidate_universe import shared_candidate_universe_root, validate_shared_candidate_universe, validate_universe_year_bundle
from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.dynamic_features import resolve_anchor_specs, validate_dynamic_anchor_store
from wildfire_pipeline.io_utils import atomic_save_npy, atomic_write_csv, atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.path_resolver import resolve_output_root
from wildfire_pipeline.static_features import validate_static_history_store
from wildfire_pipeline.target_cube import fireseason_cube_path, validate_fireseason_cube_metadata


PAIR_ORDER = ["augsep", "octnov", "decjan", "febmar", "aprmay", "junjul"]
FIRESEASON_MONTH_IDS = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]


def _season_years(config: PipelineConfig, season_years: list[int] | tuple[int, ...] | range | None = None) -> list[int]:
    if season_years is None:
        start, end = config.global_config["years"]["build_years"]
        return list(range(int(start), int(end) + 1))
    years = [int(y) for y in season_years]
    if len(years) == 2 and years[0] < years[1] and max(years) - min(years) > 1:
        return list(range(years[0], years[1] + 1))
    return years


def _pair_ids(config: PipelineConfig, requested_pairs: list[str] | None = None) -> list[str]:
    if requested_pairs:
        pairs = [str(pair).lower() for pair in requested_pairs]
    else:
        pairs = PAIR_ORDER
    for pair in pairs:
        config.get_pair_spec(pair)
    return pairs


def _month_ids_for_request(
    config: PipelineConfig,
    requested_pairs: list[str] | None = None,
    requested_months: list[str] | None = None,
) -> list[str]:
    if requested_months:
        return [config.get_month_spec(month).month_id for month in requested_months]
    pairs = _pair_ids(config, requested_pairs)
    months: list[str] = []
    for pair in pairs:
        months.extend(config.get_pair_spec(pair).months)
    return [month for month in FIRESEASON_MONTH_IDS if month in set(months)]


def _pair_root(config: PipelineConfig, pair_id: str) -> Path:
    pair = config.get_pair_spec(pair_id)
    root = Path(pair.roots["block4_feature_root"])
    return root if root.is_absolute() else resolve_output_root(config) / root


def _safe_link_or_copy(src: Path, dst: Path, force: bool = False) -> str:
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


def _pair_title(config: PipelineConfig, pair_id: str) -> str:
    return "".join(config.get_month_spec(month).month_name for month in config.get_pair_spec(pair_id).months)


def _split_name(config: PipelineConfig, year: int) -> str:
    train_start, train_end = config.global_config["years"]["train_years"]
    cal_years = set(int(x) for x in config.global_config["years"]["calibration_years"])
    test_years = set(int(x) for x in config.global_config["years"]["test_years"])
    if int(train_start) <= int(year) <= int(train_end):
        return "train"
    if int(year) in cal_years:
        return "calibration"
    if int(year) in test_years:
        return "test"
    return "other"


def build_block4_feature_plan(
    config: PipelineConfig | None = None,
    requested_pairs: list[str] | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    pairs = _pair_ids(cfg, requested_pairs)
    months = _month_ids_for_request(cfg, requested_pairs=pairs, requested_months=requested_months)
    anchors = resolve_anchor_specs(cfg, requested_months=months)
    schema = expected_block_feature_schema(cfg)
    candidate_rows = [validate_universe_year_bundle(year, cfg, require_exists=False) for year in years]
    static_raw = validate_static_history_store(cfg, years, require_exists=False)
    dynamic_raw = validate_dynamic_anchor_store(cfg, requested_months=months, season_years=years, require_exists=False)
    shared_rows = []
    for year in years:
        shared_rows.append(
            {
                "season_year": year,
                "grouping_dir": str(shared_block4_root(cfg) / f"season_year_{year}"),
                "candidate_block_id": str(candidate_block_id_path(cfg, year)),
                "static_block": str(static_block4_path(cfg, year)),
                "labels_dir": str(shared_block4_root(cfg) / f"season_year_{year}" / "labels"),
            }
        )
    dynamic_rows = [
        {
            "season_year": year,
            "anchor_month": int(anchor["anchor_month"]),
            "path": str(dynamic_block4_anchor_path(cfg, year, int(anchor["anchor_month"]))),
            "target_months": list(anchor["target_months_that_use_this_anchor"]),
        }
        for year in years
        for anchor in anchors
    ]
    return {
        "output_root": str(resolve_output_root(cfg)),
        "warning": "Local output roots such as /home/ubuntu/model_outputs may be lost after Lambda restart; never write outputs under operational-seasonal.",
        "requested_pairs": pairs,
        "requested_months": months,
        "season_years": years,
        "anchor_specs": anchors,
        "shared_block4_root": str(shared_block4_root(cfg)),
        "pair_compatibility_roots": {pair: str(_pair_root(cfg, pair)) for pair in pairs},
        "stage3": {
            "candidate_universe_root": str(shared_candidate_universe_root(cfg)),
            "fireseason_cube": str(fireseason_cube_path(cfg)),
            "candidate_year_bundles_existing": sum(1 for row in candidate_rows if row.get("exists")),
            "candidate_year_bundles_total": len(candidate_rows),
        },
        "stage4": {
            "static_raw_ok": bool(static_raw["ok"]),
            "dynamic_raw_ok": bool(dynamic_raw["ok"]),
            "static_raw_warnings": len(static_raw.get("warnings", [])),
            "dynamic_raw_warnings": len(dynamic_raw.get("warnings", [])),
        },
        "feature_contract": {
            "static_block_features": schema["n_static_block_features"],
            "dynamic_block_features": schema["n_dynamic_block_features"],
            "month_category_features": 1,
            "final_model_features": schema["n_model_features_with_month_category"],
            "label_validation_source": "full burned cube aggregated to block4",
        },
        "expected_shared_paths": shared_rows,
        "expected_dynamic_paths": dynamic_rows,
    }


def write_block4_feature_plan(path: str | Path, plan: dict[str, Any]) -> Path:
    return atomic_write_json(path, plan)


def build_pair_compatibility_view(
    config: PipelineConfig | None,
    pair_id: str,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    pair = cfg.get_pair_spec(pair_id)
    years = _season_years(cfg, season_years)
    root = _pair_root(cfg, pair_id)
    pair_months = [cfg.get_month_spec(month) for month in pair.months]
    anchors = resolve_anchor_specs(cfg, requested_months=[month.month_id for month in pair_months])
    if not execute:
        return {"execute": False, "pair_id": pair_id, "root": str(root), "season_years": years, "months": [m.month_id for m in pair_months]}
    ensure_dir(root / "feature_store")
    ensure_dir(root / "audits")
    schema = expected_block_feature_schema(cfg)
    pair_schema = dict(schema)
    pair_schema["pair_id"] = pair_id
    pair_schema["months"] = [m.month_id for m in pair_months]
    atomic_write_json(root / "block4_feature_schema.json", pair_schema)
    year_rows = []
    domain_rows = []
    for year in years:
        dst_year = root / "feature_store" / f"target_year_{year}"
        ensure_dir(dst_year)
        link_rows = []
        for src, name in [
            (candidate_block_id_path(cfg, year), "candidate_block_id_int32.npy"),
            (candidate_block_row_path(cfg, year), "candidate_block_row_uint16.npy"),
            (candidate_block_col_path(cfg, year), "candidate_block_col_uint16.npy"),
            (static_block4_path(cfg, year), "x_static_block4_float32.npy"),
        ]:
            link_rows.append({"name": name, "method": _safe_link_or_copy(src, dst_year / name, force=force), "source": str(src)})
        for anchor in anchors:
            anchor_month = int(anchor["anchor_month"])
            src = dynamic_block4_anchor_path(cfg, year, anchor_month)
            dst = dst_year / f"anchor_month_{anchor_month:02d}" / "x_dynamic_block4_anchor_float32.npy"
            link_rows.append({"name": f"anchor_month_{anchor_month:02d}", "method": _safe_link_or_copy(src, dst, force=force), "source": str(src)})
        label_arrays = []
        for month in pair_months:
            src = block4_month_label_path(cfg, year, month)
            dst = dst_year / f"y_{month.month_name}_uint8.npy"
            link_rows.append({"name": dst.name, "method": _safe_link_or_copy(src, dst, force=force), "source": str(src)})
            y = np.load(src, mmap_mode="r", allow_pickle=False)
            label_arrays.append(np.asarray(y, dtype=np.uint8))
            domain_rows.append(
                {
                    "pair_id": pair_id,
                    "target_year": year,
                    "split": _split_name(cfg, year),
                    "label_name": month.month_name,
                    "candidate_units": int(y.shape[0]),
                    "candidate_positive_units": int(np.asarray(y).sum(dtype=np.uint64)),
                }
            )
        pair_y = np.bitwise_or.reduce(label_arrays).astype(np.uint8, copy=False)
        pair_title = _pair_title(cfg, pair_id)
        atomic_save_npy(dst_year / f"y_{pair_title}_uint8.npy", pair_y)
        domain_rows.append(
            {
                "pair_id": pair_id,
                "target_year": year,
                "split": _split_name(cfg, year),
                "label_name": pair_title,
                "candidate_units": int(pair_y.shape[0]),
                "candidate_positive_units": int(pair_y.sum(dtype=np.uint64)),
            }
        )
        manifest = {
            "created_at_utc": timestamp_utc(),
            "pair_id": pair_id,
            "season_year": year,
            "target_year": year,
            "shared_block4_root": str(shared_block4_root(cfg)),
            "link_rows": link_rows,
            "n_candidate_blocks": int(pair_y.shape[0]),
            "code_stage": "stage5_pair_compatibility_view",
        }
        atomic_write_json(dst_year / "block4_pair_view_manifest.json", manifest)
        year_rows.append(manifest)
    domain = pd.DataFrame(domain_rows)
    atomic_write_csv(domain, root / f"block4_domain_summary_{pair_id}.csv")
    split = (
        domain.groupby(["split", "label_name"], as_index=False)
        .agg(candidate_units=("candidate_units", "sum"), candidate_positive_units=("candidate_positive_units", "sum"))
        .sort_values(["split", "label_name"])
    )
    atomic_write_csv(split, root / f"block4_domain_summary_by_split_{pair_id}.csv")
    validation = validate_pair_compatibility_view(cfg, pair_id, years, require_exists=True)
    atomic_write_csv(pd.DataFrame(validation["year_rows"]), root / "audits" / "block4_feature_store_validation.csv")
    atomic_write_json(root / "manifest.json", {"created_at_utc": timestamp_utc(), "pair_id": pair_id, "year_rows": year_rows})
    return {"execute": True, "pair_id": pair_id, "root": str(root), "year_rows": year_rows, "validation": validation}


def validate_pair_compatibility_view(
    config: PipelineConfig,
    pair_id: str,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    years = _season_years(config, season_years)
    root = _pair_root(config, pair_id)
    pair = config.get_pair_spec(pair_id)
    months = [config.get_month_spec(month) for month in pair.months]
    anchors = resolve_anchor_specs(config, requested_months=[m.month_id for m in months])
    rows = []
    errors = []
    warnings = []
    for year in years:
        year_dir = root / "feature_store" / f"target_year_{year}"
        required = [
            year_dir / "candidate_block_id_int32.npy",
            year_dir / "candidate_block_row_uint16.npy",
            year_dir / "candidate_block_col_uint16.npy",
            year_dir / "x_static_block4_float32.npy",
        ]
        required.extend(year_dir / f"anchor_month_{int(a['anchor_month']):02d}" / "x_dynamic_block4_anchor_float32.npy" for a in anchors)
        required.extend(year_dir / f"y_{m.month_name}_uint8.npy" for m in months)
        required.append(year_dir / f"y_{_pair_title(config, pair_id)}_uint8.npy")
        missing = [str(path) for path in required if not path.exists()]
        row_errors = missing if require_exists else []
        row_warnings = missing if not require_exists else []
        if not missing:
            try:
                ids = np.load(year_dir / "candidate_block_id_int32.npy", mmap_mode="r", allow_pickle=False)
                x_static = np.load(year_dir / "x_static_block4_float32.npy", mmap_mode="r", allow_pickle=False)
                if x_static.shape != (ids.shape[0], 128) or x_static.dtype != np.float32:
                    row_errors.append(f"static block shape/dtype mismatch: {x_static.shape} {x_static.dtype}")
                for anchor in anchors:
                    x_dyn = np.load(year_dir / f"anchor_month_{int(anchor['anchor_month']):02d}" / "x_dynamic_block4_anchor_float32.npy", mmap_mode="r", allow_pickle=False)
                    if x_dyn.shape != (ids.shape[0], 1152) or x_dyn.dtype != np.float32:
                        row_errors.append(f"dynamic block shape/dtype mismatch for anchor {anchor['anchor_month']}: {x_dyn.shape} {x_dyn.dtype}")
                label_arrays = [np.load(year_dir / f"y_{m.month_name}_uint8.npy", mmap_mode="r", allow_pickle=False) for m in months]
                pair_y = np.load(year_dir / f"y_{_pair_title(config, pair_id)}_uint8.npy", mmap_mode="r", allow_pickle=False)
                if np.count_nonzero(np.bitwise_or.reduce([np.asarray(y, dtype=np.uint8) for y in label_arrays]) != np.asarray(pair_y, dtype=np.uint8)) != 0:
                    row_errors.append("pair OR label mismatch")
                n_blocks = int(ids.shape[0])
            except Exception as exc:
                row_errors.append(f"load_error={exc!r}")
                n_blocks = None
        else:
            n_blocks = None
        rows.append({"pair_id": pair_id, "season_year": year, "exists": not missing, "ok": not row_errors, "n_candidate_blocks": n_blocks, "missing_count": len(missing), "errors": ";".join(row_errors), "warnings": ";".join(row_warnings)})
        errors.extend([f"pair={pair_id} season_year={year}: {e}" for e in row_errors])
        warnings.extend([f"pair={pair_id} season_year={year}: {w}" for w in row_warnings])
    return {"pair_id": pair_id, "root": str(root), "ok": not errors, "require_exists": require_exists, "year_rows": rows, "errors": errors, "warnings": warnings}


def build_block4_feature_store(
    config: PipelineConfig | None = None,
    requested_pairs: list[str] | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    build_grouping: bool = True,
    build_static: bool = True,
    build_dynamic: bool = True,
    build_labels: bool = True,
    build_pair_views: bool = True,
    force: bool = False,
    execute: bool = False,
    workers: int | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    pairs = _pair_ids(cfg, requested_pairs)
    months = _month_ids_for_request(cfg, requested_pairs=pairs, requested_months=requested_months)
    if not execute:
        return {
            "execute": False,
            "plan": build_block4_feature_plan(cfg, requested_pairs=pairs, requested_months=months, season_years=years),
            "build_flags": {
                "grouping": build_grouping,
                "static": build_static,
                "dynamic": build_dynamic,
                "labels": build_labels,
                "pair_views": build_pair_views,
            },
        }
    ensure_dir(shared_block4_root(cfg))
    ensure_dir(block4_audit_root(cfg))
    write_block4_schema(cfg)
    result: dict[str, Any] = {"execute": True, "pairs": pairs, "months": months, "season_years": years}
    if build_grouping:
        result["grouping"] = build_block4_grouping_store(cfg, years, force=force, execute=True, workers=workers)
    if build_static or build_dynamic:
        result["features"] = build_shared_block_features(cfg, requested_months=months, season_years=years, build_static=build_static, build_dynamic=build_dynamic, force=force, execute=True, workers=workers)
    if build_labels:
        result["labels"] = build_block_labels(cfg, requested_months=months, season_years=years, force=force, execute=True)
    if build_pair_views:
        result["pair_views"] = [build_pair_compatibility_view(cfg, pair, years, force=force, execute=True) for pair in pairs]
    validation = validate_block4_feature_store(
        cfg,
        requested_pairs=pairs,
        requested_months=months,
        season_years=years,
        require_exists=True,
        require_pair_views=build_pair_views,
    )
    atomic_write_json(shared_block4_root(cfg) / "manifest.json", {"created_at_utc": timestamp_utc(), "result": result, "validation_ok": validation["ok"]})
    return {"result": result, "validation": validation}


def validate_block4_feature_store(
    config: PipelineConfig | None = None,
    requested_pairs: list[str] | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    require_exists: bool = False,
    require_pair_views: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = _season_years(cfg, season_years)
    pairs = _pair_ids(cfg, requested_pairs)
    months = _month_ids_for_request(cfg, requested_pairs=pairs, requested_months=requested_months)
    schema = expected_block_feature_schema(cfg)
    schema_errors = []
    if schema["n_static_block_features"] != 128:
        schema_errors.append("static_block_features != 128")
    if schema["n_dynamic_block_features"] != 1152:
        schema_errors.append("dynamic_block_features != 1152")
    if schema["n_model_features_with_month_category"] != 1281:
        schema_errors.append("final_model_features != 1281")
    stage3 = {
        "fireseason_cube": validate_fireseason_cube_metadata(config=cfg, require_exists=False),
        "candidate_universe": validate_shared_candidate_universe(cfg, require_exists=False),
    }
    stage4 = {
        "static_raw": validate_static_history_store(cfg, years, require_exists=False),
        "dynamic_raw": validate_dynamic_anchor_store(cfg, requested_months=months, season_years=years, require_exists=False),
    }
    grouping = validate_block4_grouping_store(cfg, years, require_exists=require_exists)
    features = validate_shared_block_features(cfg, requested_months=months, season_years=years, require_exists=require_exists)
    labels = validate_block_labels(cfg, requested_months=months, season_years=years, require_exists=require_exists)
    pair_views = [
        validate_pair_compatibility_view(cfg, pair, years, require_exists=require_exists)
        for pair in pairs
    ] if require_pair_views else []
    errors = list(schema_errors)
    warnings = []
    for section in [grouping, features, labels, *pair_views]:
        errors.extend(section.get("errors", []))
        warnings.extend(section.get("warnings", []))
    return {
        "ok": not errors,
        "require_exists": require_exists,
        "require_pair_views": require_pair_views,
        "requested_pairs": pairs,
        "requested_months": months,
        "season_years": years,
        "schema": schema,
        "stage3": stage3,
        "stage4": stage4,
        "grouping": grouping,
        "features": features,
        "labels": labels,
        "pair_views": pair_views,
        "errors": errors,
        "warnings": warnings,
    }


def summarize_block4_outputs(config: PipelineConfig | None = None) -> pd.DataFrame:
    cfg = config or load_pipeline_config()
    rows = [
        {"artifact": "shared_block4_root", "path": str(shared_block4_root(cfg)), "exists": shared_block4_root(cfg).exists()},
        {"artifact": "block4_schema", "path": str(block4_schema_path(cfg)), "exists": block4_schema_path(cfg).exists()},
    ]
    for pair in PAIR_ORDER:
        rows.append({"artifact": f"pair_root_{pair}", "path": str(_pair_root(cfg, pair)), "exists": _pair_root(cfg, pair).exists()})
    return pd.DataFrame(rows)
