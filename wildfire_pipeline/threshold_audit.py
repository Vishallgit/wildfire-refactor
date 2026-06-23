from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.alert_packages import validate_alert_packages, write_alert_packages_for_policy
from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.model_store import PAIR_ORDER, monthly_feature_dir, prediction_score_path, resolve_requested_pairs, season_years_from_arg
from wildfire_pipeline.path_resolver import resolve_pair_paths, resolve_output_root
from wildfire_pipeline.resource_utils import print_resource_status
from wildfire_pipeline.threshold_context import build_context_inventory, build_supercell_geometry, validate_context_inventory
from wildfire_pipeline.threshold_learning import (
    POLICY_FAMILIES,
    build_threshold_count_tensors,
    run_all_policy_families,
    threshold_grid_from_config,
    write_threshold_learning_outputs,
)
from wildfire_pipeline.threshold_metrics import (
    EXPECTED_POLICY_METRIC_COLUMNS,
    compute_focus_test_comparison,
    compute_policy_metrics_by_year,
    compute_policy_metrics_combined_by_split,
    compute_single_learn_year_transfer_matrix,
    split_name_for_year,
)


def _audit_paths(config: PipelineConfig, pair_id: str) -> dict[str, Path]:
    root = resolve_pair_paths(pair_id, config)["threshold_audit_root"]
    audits = root / "audits"
    return {
        "root": root,
        "manifest": root / "threshold_audit_manifest.json",
        "audits": audits,
        "alert_packages": root / "alert_packages",
        "context_inventory": audits / "context_inventory_all_years.csv",
        "score_inventory": audits / "score_inventory_all_years.csv",
        "label_validation": audits / "label_validation_vs_burned_cube.csv",
        "threshold_learning_meta": audits / "threshold_learning_meta.csv",
        "threshold_learning_by_supercell": audits / "threshold_learning_by_supercell.csv",
        "policy_metrics_by_year": audits / "policy_metrics_by_year.csv",
        "policy_metrics_combined_by_split": audits / "policy_metrics_combined_by_split.csv",
        "focus_test": audits / "FOCUS_test_2021_2022_policy_comparison.csv",
        "single_transfer": audits / "single_learn_year_transfer_matrix.csv",
        "threshold_tensor_inventory": audits / "threshold_tensor_inventory.csv",
    }


def _requested_months(config: PipelineConfig, pair_id: str, requested_months: list[str] | None = None) -> list[str]:
    pair_months = list(config.get_pair_spec(pair_id).months)
    if requested_months:
        selected = [config.get_month_spec(month).month_id for month in requested_months]
        return [month for month in pair_months if month in selected]
    return pair_months


def _requested_pairs_for_months(config: PipelineConfig, requested_pairs: list[str] | None, requested_months: list[str] | None) -> list[str]:
    pairs = resolve_requested_pairs(config, requested_pairs or PAIR_ORDER)
    if requested_months:
        pair_set = {config.get_month_spec(month).pair_id for month in requested_months}
        pairs = [pair for pair in pairs if pair in pair_set]
    return pairs


def expected_policy_schema(config: PipelineConfig | None = None) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    threshold_info = threshold_grid_from_config(cfg)
    geometry = build_supercell_geometry(cfg)
    return {
        "threshold_labels": threshold_info["labels"],
        "threshold_values_for_apply": [
            "NO_ALERT" if not np.isfinite(v) else float(v)
            for v in threshold_info["apply_values"]
        ],
        "objective": threshold_info["objective"],
        "policy_families": POLICY_FAMILIES,
        "leakage_deployable_flags": {
            "all_years_oracle": {"leakage_flag": "diagnostic_leaky_all_years", "deployable": False},
            "learn_2010_2018_apply_all": {"leakage_flag": "train_only_threshold_learning", "deployable": True},
            "learn_2019_2020_apply_all": {"leakage_flag": "calibration_only_threshold_learning", "deployable": True},
            "learn_2010_2020_apply_all": {"leakage_flag": "train_plus_calibration_threshold_learning", "deployable": True},
            "leave_one_year_out": {"leakage_flag": "diagnostic_leave_one_year_out_may_use_future_or_test_labels", "deployable": False},
            "rolling_past_years": {"leakage_flag": "past_years_only", "deployable": True},
            "single_learn_year_transfer": {"leakage_flag": "diagnostic_single_year_transfer", "deployable": False},
        },
        "supercell_geometry": {
            "super_block_h": geometry["super_block_h"],
            "super_block_w": geometry["super_block_w"],
            "block_grid_shape": [geometry["block_h"], geometry["block_w"]],
            "supercell_grid_shape": [geometry["super_rows"], geometry["super_cols"]],
            "n_supercells": geometry["n_supercells"],
            "physical_patch_raw_cells": geometry["physical_patch_raw_cells"],
        },
        "metric_columns": EXPECTED_POLICY_METRIC_COLUMNS,
    }


def build_threshold_audit_plan(
    config: PipelineConfig | None = None,
    requested_pairs: list[str] | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = season_years_from_arg(cfg, season_years)
    pairs = _requested_pairs_for_months(cfg, requested_pairs, requested_months)
    threshold_info = threshold_grid_from_config(cfg)
    geometry = build_supercell_geometry(cfg)
    plan = {
        "output_root": str(resolve_output_root(cfg)),
        "warning": "Local output roots such as /home/ubuntu/model_outputs may be lost after Lambda restart; never write outputs under operational-seasonal.",
        "requested_pairs": pairs,
        "requested_months": requested_months or [month for pair in pairs for month in cfg.get_pair_spec(pair).months],
        "season_years": years,
        "threshold_grid": threshold_info["labels"],
        "objective": threshold_info["objective"],
        "policy_families": POLICY_FAMILIES,
        "supercell": {
            "super_block_h": geometry["super_block_h"],
            "super_block_w": geometry["super_block_w"],
            "physical_patch_raw_cells": geometry["physical_patch_raw_cells"],
            "n_supercells": geometry["n_supercells"],
        },
        "pairs": {},
    }
    for pair in pairs:
        paths = _audit_paths(cfg, pair)
        model_paths = resolve_pair_paths(pair, cfg)
        months = _requested_months(cfg, pair, requested_months)
        missing_scores = []
        for year in years:
            for month in months:
                score_path = prediction_score_path(cfg, pair, year, month)
                if not score_path.exists():
                    missing_scores.append(str(score_path))
        plan["pairs"][pair] = {
            "months": months,
            "threshold_audit_root": str(paths["root"]),
            "stage5_block4_root": str(model_paths["block4_feature_root"]),
            "stage6_model_root": str(model_paths["model_root"]),
            "prediction_root": str(model_paths["prediction_root"]),
            "expected_manifest": str(paths["manifest"]),
            "missing_score_count": len(missing_scores),
            "example_missing_score": missing_scores[0] if missing_scores else None,
        }
    return plan


def _complete_outputs_exist(paths: dict[str, Path]) -> bool:
    required = [
        "manifest",
        "context_inventory",
        "score_inventory",
        "label_validation",
        "threshold_learning_meta",
        "threshold_learning_by_supercell",
        "policy_metrics_by_year",
        "policy_metrics_combined_by_split",
        "focus_test",
        "single_transfer",
        "threshold_tensor_inventory",
    ]
    return all(paths[key].exists() for key in required)


def run_threshold_audit(
    config: PipelineConfig | None,
    pair_id: str,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    force: bool = False,
    execute: bool = False,
    objective: str = "candidate_f1",
    save_alert_packages: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = season_years_from_arg(cfg, season_years)
    months = _requested_months(cfg, pair_id, requested_months)
    paths = _audit_paths(cfg, pair_id)
    plan = build_threshold_audit_plan(cfg, requested_pairs=[pair_id], requested_months=months, season_years=years)
    if not execute:
        return {"execute": False, "pair_id": pair_id, "plan": plan["pairs"][pair_id], "months": months, "season_years": years}
    if _complete_outputs_exist(paths) and not force:
        return {"execute": True, "pair_id": pair_id, "status": "reused_existing_outputs", "root": str(paths["root"])}
    missing_scores = [
        prediction_score_path(cfg, pair_id, year, month)
        for year in years
        for month in months
        if not prediction_score_path(cfg, pair_id, year, month).exists()
    ]
    if missing_scores:
        raise FileNotFoundError(f"Stage 6 predictions are required before Stage 7 execute. Example missing: {missing_scores[0]}")
    ensure_dir(paths["root"])
    ensure_dir(paths["audits"])
    print_resource_status(f"before Stage 7 threshold audit {pair_id}", [paths["root"]])
    tensor_result = build_threshold_count_tensors(cfg, pair_id, months, years, execute=True)
    tensors_by_month = tensor_result["tensors_by_month"]
    learning_result = run_all_policy_families(cfg, pair_id, tensors_by_month, objective=objective)
    metric_rows = []
    for row in learning_result["metric_rows"]:
        row["split_name"] = split_name_for_year(cfg, int(row["season_year"]))
        metric_rows.append(row)
    metrics_by_year = compute_policy_metrics_by_year(metric_rows)
    metrics_combined = compute_policy_metrics_combined_by_split(cfg, metrics_by_year)
    focus = compute_focus_test_comparison(metrics_combined)
    transfer = compute_single_learn_year_transfer_matrix(metrics_by_year)
    output_paths = write_threshold_learning_outputs(cfg, pair_id, learning_result, metrics_by_year, metrics_combined, focus, transfer)
    alert_rows: list[dict[str, Any]] = []
    if save_alert_packages:
        focus_years = [year for year in years if split_name_for_year(cfg, year) == "test_2021_2022"]
        for month_id in months:
            for policy_name in ["learn_2010_2018_apply_all", "learn_2019_2020_apply_all", "learn_2010_2020_apply_all"]:
                selected = learning_result["selected_threshold_cache"].get((month_id, policy_name))
                if selected is not None:
                    alert_rows.extend(write_alert_packages_for_policy(cfg, pair_id, month_id, policy_name, selected, focus_years))
    manifest = {
        "created_at_utc": timestamp_utc(),
        "pair_id": pair_id,
        "months": months,
        "season_years": years,
        "threshold_grid": threshold_grid_from_config(cfg)["labels"],
        "objective": objective,
        "policy_families": POLICY_FAMILIES,
        "supercell_geometry": expected_policy_schema(cfg)["supercell_geometry"],
        "outputs": output_paths,
        "alert_packages_written": len(alert_rows),
        "diagnostic_warning": "Oracle, leave-one-year-out, and single-year transfer policies are diagnostic and must not be used as final production policy selections.",
        "final_plotting": "not implemented in Stage 7",
    }
    atomic_write_json(paths["manifest"], manifest)
    print_resource_status(f"after Stage 7 threshold audit {pair_id}", [paths["root"]])
    return {"execute": True, "pair_id": pair_id, "manifest": manifest, "root": str(paths["root"])}


def run_threshold_audits(
    config: PipelineConfig | None = None,
    requested_pairs: list[str] | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    force: bool = False,
    execute: bool = False,
    objective: str = "candidate_f1",
    save_alert_packages: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    pairs = _requested_pairs_for_months(cfg, requested_pairs, requested_months)
    return {
        "execute": execute,
        "pairs": pairs,
        "results": [
            run_threshold_audit(cfg, pair, requested_months=requested_months, season_years=season_years, force=force, execute=execute, objective=objective, save_alert_packages=save_alert_packages)
            for pair in pairs
        ],
    }


def validate_threshold_audit(
    config: PipelineConfig | None,
    pair_id: str,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = season_years_from_arg(cfg, season_years)
    months = _requested_months(cfg, pair_id, requested_months)
    paths = _audit_paths(cfg, pair_id)
    errors: list[str] = []
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []
    for key, path in paths.items():
        if key in {"root", "audits", "alert_packages"}:
            continue
        exists = path.exists()
        rows.append({"pair_id": pair_id, "artifact": key, "path": str(path), "exists": exists, "ok": exists or not require_exists})
        if not exists:
            message = f"missing {key}: {path}"
            if require_exists:
                errors.append(message)
            else:
                warnings.append(message)
    score_missing = []
    for year in years:
        for month in months:
            score = prediction_score_path(cfg, pair_id, year, month)
            if not score.exists():
                score_missing.append(str(score))
    if score_missing and require_exists:
        errors.append(f"missing Stage 6 prediction scores: {score_missing[0]}")
    elif score_missing:
        warnings.append(f"missing Stage 6 prediction scores before execute: {len(score_missing)}")
    if paths["label_validation"].exists():
        try:
            label_df = pd.read_csv(paths["label_validation"])
            required = {"label_mismatch_count_vs_burned_cube", "candidate_positive_units", "full_positive_units"}
            missing_cols = required - set(label_df.columns)
            if missing_cols:
                errors.append(f"label validation missing columns: {sorted(missing_cols)}")
            elif int(pd.to_numeric(label_df["label_mismatch_count_vs_burned_cube"], errors="coerce").fillna(0).sum()) != 0:
                errors.append("label validation mismatch count is nonzero")
        except Exception as exc:
            errors.append(f"label validation load error: {exc!r}")
    if paths["policy_metrics_by_year"].exists():
        try:
            metrics_df = pd.read_csv(paths["policy_metrics_by_year"], nrows=5)
            missing_cols = set(EXPECTED_POLICY_METRIC_COLUMNS) - set(metrics_df.columns)
            if missing_cols:
                errors.append(f"policy metrics missing columns: {sorted(missing_cols)}")
        except Exception as exc:
            errors.append(f"policy metrics load error: {exc!r}")
    alert_validation = validate_alert_packages(cfg, pair_id, require_exists=False)
    warnings.extend(alert_validation.get("warnings", []))
    errors.extend(alert_validation.get("errors", []))
    return {
        "pair_id": pair_id,
        "ok": not errors,
        "months": months,
        "season_years": years,
        "rows": rows + alert_validation.get("rows", []),
        "errors": errors,
        "warnings": warnings,
    }


def summarize_threshold_audit_outputs(config: PipelineConfig | None = None, requested_pairs: list[str] | None = None) -> pd.DataFrame:
    cfg = config or load_pipeline_config()
    pairs = resolve_requested_pairs(cfg, requested_pairs or PAIR_ORDER)
    rows = []
    for pair in pairs:
        paths = _audit_paths(cfg, pair)
        for key, path in paths.items():
            if key in {"root", "audits", "alert_packages"}:
                continue
            rows.append({"pair_id": pair, "artifact": key, "path": str(path), "exists": path.exists()})
    return pd.DataFrame(rows)
