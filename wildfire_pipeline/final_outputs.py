from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.block_labels import block4_month_label_path, outside_candidate_positive_block_path
from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.domain_mask import (
    build_domain_mask_block4,
    resolve_domain_mask_source,
    validate_domain_mask_block4,
)
from wildfire_pipeline.final_maps import (
    build_ground_truth_block_grid,
    final_map_paths,
    load_candidate_prediction_context,
    map_candidate_binary_to_full_block_grid,
    map_candidate_scores_to_full_block_grid,
    validate_final_maps,
)
from wildfire_pipeline.final_metrics import (
    EXPECTED_FINAL_METRIC_COLUMNS,
    compute_final_metrics_combined,
    compute_final_metrics_combined_focus_years,
    compute_final_metrics_by_year,
    compute_final_policy_metrics,
    write_final_metric_reports,
)
from wildfire_pipeline.final_plotting import (
    PANEL_TITLES,
    all_month_contact_sheet_paths,
    build_all_month_contact_sheets,
    build_pair_contact_sheets,
    contact_sheet_paths,
    default_domain_mask_for_plotting,
    per_year_plot_path,
    save_per_year_plot,
    validate_plot_outputs,
)
from wildfire_pipeline.final_policy import (
    apply_final_selected_alert_policy,
    final_policy_region_summary,
    final_selected_alert_policy_from_config,
    resolve_final_selected_alert_policy,
    validate_final_policy_config,
)
from wildfire_pipeline.io_utils import atomic_save_npy, atomic_save_npz, atomic_write_csv, atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.model_store import PAIR_ORDER, prediction_score_path, resolve_requested_pairs, season_years_from_arg
from wildfire_pipeline.path_resolver import resolve_output_root, resolve_pair_paths
from wildfire_pipeline.resource_utils import print_resource_status


def _final_output_defaults(config: PipelineConfig) -> dict[str, Any]:
    final_cfg = dict(config.global_config.get("final_outputs", {}))
    final_cfg.setdefault("plot_years", [2019, 2020, 2021, 2022])
    final_cfg.setdefault("focus_years", [2021, 2022])
    final_cfg.setdefault("plot_raw_probability", True)
    final_cfg.setdefault("build_contact_sheets", True)
    final_cfg.setdefault("write_alert_packages", True)
    final_cfg.setdefault("save_maps", True)
    final_cfg.setdefault("build_combined_all_months", False)
    final_cfg.setdefault("require_stage7_outputs", False)
    return final_cfg


def final_output_paths(config: PipelineConfig | None, pair_id: str) -> dict[str, Path]:
    cfg = config or load_pipeline_config()
    root = resolve_pair_paths(pair_id, cfg)["final_output_root"]
    audits = root / "audits"
    return {
        "root": root,
        "manifest": root / "final_manifest.json",
        "audits": audits,
        "per_year": root / "per_year",
        "contact_sheets": root / "contact_sheets",
        "maps_npy": root / "maps_npy",
        "alert_packages": root / "alert_packages",
        "metrics_by_year": audits / "final_policy_metrics_by_year.csv",
        "metrics_combined": audits / "final_policy_metrics_combined.csv",
        "metrics_focus": audits / "final_policy_metrics_combined_2021_2022.csv",
        "context_inventory": audits / "final_context_inventory.csv",
        "yellow_region_counts": audits / "final_yellow_region_counts.csv",
        "yellow_region_summary": audits / "final_yellow_region_summary.csv",
        "plot_inventory": audits / "final_plot_inventory.csv",
        "map_inventory": audits / "final_map_inventory.csv",
        "alert_package_inventory": audits / "final_alert_package_inventory.csv",
        "label_validation": audits / "label_validation_vs_burned_cube.csv",
        "score_validation": audits / "score_validation.csv",
    }


def combined_all_month_output_paths(config: PipelineConfig | None = None) -> dict[str, Path]:
    cfg = config or load_pipeline_config()
    root = resolve_output_root(cfg) / "block4_all_months_final_outputs_v1"
    audits = root / "audits"
    return {
        "root": root,
        "manifest": root / "all_months_final_manifest.json",
        "audits": audits,
        "contact_sheets": root / "contact_sheets",
        "metrics_by_year_all_months": audits / "final_policy_metrics_by_year_all_months.csv",
        "metrics_combined_all_months": audits / "final_policy_metrics_combined_all_months.csv",
        "metrics_focus_all_months": audits / "final_policy_metrics_combined_2021_2022_all_months.csv",
        "context_inventory_all_months": audits / "final_context_inventory_all_months.csv",
    }


def _requested_pairs_for_months(
    config: PipelineConfig,
    requested_pairs: list[str] | None,
    requested_months: list[str] | None,
) -> list[str]:
    pairs = resolve_requested_pairs(config, requested_pairs or PAIR_ORDER)
    if requested_months:
        pair_set = {config.get_month_spec(month).pair_id for month in requested_months}
        pairs = [pair for pair in pairs if pair in pair_set]
    return pairs


def _requested_months_for_pair(config: PipelineConfig, pair_id: str, requested_months: list[str] | None) -> list[str]:
    pair_months = list(config.get_pair_spec(pair_id).months)
    if requested_months:
        selected = [config.get_month_spec(month).month_id for month in requested_months]
        return [month for month in pair_months if month in selected]
    return pair_months


def _default_years(config: PipelineConfig, years: list[int] | tuple[int, ...] | None, key: str) -> list[int]:
    if years is not None:
        return [int(y) for y in years]
    return [int(y) for y in _final_output_defaults(config)[key]]


def _plot_panels(config: PipelineConfig) -> list[str]:
    return [str(v) for v in config.global_config.get("final_plotting_default", {}).get("panels", PANEL_TITLES)]


def final_policy_schema(config: PipelineConfig | None = None) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    validation = validate_final_policy_config(cfg)
    return {
        "created_at_utc": timestamp_utc(),
        "policy": final_selected_alert_policy_from_config(cfg),
        "validation": validation,
        "region_summary": final_policy_region_summary(cfg).to_dict("records"),
        "plot_panels": _plot_panels(cfg),
        "plot_panels_exact": _plot_panels(cfg) == PANEL_TITLES,
        "model_prediction_contract": "binary selected-alert output from final selected-alert policy",
        "threshold_learning": "not used in Stage 8",
    }


def _prediction_missing_count(config: PipelineConfig, pair_id: str, months: list[str], years: list[int]) -> tuple[int, str | None]:
    missing: list[str] = []
    for year in years:
        for month in months:
            path = prediction_score_path(config, pair_id, year, month)
            if not path.exists():
                missing.append(str(path))
    return len(missing), (missing[0] if missing else None)


def _label_missing_count(config: PipelineConfig, months: list[str], years: list[int]) -> tuple[int, str | None]:
    missing: list[str] = []
    for year in years:
        for month_id in months:
            month = config.get_month_spec(month_id)
            for path in [block4_month_label_path(config, year, month), outside_candidate_positive_block_path(config, year, month)]:
                if not path.exists():
                    missing.append(str(path))
    return len(missing), (missing[0] if missing else None)


def build_final_output_plan(
    config: PipelineConfig | None = None,
    requested_pairs: list[str] | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    plot_years: list[int] | tuple[int, ...] | None = None,
    focus_years: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = season_years_from_arg(cfg, season_years)
    plot_year_list = _default_years(cfg, plot_years, "plot_years")
    focus_year_list = _default_years(cfg, focus_years, "focus_years")
    pairs = _requested_pairs_for_months(cfg, requested_pairs, requested_months)
    requested_month_list = (
        [cfg.get_month_spec(month).month_id for month in requested_months]
        if requested_months
        else [month for pair in pairs for month in cfg.get_pair_spec(pair).months]
    )
    plan: dict[str, Any] = {
        "output_root": str(resolve_output_root(cfg)),
        "warning": "Local output roots such as /home/ubuntu/model_outputs may be lost after Lambda restart; never write outputs under operational-seasonal.",
        "requested_pairs": pairs,
        "requested_months": requested_month_list,
        "season_years": years,
        "plot_years": plot_year_list,
        "focus_years": focus_year_list,
        "final_selected_alert_policy": final_selected_alert_policy_from_config(cfg),
        "policy_validation": validate_final_policy_config(cfg),
        "plot_panels": _plot_panels(cfg),
        "plot_panels_exact": _plot_panels(cfg) == PANEL_TITLES,
        "domain_mask_source": resolve_domain_mask_source(cfg),
        "domain_mask_validation": validate_domain_mask_block4(cfg, require_exists=False),
        "pairs": {},
    }
    for pair_id in pairs:
        months = _requested_months_for_pair(cfg, pair_id, requested_months)
        paths = final_output_paths(cfg, pair_id)
        pair_paths = resolve_pair_paths(pair_id, cfg)
        missing_scores, example_score = _prediction_missing_count(cfg, pair_id, months, years)
        missing_labels, example_label = _label_missing_count(cfg, months, years)
        per_year_plots = [str(per_year_plot_path(cfg, pair_id, month, year)) for month in months for year in plot_year_list]
        contact_paths = {key: str(path) for key, path in contact_sheet_paths(cfg, pair_id, plot_year_list, focus_year_list).items()}
        map_examples = {}
        if months and years:
            map_examples = {key: str(path) for key, path in final_map_paths(cfg, pair_id, months[0], years[0]).items()}
        threshold_root = pair_paths["threshold_audit_root"]
        plan["pairs"][pair_id] = {
            "months": months,
            "stage5_block4_root": str(pair_paths["block4_feature_root"]),
            "stage6_model_root": str(pair_paths["model_root"]),
            "prediction_root": str(pair_paths["prediction_root"]),
            "threshold_audit_root": str(threshold_root),
            "threshold_audit_manifest_exists": (threshold_root / "threshold_audit_manifest.json").exists(),
            "final_output_root": str(paths["root"]),
            "expected_manifest": str(paths["manifest"]),
            "expected_metric_paths": {
                "by_year": str(paths["metrics_by_year"]),
                "combined": str(paths["metrics_combined"]),
                "focus": str(paths["metrics_focus"]),
            },
            "expected_per_year_plot_paths": per_year_plots,
            "expected_contact_sheet_paths": contact_paths,
            "example_map_paths": map_examples,
            "final_selected_alert_policy": resolve_final_selected_alert_policy(cfg, pair_id=pair_id),
            "missing_prediction_score_count": missing_scores,
            "example_missing_prediction_score": example_score,
            "missing_stage5_label_count": missing_labels,
            "example_missing_stage5_label": example_label,
        }
    plan["combined_all_months"] = {
        "root": str(combined_all_month_output_paths(cfg)["root"]),
        "expected_contact_sheet_paths": {
            key: str(path) for key, path in all_month_contact_sheet_paths(cfg, plot_year_list, focus_year_list).items()
        },
    }
    return plan


def _write_alert_package(
    config: PipelineConfig,
    pair_id: str,
    month_id: str,
    season_year: int,
    context: dict[str, Any],
    policy_result: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    month = config.get_month_spec(month_id)
    out_dir = (
        final_output_paths(config, pair_id)["alert_packages"]
        / f"season_year_{int(season_year)}"
        / f"target_month_{int(month.target_month_number):02d}"
    )
    ensure_dir(out_dir)
    csv_path = out_dir / "final_selected_alerts.csv"
    npz_path = out_dir / "final_selected_alerts.npz"
    manifest_path = out_dir / "final_selected_alert_manifest.json"
    if csv_path.exists() and npz_path.exists() and manifest_path.exists() and not force:
        return {"status": "reused_existing", "csv_path": str(csv_path), "npz_path": str(npz_path), "manifest_path": str(manifest_path)}
    selected = np.asarray(policy_result["selected_bool_candidate"], dtype=np.bool_)
    ids = np.asarray(context["candidate_block_id"], dtype=np.int32)[selected]
    rows = np.asarray(context["candidate_block_row"], dtype=np.uint16)[selected]
    cols = np.asarray(context["candidate_block_col"], dtype=np.uint16)[selected]
    score = np.asarray(context["score"], dtype=np.float32)[selected]
    y_true = np.asarray(context["y_true"], dtype=np.uint8)[selected]
    region = np.asarray(policy_result["selected_region_name"])[selected]
    threshold = np.asarray(policy_result["selected_threshold_used"], dtype=np.float32)[selected]
    df = pd.DataFrame(
        {
            "pair_id": pair_id,
            "month_id": month.month_id,
            "season_year": int(season_year),
            "target_month": int(month.target_month_number),
            "target_calendar_year": int(season_year) + int(month.target_calendar_year_offset_from_season_year),
            "candidate_block_id": ids,
            "block_row": rows,
            "block_col": cols,
            "score": score,
            "y_true": y_true,
            "selected_region_name": region,
            "selected_threshold_used": threshold,
            "policy_name": "final_selected_alert_policy",
        }
    )
    atomic_write_csv(df, csv_path)
    atomic_save_npz(
        npz_path,
        candidate_block_id=ids,
        block_row=rows,
        block_col=cols,
        score=score,
        y_true=y_true,
        selected_region_name=region.astype("U24"),
        selected_threshold_used=threshold,
    )
    manifest = {
        "created_at_utc": timestamp_utc(),
        "pair_id": pair_id,
        "month_id": month.month_id,
        "season_year": int(season_year),
        "target_month": int(month.target_month_number),
        "policy_name": "final_selected_alert_policy",
        "n_alerts": int(ids.shape[0]),
        "csv_path": str(csv_path),
        "npz_path": str(npz_path),
    }
    atomic_write_json(manifest_path, manifest)
    return {**manifest, "manifest_path": str(manifest_path)}


def _write_maps_from_arrays(paths: dict[str, Path], context: dict[str, Any], maps: dict[str, np.ndarray]) -> dict[str, str]:
    ensure_dir(paths["ground_truth"].parent)
    atomic_save_npy(paths["ground_truth"], maps["ground_truth"].astype(np.uint8, copy=False))
    atomic_save_npy(paths["raw_probability"], maps["raw_probability"].astype(np.float32, copy=False))
    atomic_save_npy(paths["model_prediction"], maps["model_prediction"].astype(np.uint8, copy=False))
    atomic_save_npy(paths["candidate_score_block_id"], np.asarray(context["candidate_block_id"], dtype=np.int32))
    atomic_save_npy(paths["candidate_score"], np.asarray(context["score"], dtype=np.float32))
    return {key: str(path) for key, path in paths.items()}


def run_pair_final_outputs(
    config: PipelineConfig | None,
    pair_id: str,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    plot_years: list[int] | tuple[int, ...] | None = None,
    focus_years: list[int] | tuple[int, ...] | None = None,
    force: bool = False,
    execute: bool = False,
    save_maps: bool = True,
    save_alert_packages: bool = True,
    save_contact_sheets: bool = True,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = season_years_from_arg(cfg, season_years)
    plot_year_list = _default_years(cfg, plot_years, "plot_years")
    focus_year_list = _default_years(cfg, focus_years, "focus_years")
    months = _requested_months_for_pair(cfg, pair_id, requested_months)
    paths = final_output_paths(cfg, pair_id)
    if not execute:
        return build_final_output_plan(cfg, requested_pairs=[pair_id], requested_months=months, season_years=years, plot_years=plot_year_list, focus_years=focus_year_list)["pairs"][pair_id]
    missing_scores, example_score = _prediction_missing_count(cfg, pair_id, months, years)
    if missing_scores:
        raise FileNotFoundError(f"Stage 6 predictions are required before Stage 8 execute. Example missing: {example_score}")
    missing_labels, example_label = _label_missing_count(cfg, months, years)
    if missing_labels:
        raise FileNotFoundError(f"Stage 5 block labels are required before Stage 8 execute. Example missing: {example_label}")
    ensure_dir(paths["root"])
    ensure_dir(paths["audits"])
    print_resource_status(f"before Stage 8 final outputs {pair_id}", [paths["root"]])
    final_cfg = _final_output_defaults(cfg)
    domain_mask = default_domain_mask_for_plotting(cfg)
    if domain_mask is None and plot_year_list:
        build_domain_mask_block4(cfg, force=False, execute=True)
        domain_mask = default_domain_mask_for_plotting(cfg)
    metrics_rows: list[dict[str, Any]] = []
    context_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []
    alert_rows: list[dict[str, Any]] = []
    plot_rows: list[dict[str, Any]] = []
    yellow_rows: list[dict[str, Any]] = []
    for year in years:
        for month_id in months:
            month = cfg.get_month_spec(month_id)
            context = load_candidate_prediction_context(cfg, pair_id, month.month_id, int(year))
            policy_result = apply_final_selected_alert_policy(
                context["score"],
                context["candidate_block_id"],
                context["candidate_block_row"],
                context["candidate_block_col"],
                cfg,
                pair_id=pair_id,
                month_id=month.month_id,
            )
            metrics_rows.append(compute_final_policy_metrics(cfg, pair_id, month.month_id, int(year), context, policy_result))
            counts = policy_result["counts"]
            context_rows.append(
                {
                    "pair_id": pair_id,
                    "month_id": month.month_id,
                    "season_year": int(year),
                    "target_month": int(month.target_month_number),
                    "n_candidate_blocks": int(context["candidate_block_id"].shape[0]),
                    "score_path": context["score_path"],
                    "label_path": context["label_path"],
                    "outside_positive_path": context["outside_positive_path"],
                }
            )
            score_rows.append(
                {
                    "pair_id": pair_id,
                    "month_id": month.month_id,
                    "season_year": int(year),
                    "score_path": context["score_path"],
                    "n_scores": int(context["score"].shape[0]),
                    "score_dtype": str(context["score"].dtype),
                    "alignment_ok": True,
                }
            )
            label_rows.append(
                {
                    "pair_id": pair_id,
                    "month_id": month.month_id,
                    "season_year": int(year),
                    "label_path": context["label_path"],
                    "outside_positive_path": context["outside_positive_path"],
                    "label_mismatch_count_vs_burned_cube": int(context.get("label_mismatch_count_vs_burned_cube") or 0),
                    "label_mismatch_count_vs_stage5_sidecar": int(context.get("label_mismatch_count_vs_stage5_sidecar") or 0),
                }
            )
            yellow_rows.append({"pair_id": pair_id, "month_id": month.month_id, "season_year": int(year), **counts})
            needs_maps = bool(save_maps) or int(year) in {int(y) for y in plot_year_list}
            maps: dict[str, np.ndarray] | None = None
            if needs_maps:
                raw_probability = map_candidate_scores_to_full_block_grid(cfg, context["candidate_block_id"], context["score"])
                model_prediction = map_candidate_binary_to_full_block_grid(cfg, context["candidate_block_id"], policy_result["selected_bool_candidate"])
                ground_truth = build_ground_truth_block_grid(cfg, pair_id, month.month_id, int(year))
                maps = {
                    "ground_truth": ground_truth,
                    "raw_probability": raw_probability,
                    "model_prediction": model_prediction,
                }
            if save_maps and maps is not None:
                written = _write_maps_from_arrays(final_map_paths(cfg, pair_id, month.month_id, int(year)), context, maps)
                for artifact, path in written.items():
                    map_rows.append({"pair_id": pair_id, "month_id": month.month_id, "season_year": int(year), "artifact": artifact, "path": path, "exists": Path(path).exists()})
            if save_alert_packages:
                alert_rows.append(_write_alert_package(cfg, pair_id, month.month_id, int(year), context, policy_result, force=force))
            if int(year) in {int(y) for y in plot_year_list} and maps is not None:
                plot_path = save_per_year_plot(cfg, pair_id, month.month_id, int(year), maps, domain_mask=domain_mask, force=force)
                plot_rows.append({"pair_id": pair_id, "month_id": month.month_id, "season_year": int(year), "path": str(plot_path), "exists": plot_path.exists()})
    metric_paths = write_final_metric_reports(cfg, pair_id, metrics_rows, focus_year_list)
    atomic_write_csv(pd.DataFrame(context_rows), paths["context_inventory"])
    atomic_write_csv(pd.DataFrame(score_rows), paths["score_validation"])
    atomic_write_csv(pd.DataFrame(label_rows), paths["label_validation"])
    atomic_write_csv(pd.DataFrame(yellow_rows), paths["yellow_region_counts"])
    atomic_write_csv(final_policy_region_summary(cfg, pair_id=pair_id), paths["yellow_region_summary"])
    atomic_write_csv(pd.DataFrame(map_rows), paths["map_inventory"])
    atomic_write_csv(pd.DataFrame(alert_rows), paths["alert_package_inventory"])
    contact_written: list[str] = []
    if save_contact_sheets:
        contact_written = [str(path) for path in build_pair_contact_sheets(cfg, pair_id, plot_year_list, focus_year_list)]
        for path in contact_written:
            plot_rows.append({"pair_id": pair_id, "month_id": None, "season_year": None, "path": path, "exists": Path(path).exists()})
    atomic_write_csv(pd.DataFrame(plot_rows), paths["plot_inventory"])
    manifest = {
        "created_at_utc": timestamp_utc(),
        "pair_id": pair_id,
        "months": months,
        "season_years": years,
        "plot_years": plot_year_list,
        "focus_years": focus_year_list,
        "final_selected_alert_policy": resolve_final_selected_alert_policy(cfg, pair_id=pair_id),
        "plot_panels": _plot_panels(cfg),
        "save_maps": bool(save_maps),
        "save_alert_packages": bool(save_alert_packages),
        "save_contact_sheets": bool(save_contact_sheets),
        "metric_paths": metric_paths,
        "contact_sheets": contact_written,
        "require_stage7_outputs": bool(final_cfg.get("require_stage7_outputs", False)),
    }
    atomic_write_json(paths["manifest"], manifest)
    print_resource_status(f"after Stage 8 final outputs {pair_id}", [paths["root"]])
    return {"execute": True, "pair_id": pair_id, "manifest": manifest, "root": str(paths["root"])}


def _write_combined_all_months(
    config: PipelineConfig,
    requested_pairs: list[str],
    focus_years: list[int],
    build_contact_sheets_flag: bool,
    plot_years: list[int],
) -> dict[str, Any]:
    paths = combined_all_month_output_paths(config)
    ensure_dir(paths["audits"])
    by_year_frames = []
    context_frames = []
    for pair in requested_pairs:
        pair_paths = final_output_paths(config, pair)
        if pair_paths["metrics_by_year"].exists():
            by_year_frames.append(pd.read_csv(pair_paths["metrics_by_year"]))
        if pair_paths["context_inventory"].exists():
            context_frames.append(pd.read_csv(pair_paths["context_inventory"]))
    by_year = pd.concat(by_year_frames, ignore_index=True) if by_year_frames else pd.DataFrame(columns=EXPECTED_FINAL_METRIC_COLUMNS)
    combined = compute_final_metrics_combined(by_year, group_cols=["pair_id", "month_id", "target_month", "target_month_name"])
    focus = compute_final_metrics_combined_focus_years(by_year, focus_years)
    context = pd.concat(context_frames, ignore_index=True) if context_frames else pd.DataFrame()
    atomic_write_csv(by_year, paths["metrics_by_year_all_months"])
    atomic_write_csv(combined, paths["metrics_combined_all_months"])
    atomic_write_csv(focus, paths["metrics_focus_all_months"])
    atomic_write_csv(context, paths["context_inventory_all_months"])
    contacts: list[str] = []
    if build_contact_sheets_flag:
        contacts = [str(path) for path in build_all_month_contact_sheets(config, requested_pairs, plot_years, focus_years)]
    manifest = {
        "created_at_utc": timestamp_utc(),
        "requested_pairs": requested_pairs,
        "focus_years": focus_years,
        "plot_years": plot_years,
        "metric_paths": {key: str(path) for key, path in paths.items() if key.startswith("metrics")},
        "contact_sheets": contacts,
    }
    atomic_write_json(paths["manifest"], manifest)
    return {"root": str(paths["root"]), "manifest": manifest}


def run_final_outputs(
    config: PipelineConfig | None = None,
    requested_pairs: list[str] | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    plot_years: list[int] | tuple[int, ...] | None = None,
    focus_years: list[int] | tuple[int, ...] | None = None,
    force: bool = False,
    execute: bool = False,
    save_maps: bool | None = None,
    save_alert_packages: bool | None = None,
    save_contact_sheets: bool | None = None,
    build_combined_all_months: bool | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    defaults = _final_output_defaults(cfg)
    years = season_years_from_arg(cfg, season_years)
    plot_year_list = _default_years(cfg, plot_years, "plot_years")
    focus_year_list = _default_years(cfg, focus_years, "focus_years")
    pairs = _requested_pairs_for_months(cfg, requested_pairs, requested_months)
    save_maps = defaults["save_maps"] if save_maps is None else bool(save_maps)
    save_alert_packages = defaults["write_alert_packages"] if save_alert_packages is None else bool(save_alert_packages)
    save_contact_sheets = defaults["build_contact_sheets"] if save_contact_sheets is None else bool(save_contact_sheets)
    build_combined_all_months = defaults["build_combined_all_months"] if build_combined_all_months is None else bool(build_combined_all_months)
    plan = build_final_output_plan(cfg, pairs, requested_months, years, plot_year_list, focus_year_list)
    plan["execute"] = bool(execute)
    plan["dry_run"] = not bool(execute)
    plan["save_maps"] = bool(save_maps)
    plan["save_alert_packages"] = bool(save_alert_packages)
    plan["save_contact_sheets"] = bool(save_contact_sheets)
    plan["build_combined_all_months"] = bool(build_combined_all_months)
    if not execute:
        return plan
    policy_validation = validate_final_policy_config(cfg)
    if not policy_validation["ok"]:
        raise RuntimeError(f"Final selected-alert policy is invalid: {policy_validation['errors']}")
    stage7_required = bool(defaults.get("require_stage7_outputs", False))
    stage7_missing = [
        pair
        for pair in pairs
        if not (resolve_pair_paths(pair, cfg)["threshold_audit_root"] / "threshold_audit_manifest.json").exists()
    ]
    if stage7_missing and stage7_required:
        raise FileNotFoundError(f"Stage 7 threshold audit manifests are required by config but missing for: {stage7_missing}")
    if stage7_missing:
        print(f"Warning: Stage 7 threshold audits missing for context only: {', '.join(stage7_missing)}")
    results = [
        run_pair_final_outputs(
            cfg,
            pair,
            requested_months=requested_months,
            season_years=years,
            plot_years=plot_year_list,
            focus_years=focus_year_list,
            force=force,
            execute=True,
            save_maps=bool(save_maps),
            save_alert_packages=bool(save_alert_packages),
            save_contact_sheets=bool(save_contact_sheets),
        )
        for pair in pairs
    ]
    combined = None
    if build_combined_all_months:
        combined = _write_combined_all_months(cfg, pairs, focus_year_list, bool(save_contact_sheets), plot_year_list)
    return {"execute": True, "pairs": pairs, "results": results, "combined_all_months": combined}


def _inventory_artifact(path: Path, pair_id: str, artifact: str, require_exists: bool) -> tuple[dict[str, Any], list[str], list[str]]:
    exists = path.exists()
    errors: list[str] = []
    warnings: list[str] = []
    if not exists:
        message = f"missing {artifact}: {path}"
        if require_exists:
            errors.append(message)
        else:
            warnings.append(message)
    return {"pair_id": pair_id, "artifact": artifact, "path": str(path), "exists": exists, "ok": exists or not require_exists}, errors, warnings


def validate_final_outputs(
    config: PipelineConfig | None = None,
    requested_pairs: list[str] | None = None,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    plot_years: list[int] | tuple[int, ...] | None = None,
    focus_years: list[int] | tuple[int, ...] | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    years = season_years_from_arg(cfg, season_years)
    plot_year_list = _default_years(cfg, plot_years, "plot_years")
    focus_year_list = _default_years(cfg, focus_years, "focus_years")
    pairs = _requested_pairs_for_months(cfg, requested_pairs, requested_months)
    policy_validation = validate_final_policy_config(cfg)
    errors: list[str] = list(policy_validation["errors"])
    warnings: list[str] = list(policy_validation["warnings"])
    rows: list[dict[str, Any]] = []
    domain_validation = validate_domain_mask_block4(cfg, require_exists=False)
    warnings.extend(domain_validation.get("warnings", []))
    errors.extend(domain_validation.get("errors", []))
    pair_summaries: dict[str, Any] = {}
    for pair_id in pairs:
        months = _requested_months_for_pair(cfg, pair_id, requested_months)
        paths = final_output_paths(cfg, pair_id)
        pair_errors: list[str] = []
        pair_warnings: list[str] = []
        for artifact in [
            "manifest",
            "metrics_by_year",
            "metrics_combined",
            "metrics_focus",
            "context_inventory",
            "yellow_region_counts",
            "yellow_region_summary",
            "plot_inventory",
            "map_inventory",
            "alert_package_inventory",
            "label_validation",
            "score_validation",
        ]:
            row, e, w = _inventory_artifact(paths[artifact], pair_id, artifact, require_exists)
            rows.append(row)
            pair_errors.extend(e)
            pair_warnings.extend(w)
        for year in years:
            for month_id in months:
                score = prediction_score_path(cfg, pair_id, year, month_id)
                row, e, w = _inventory_artifact(score, pair_id, f"stage6_score_{month_id}_{year}", False if not require_exists else True)
                rows.append(row)
                pair_errors.extend(e)
                pair_warnings.extend(w)
                month = cfg.get_month_spec(month_id)
                for label_artifact, label_path in [
                    ("stage5_label", block4_month_label_path(cfg, year, month)),
                    ("stage5_outside_positive", outside_candidate_positive_block_path(cfg, year, month)),
                ]:
                    row, e, w = _inventory_artifact(label_path, pair_id, f"{label_artifact}_{month_id}_{year}", False if not require_exists else True)
                    rows.append(row)
                    pair_errors.extend(e)
                    pair_warnings.extend(w)
                map_validation = validate_final_maps(cfg, pair_id, month_id, year, require_exists=require_exists)
                rows.extend(map_validation["rows"])
                pair_errors.extend(map_validation["errors"])
                pair_warnings.extend(map_validation["warnings"])
        plot_validation = validate_plot_outputs(cfg, pair_id, years, plot_year_list, focus_year_list, require_exists=require_exists)
        rows.extend(plot_validation["rows"])
        pair_errors.extend(plot_validation["errors"])
        pair_warnings.extend(plot_validation["warnings"])
        if paths["metrics_by_year"].exists():
            try:
                metrics = pd.read_csv(paths["metrics_by_year"], nrows=1000)
                missing_cols = set(EXPECTED_FINAL_METRIC_COLUMNS) - set(metrics.columns)
                if missing_cols:
                    pair_errors.append(f"{pair_id} metrics missing columns: {sorted(missing_cols)}")
                elif int(pd.to_numeric(metrics["label_mismatch_count_vs_burned_cube"], errors="coerce").fillna(0).sum()) != 0:
                    pair_errors.append(f"{pair_id} label_mismatch_count_vs_burned_cube is nonzero")
            except Exception as exc:
                pair_errors.append(f"{pair_id} final metrics load error: {exc!r}")
        errors.extend(pair_errors)
        warnings.extend(pair_warnings)
        pair_summaries[pair_id] = {
            "ok": not pair_errors,
            "months": months,
            "warnings": len(pair_warnings),
            "errors": len(pair_errors),
        }
    return {
        "ok": not errors,
        "require_built": bool(require_exists),
        "requested_pairs": pairs,
        "requested_months": requested_months,
        "season_years": years,
        "plot_years": plot_year_list,
        "focus_years": focus_year_list,
        "final_policy_configured_exact": bool(policy_validation["configured_exact"]),
        "plot_panels_exact": _plot_panels(cfg) == PANEL_TITLES,
        "plot_panels": _plot_panels(cfg),
        "model_prediction_binary_selected_alert_output": True,
        "outside_domain_plotting_mask_implemented": True,
        "label_score_alignment_validation_implemented": True,
        "candidate_domain_and_full_domain_metrics_separated": True,
        "domain_mask_validation": domain_validation,
        "pairs": pair_summaries,
        "rows": rows,
        "errors": errors,
        "warnings": warnings,
    }


def summarize_final_outputs(config: PipelineConfig | None = None, requested_pairs: list[str] | None = None) -> pd.DataFrame:
    cfg = config or load_pipeline_config()
    pairs = resolve_requested_pairs(cfg, requested_pairs or PAIR_ORDER)
    rows = []
    for pair in pairs:
        paths = final_output_paths(cfg, pair)
        if not paths["metrics_combined"].exists():
            rows.append({"pair_id": pair, "status": "missing_metrics", "path": str(paths["metrics_combined"])})
            continue
        df = pd.read_csv(paths["metrics_combined"])
        keep = [
            col
            for col in [
                "pair_id",
                "month_id",
                "target_month_name",
                "candidate_precision",
                "candidate_recall",
                "candidate_f1",
                "full_domain_recall",
                "final_alerts_candidate",
            ]
            if col in df.columns
        ]
        rows.extend(df[keep].assign(status="ok", path=str(paths["metrics_combined"])).to_dict("records"))
    return pd.DataFrame(rows)
