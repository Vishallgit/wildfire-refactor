from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_write_csv, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.path_resolver import resolve_pair_paths
from wildfire_pipeline.threshold_context import (
    _geometry_values,
    block_row_col_to_supercell_id,
    build_supercell_geometry,
    load_candidate_context,
    supercell_id_from_block_id,
)
from wildfire_pipeline.threshold_metrics import compute_confusion_metrics


POLICY_FAMILIES = [
    "all_years_oracle",
    "learn_2010_2018_apply_all",
    "learn_2019_2020_apply_all",
    "learn_2010_2020_apply_all",
    "leave_one_year_out",
    "rolling_past_years",
    "single_learn_year_transfer",
]


def threshold_grid_from_config(config: PipelineConfig | None = None) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    audit_cfg = cfg.global_config.get("threshold_audit", {})
    raw_values = list(audit_cfg.get("thresholds", ["NO_ALERT", 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]))
    labels: list[str] = []
    apply_values: list[float] = []
    numeric_thresholds: list[float] = []
    for value in raw_values:
        if str(value).upper() == "NO_ALERT":
            labels.append("NO_ALERT")
            apply_values.append(float("inf"))
        else:
            threshold = round(float(value), 2)
            numeric_thresholds.append(threshold)
            labels.append(f"{threshold:.2f}")
            apply_values.append(threshold)
    if labels[0] != "NO_ALERT":
        labels.insert(0, "NO_ALERT")
        apply_values.insert(0, float("inf"))
    return {
        "labels": labels,
        "apply_values": np.asarray(apply_values, dtype=np.float32),
        "numeric_thresholds": np.asarray(numeric_thresholds, dtype=np.float32),
        "objective": str(audit_cfg.get("objective", "candidate_f1")),
        "include_no_alert": bool(audit_cfg.get("include_no_alert", True)),
        "allow_no_alert_when_learn_has_positives": bool(audit_cfg.get("allow_no_alert_when_learn_has_positives", False)),
    }


def _audit_dirs(config: PipelineConfig, pair_id: str) -> dict[str, Path]:
    root = resolve_pair_paths(pair_id, config)["threshold_audit_root"]
    return {
        "root": root,
        "audits": root / "audits",
        "tensors": root / "threshold_tensors",
        "alert_packages": root / "alert_packages",
    }


def _requested_months(config: PipelineConfig, pair_id: str, requested_months: list[str] | None = None) -> list[str]:
    pair_months = list(config.get_pair_spec(pair_id).months)
    if requested_months:
        selected = [config.get_month_spec(month).month_id for month in requested_months]
        return [month for month in pair_months if month in selected]
    return pair_months


def _year_index(years: list[int]) -> dict[int, int]:
    return {int(year): i for i, year in enumerate(years)}


def _counts_for_context(config: PipelineConfig, context: dict[str, Any], threshold_info: dict[str, Any]) -> dict[str, np.ndarray]:
    g = _geometry_values(config)
    n_super = g["n_supercells"]
    labels = threshold_info["labels"]
    apply_values = threshold_info["apply_values"]
    supercell = np.asarray(context["supercell_id"], dtype=np.int32)
    y = np.asarray(context["y_true"], dtype=np.uint8)
    score = np.asarray(context["score"], dtype=np.float32)
    y_bool = y.astype(bool)
    candidate_units = np.bincount(supercell, minlength=n_super).astype(np.int32)
    candidate_positive_units = np.bincount(supercell[y_bool], minlength=n_super).astype(np.int32)
    outside_ids = np.asarray(context.get("outside_candidate_positive_block_id", []), dtype=np.int32)
    if outside_ids.size:
        outside_super = supercell_id_from_block_id(outside_ids, g["block_w"], g["super_block_h"], g["super_block_w"])
        outside_candidate_positive_units = np.bincount(outside_super, minlength=n_super).astype(np.int32)
    else:
        outside_candidate_positive_units = np.zeros(n_super, dtype=np.int32)
    full_positive_units = candidate_positive_units + outside_candidate_positive_units
    predicted = np.zeros((len(labels), n_super), dtype=np.int32)
    tp = np.zeros((len(labels), n_super), dtype=np.int32)
    for threshold_idx, threshold in enumerate(apply_values):
        if threshold_idx == 0:
            continue
        selected = score >= np.float32(threshold)
        predicted[threshold_idx] = np.bincount(supercell[selected], minlength=n_super).astype(np.int32)
        tp[threshold_idx] = np.bincount(supercell[selected & y_bool], minlength=n_super).astype(np.int32)
    return {
        "candidate_units": candidate_units,
        "candidate_positive_units": candidate_positive_units,
        "full_positive_units": full_positive_units,
        "outside_candidate_positive_units": outside_candidate_positive_units,
        "predicted_candidate_units": predicted,
        "candidate_tp": tp,
    }


def build_threshold_count_tensors(
    config: PipelineConfig | None,
    pair_id: str,
    requested_months: list[str] | None = None,
    season_years: list[int] | tuple[int, ...] | range | None = None,
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    from wildfire_pipeline.model_store import season_years_from_arg

    years = season_years_from_arg(cfg, season_years)
    months = _requested_months(cfg, pair_id, requested_months)
    threshold_info = threshold_grid_from_config(cfg)
    g = _geometry_values(cfg)
    dirs = _audit_dirs(cfg, pair_id)
    if not execute:
        return {
            "execute": False,
            "pair_id": pair_id,
            "months": months,
            "season_years": years,
            "n_supercells": g["n_supercells"],
            "threshold_labels": threshold_info["labels"],
            "would_write_dir": str(dirs["tensors"]),
        }
    ensure_dir(dirs["audits"])
    ensure_dir(dirs["tensors"])
    tensors_by_month: dict[str, dict[str, Any]] = {}
    inventory_rows = []
    context_rows = []
    score_rows = []
    label_rows = []
    year_to_idx = _year_index(years)
    for month_id in months:
        month = cfg.get_month_spec(month_id)
        shape_year_super = (len(years), g["n_supercells"])
        shape_year_threshold_super = (len(years), len(threshold_info["labels"]), g["n_supercells"])
        tensors = {
            "candidate_units": np.zeros(shape_year_super, dtype=np.int32),
            "candidate_positive_units": np.zeros(shape_year_super, dtype=np.int32),
            "full_positive_units": np.zeros(shape_year_super, dtype=np.int32),
            "outside_candidate_positive_units": np.zeros(shape_year_super, dtype=np.int32),
            "predicted_candidate_units": np.zeros(shape_year_threshold_super, dtype=np.int32),
            "candidate_tp": np.zeros(shape_year_threshold_super, dtype=np.int32),
            "label_mismatch_count_vs_burned_cube": np.zeros((len(years),), dtype=np.int32),
        }
        for year in years:
            context = load_candidate_context(cfg, pair_id, year, month_id)
            yi = year_to_idx[year]
            counts = _counts_for_context(cfg, context, threshold_info)
            for key, value in counts.items():
                tensors[key][yi] = value
            tensors["label_mismatch_count_vs_burned_cube"][yi] = int(context.get("label_mismatch_count_vs_burned_cube", 0))
            n_candidate = int(np.asarray(context["candidate_block_id"]).shape[0])
            context_rows.append(
                {
                    "pair_id": pair_id,
                    "month_id": month.month_id,
                    "season_year": int(year),
                    "target_month": int(month.target_month_number),
                    "target_month_name": month.month_name,
                    "n_candidate_blocks": n_candidate,
                    "candidate_positive_units": int(np.asarray(context["y_true"]).sum(dtype=np.uint64)),
                    "n_supercells_with_candidates": int(np.count_nonzero(counts["candidate_units"])),
                }
            )
            score = np.asarray(context["score"], dtype=np.float32)
            score_rows.append(
                {
                    "pair_id": pair_id,
                    "month_id": month.month_id,
                    "season_year": int(year),
                    "target_month": int(month.target_month_number),
                    "score_path": context["paths"]["score"],
                    "score_dtype": str(score.dtype),
                    "score_shape": str(tuple(score.shape)),
                    "score_min": float(np.min(score)) if score.size else np.nan,
                    "score_max": float(np.max(score)) if score.size else np.nan,
                    "score_finite": bool(np.isfinite(score).all()),
                }
            )
            label_rows.append(
                {
                    "pair_id": pair_id,
                    "month_id": month.month_id,
                    "season_year": int(year),
                    "target_month": int(month.target_month_number),
                    "candidate_positive_units": int(tensors["candidate_positive_units"][yi].sum()),
                    "full_positive_units": int(tensors["full_positive_units"][yi].sum()),
                    "outside_candidate_positive_units": int(tensors["outside_candidate_positive_units"][yi].sum()),
                    "label_mismatch_count_vs_burned_cube": int(tensors["label_mismatch_count_vs_burned_cube"][yi]),
                    "label_rule": "full burned cube aggregated to block4; candidate block label is ANY raw burned cell in full 4x4 block",
                }
            )
        out_path = dirs["tensors"] / f"threshold_count_tensors_month_{month.target_month_number:02d}.npz"
        np.savez_compressed(
            out_path,
            years=np.asarray(years, dtype=np.int16),
            threshold_labels=np.asarray(threshold_info["labels"]),
            threshold_values_for_apply=threshold_info["apply_values"].astype(np.float32),
            **tensors,
        )
        tensors_by_month[month_id] = {**tensors, "years": years, "threshold_info": threshold_info, "path": str(out_path)}
        inventory_rows.append(
            {
                "pair_id": pair_id,
                "month_id": month.month_id,
                "target_month": int(month.target_month_number),
                "path": str(out_path),
                "exists": out_path.exists(),
                "n_years": len(years),
                "n_threshold_options": len(threshold_info["labels"]),
                "n_supercells": g["n_supercells"],
            }
        )
    geometry = build_supercell_geometry(cfg)
    atomic_write_csv(pd.DataFrame(geometry["supercell_inventory"]), dirs["audits"] / "supercell_inventory_block4.csv")
    atomic_write_csv(pd.DataFrame(context_rows), dirs["audits"] / "context_inventory_all_years.csv")
    atomic_write_csv(pd.DataFrame(score_rows), dirs["audits"] / "score_inventory_all_years.csv")
    atomic_write_csv(pd.DataFrame(label_rows), dirs["audits"] / "label_validation_vs_burned_cube.csv")
    atomic_write_csv(pd.DataFrame(inventory_rows), dirs["audits"] / "threshold_tensor_inventory.csv")
    return {
        "execute": True,
        "pair_id": pair_id,
        "months": months,
        "season_years": years,
        "tensors_by_month": tensors_by_month,
        "inventory_rows": inventory_rows,
    }


def _metrics_from_counts(predicted: int, tp: int, candidate_positive: int, full_positive: int, outside_positive: int) -> dict[str, Any]:
    fp = int(predicted - tp)
    fn = int(candidate_positive - tp)
    metrics = compute_confusion_metrics(int(tp), fp, fn)
    return {
        "candidate_positive_units": int(candidate_positive),
        "full_positive_units": int(full_positive),
        "outside_candidate_positive_units": int(outside_positive),
        "candidate_recall_ceiling": float(candidate_positive / full_positive) if full_positive else np.nan,
        "selected_alerts_candidate": int(predicted),
        **metrics,
        "full_domain_recall": float(tp / full_positive) if full_positive else np.nan,
    }


def learn_thresholds_for_supercells(
    tensors: dict[str, Any],
    learn_year_indices: list[int],
    policy_name: str,
    policy_family: str,
    objective: str = "candidate_f1",
    leakage_flag: str = "",
    deployable_flag: bool = False,
    notes: str = "",
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    threshold_info = tensors["threshold_info"]
    labels = list(threshold_info["labels"])
    values = np.asarray(threshold_info["apply_values"], dtype=np.float32)
    n_super = int(tensors["candidate_units"].shape[1])
    selected_idx = np.zeros(n_super, dtype=np.int16)
    rows: list[dict[str, Any]] = []
    allow_no_alert = bool(threshold_info.get("allow_no_alert_when_learn_has_positives", False))
    if not learn_year_indices:
        return selected_idx, [], {
            "policy_name": policy_name,
            "policy_family": policy_family,
            "learn_years": "",
            "objective": objective,
            "leakage_flag": leakage_flag,
            "deployable_flag": bool(deployable_flag),
            "n_supercells": n_super,
            "no_alert_supercells": n_super,
            "real_threshold_supercells": 0,
            "notes": notes or "No learn years available; selected NO_ALERT for all supercells.",
        }
    cand_pos = tensors["candidate_positive_units"][learn_year_indices].sum(axis=0).astype(np.int64)
    full_pos = tensors["full_positive_units"][learn_year_indices].sum(axis=0).astype(np.int64)
    outside_pos = tensors["outside_candidate_positive_units"][learn_year_indices].sum(axis=0).astype(np.int64)
    predicted = tensors["predicted_candidate_units"][learn_year_indices].sum(axis=0).astype(np.int64)
    tp = tensors["candidate_tp"][learn_year_indices].sum(axis=0).astype(np.int64)
    for super_id in range(n_super):
        if int(cand_pos[super_id]) <= 0:
            best_idx = 0
        else:
            allowed = range(len(labels)) if allow_no_alert else range(1, len(labels))
            best_key = None
            best_idx = 0
            for threshold_idx in allowed:
                pred_count = int(predicted[threshold_idx, super_id])
                tp_count = int(tp[threshold_idx, super_id])
                m = _metrics_from_counts(pred_count, tp_count, int(cand_pos[super_id]), int(full_pos[super_id]), int(outside_pos[super_id]))
                threshold_sort = -1.0 if threshold_idx == 0 else float(values[threshold_idx])
                key = (
                    -1.0 if not np.isfinite(m["candidate_f1"]) else float(m["candidate_f1"]),
                    -1.0 if not np.isfinite(m["candidate_precision"]) else float(m["candidate_precision"]),
                    -1.0 if not np.isfinite(m["full_domain_recall"]) else float(m["full_domain_recall"]),
                    -pred_count,
                    threshold_sort,
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best_idx = threshold_idx
        selected_idx[super_id] = int(best_idx)
        is_no_alert = best_idx == 0
        selected_metrics = _metrics_from_counts(
            int(predicted[best_idx, super_id]),
            int(tp[best_idx, super_id]),
            int(cand_pos[super_id]),
            int(full_pos[super_id]),
            int(outside_pos[super_id]),
        )
        rows.append(
            {
                "policy_name": policy_name,
                "policy_family": policy_family,
                "supercell_id": int(super_id),
                "selected_threshold_option_index": int(best_idx),
                "selected_threshold_label": labels[best_idx],
                "selected_threshold": np.nan if is_no_alert else float(values[best_idx]),
                "no_alert_selected": bool(is_no_alert),
                "learn_candidate_positive_units": int(cand_pos[super_id]),
                "learn_full_positive_units": int(full_pos[super_id]),
                **{f"learn_{k}": v for k, v in selected_metrics.items() if k.startswith("candidate_") or k == "full_domain_recall"},
            }
        )
    no_alert_count = int(np.count_nonzero(selected_idx == 0))
    meta = {
        "policy_name": policy_name,
        "policy_family": policy_family,
        "learn_years": ",".join(map(str, [tensors["years"][i] for i in learn_year_indices])),
        "apply_years": "configured_by_policy",
        "leakage_flag": leakage_flag,
        "deployable_flag": bool(deployable_flag),
        "objective": objective,
        "threshold_grid": ",".join(labels),
        "n_supercells": n_super,
        "no_alert_supercells": no_alert_count,
        "real_threshold_supercells": int(n_super - no_alert_count),
        "notes": notes,
    }
    return selected_idx, rows, meta


def apply_threshold_policy(
    tensors: dict[str, Any],
    selected_idx_by_supercell: np.ndarray,
    year_index: int,
    pair_id: str,
    month_id: str,
    policy_name: str,
    policy_family: str,
    leakage_flag: str = "",
    deployable_flag: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selected = np.asarray(selected_idx_by_supercell, dtype=np.int16)
    super_idx = np.arange(selected.shape[0], dtype=np.int32)
    pred_by_super = tensors["predicted_candidate_units"][year_index, selected, super_idx].astype(np.int64)
    tp_by_super = tensors["candidate_tp"][year_index, selected, super_idx].astype(np.int64)
    candidate_positive = tensors["candidate_positive_units"][year_index].astype(np.int64)
    full_positive = tensors["full_positive_units"][year_index].astype(np.int64)
    outside_positive = tensors["outside_candidate_positive_units"][year_index].astype(np.int64)
    metrics = _metrics_from_counts(
        int(pred_by_super.sum()),
        int(tp_by_super.sum()),
        int(candidate_positive.sum()),
        int(full_positive.sum()),
        int(outside_positive.sum()),
    )
    year = int(tensors["years"][year_index])
    month = tensors["month_spec"]
    row = {
        "pair_id": pair_id,
        "policy_name": policy_name,
        "policy_family": policy_family,
        "month_id": month.month_id,
        "target_month": int(month.target_month_number),
        "target_month_name": month.month_name,
        "season_year": year,
        "split_name": "",
        "n_candidate_blocks": int(tensors["candidate_units"][year_index].sum()),
        **metrics,
        "label_mismatch_count_vs_burned_cube": int(tensors["label_mismatch_count_vs_burned_cube"][year_index]),
        "mean_selected_threshold_index": float(np.mean(selected)),
        "no_alert_supercells": int(np.count_nonzero(selected == 0)),
        "leakage_flag": leakage_flag,
        "deployable_flag": bool(deployable_flag),
    }
    if extra:
        row.update(extra)
    return row


def _policy_specs(config: PipelineConfig, years: list[int]) -> list[dict[str, Any]]:
    train_start, train_end = [int(v) for v in config.global_config["years"]["train_years"]]
    calibration = [int(v) for v in config.global_config["years"]["calibration_years"]]
    test = [int(v) for v in config.global_config["years"]["test_years"]]
    train = [year for year in years if train_start <= year <= train_end]
    train_cal = [year for year in years if year in set(train + calibration)]
    return [
        {
            "policy_name": "all_years_oracle",
            "policy_family": "all_years_oracle",
            "learn_years": years,
            "apply_years": years,
            "leakage_flag": "diagnostic_leaky_all_years",
            "deployable_flag": False,
            "notes": "Learns from all years, including test labels; diagnostic only.",
        },
        {
            "policy_name": "learn_2010_2018_apply_all",
            "policy_family": "learn_2010_2018_apply_all",
            "learn_years": train,
            "apply_years": years,
            "leakage_flag": "train_only_threshold_learning",
            "deployable_flag": True,
            "notes": "Learns thresholds on train years only and applies to all years.",
        },
        {
            "policy_name": "learn_2019_2020_apply_all",
            "policy_family": "learn_2019_2020_apply_all",
            "learn_years": [year for year in years if year in set(calibration)],
            "apply_years": years,
            "leakage_flag": "calibration_only_threshold_learning",
            "deployable_flag": True,
            "notes": "Learns thresholds on calibration years only; test-safe after model fixed.",
        },
        {
            "policy_name": "learn_2010_2020_apply_all",
            "policy_family": "learn_2010_2020_apply_all",
            "learn_years": train_cal,
            "apply_years": years,
            "leakage_flag": "train_plus_calibration_threshold_learning",
            "deployable_flag": True,
            "notes": "Learns thresholds on train plus calibration years; does not use test labels.",
        },
    ]


def run_policy_family(
    config: PipelineConfig,
    pair_id: str,
    tensors: dict[str, Any],
    policy_family: str,
    objective: str = "candidate_f1",
) -> dict[str, Any]:
    years = [int(y) for y in tensors["years"]]
    y_to_i = _year_index(years)
    metric_rows: list[dict[str, Any]] = []
    learning_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    selected_cache: dict[str, np.ndarray] = {}
    if policy_family in {"all_years_oracle", "learn_2010_2018_apply_all", "learn_2019_2020_apply_all", "learn_2010_2020_apply_all"}:
        spec = [s for s in _policy_specs(config, years) if s["policy_family"] == policy_family][0]
        learn_idx = [y_to_i[y] for y in spec["learn_years"] if y in y_to_i]
        selected, learn_rows, meta = learn_thresholds_for_supercells(
            tensors,
            learn_idx,
            spec["policy_name"],
            spec["policy_family"],
            objective=objective,
            leakage_flag=spec["leakage_flag"],
            deployable_flag=spec["deployable_flag"],
            notes=spec["notes"],
        )
        meta["apply_years"] = ",".join(map(str, spec["apply_years"]))
        selected_cache[spec["policy_name"]] = selected
        learning_rows.extend(learn_rows)
        meta_rows.append(meta)
        for year in spec["apply_years"]:
            if year in y_to_i:
                metric_rows.append(apply_threshold_policy(tensors, selected, y_to_i[year], pair_id, tensors["month_spec"].month_id, spec["policy_name"], spec["policy_family"], spec["leakage_flag"], spec["deployable_flag"]))
    elif policy_family == "leave_one_year_out":
        for apply_year in years:
            learn_years = [year for year in years if year != apply_year]
            selected, learn_rows, meta = learn_thresholds_for_supercells(
                tensors,
                [y_to_i[y] for y in learn_years],
                "leave_one_year_out",
                "leave_one_year_out",
                objective=objective,
                leakage_flag="diagnostic_leave_one_year_out_may_use_future_or_test_labels",
                deployable_flag=False,
                notes="For each apply year, learns from all other years; diagnostic only.",
            )
            meta["apply_years"] = str(apply_year)
            meta["apply_year"] = int(apply_year)
            learning_rows.extend(learn_rows)
            meta_rows.append(meta)
            selected_cache[f"leave_one_year_out__{apply_year}"] = selected
            metric_rows.append(apply_threshold_policy(tensors, selected, y_to_i[apply_year], pair_id, tensors["month_spec"].month_id, "leave_one_year_out", "leave_one_year_out", meta["leakage_flag"], False, {"apply_year": int(apply_year)}))
    elif policy_family == "rolling_past_years":
        for apply_year in years:
            learn_years = [year for year in years if year < apply_year]
            selected, learn_rows, meta = learn_thresholds_for_supercells(
                tensors,
                [y_to_i[y] for y in learn_years],
                "rolling_past_years",
                "rolling_past_years",
                objective=objective,
                leakage_flag="past_years_only" if learn_years else "no_prior_years_no_alert_fallback",
                deployable_flag=True,
                notes="Learns from previous available years only; first year falls back to NO_ALERT.",
            )
            meta["apply_years"] = str(apply_year)
            meta["apply_year"] = int(apply_year)
            learning_rows.extend(learn_rows)
            meta_rows.append(meta)
            selected_cache[f"rolling_past_years__{apply_year}"] = selected
            metric_rows.append(apply_threshold_policy(tensors, selected, y_to_i[apply_year], pair_id, tensors["month_spec"].month_id, "rolling_past_years", "rolling_past_years", meta["leakage_flag"], True, {"apply_year": int(apply_year)}))
    elif policy_family == "single_learn_year_transfer":
        for learn_year in years:
            selected, learn_rows, meta = learn_thresholds_for_supercells(
                tensors,
                [y_to_i[learn_year]],
                f"single_learn_year_{learn_year}_transfer",
                "single_learn_year_transfer",
                objective=objective,
                leakage_flag="diagnostic_single_year_transfer",
                deployable_flag=False,
                notes="Learns from one year and applies to every requested year; transfer diagnostic.",
            )
            meta["apply_years"] = ",".join(map(str, years))
            meta["single_transfer_learn_year"] = int(learn_year)
            learning_rows.extend(learn_rows)
            meta_rows.append(meta)
            selected_cache[f"single_learn_year_{learn_year}_transfer"] = selected
            for apply_year in years:
                metric_rows.append(
                    apply_threshold_policy(
                        tensors,
                        selected,
                        y_to_i[apply_year],
                        pair_id,
                        tensors["month_spec"].month_id,
                        f"single_learn_year_{learn_year}_transfer",
                        "single_learn_year_transfer",
                        "diagnostic_single_year_transfer",
                        False,
                        {"single_transfer_learn_year": int(learn_year), "single_transfer_apply_year": int(apply_year)},
                    )
                )
    else:
        raise ValueError(f"Unknown policy family: {policy_family}")
    return {
        "metric_rows": metric_rows,
        "learning_rows": learning_rows,
        "meta_rows": meta_rows,
        "selected_threshold_cache": selected_cache,
    }


def run_all_policy_families(
    config: PipelineConfig,
    pair_id: str,
    tensors_by_month: dict[str, dict[str, Any]],
    objective: str = "candidate_f1",
) -> dict[str, Any]:
    metric_rows: list[dict[str, Any]] = []
    learning_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    selected_cache: dict[tuple[str, str], np.ndarray] = {}
    for month_id, tensors in tensors_by_month.items():
        tensors["month_spec"] = config.get_month_spec(month_id)
        for family in POLICY_FAMILIES:
            result = run_policy_family(config, pair_id, tensors, family, objective=objective)
            metric_rows.extend(result["metric_rows"])
            learning_rows.extend(result["learning_rows"])
            meta_rows.extend(result["meta_rows"])
            for policy_name, selected in result["selected_threshold_cache"].items():
                selected_cache[(month_id, policy_name)] = selected
    return {
        "metric_rows": metric_rows,
        "learning_rows": learning_rows,
        "meta_rows": meta_rows,
        "selected_threshold_cache": selected_cache,
    }


def write_threshold_learning_outputs(
    config: PipelineConfig,
    pair_id: str,
    learning_result: dict[str, Any],
    policy_metrics_by_year: pd.DataFrame,
    policy_metrics_combined_by_split: pd.DataFrame,
    focus_test_comparison: pd.DataFrame,
    single_transfer_matrix: pd.DataFrame,
) -> dict[str, str]:
    dirs = _audit_dirs(config, pair_id)
    ensure_dir(dirs["audits"])
    paths = {
        "threshold_learning_meta": dirs["audits"] / "threshold_learning_meta.csv",
        "threshold_learning_by_supercell": dirs["audits"] / "threshold_learning_by_supercell.csv",
        "policy_metrics_by_year": dirs["audits"] / "policy_metrics_by_year.csv",
        "policy_metrics_combined_by_split": dirs["audits"] / "policy_metrics_combined_by_split.csv",
        "focus_test_policy_comparison": dirs["audits"] / "FOCUS_test_2021_2022_policy_comparison.csv",
        "single_learn_year_transfer_matrix": dirs["audits"] / "single_learn_year_transfer_matrix.csv",
    }
    atomic_write_csv(pd.DataFrame(learning_result["meta_rows"]), paths["threshold_learning_meta"])
    atomic_write_csv(pd.DataFrame(learning_result["learning_rows"]), paths["threshold_learning_by_supercell"])
    atomic_write_csv(policy_metrics_by_year, paths["policy_metrics_by_year"])
    atomic_write_csv(policy_metrics_combined_by_split, paths["policy_metrics_combined_by_split"])
    atomic_write_csv(focus_test_comparison, paths["focus_test_policy_comparison"])
    atomic_write_csv(single_transfer_matrix, paths["single_learn_year_transfer_matrix"])
    return {key: str(path) for key, path in paths.items()}
