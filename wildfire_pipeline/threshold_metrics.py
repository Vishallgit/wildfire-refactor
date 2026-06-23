from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config


EXPECTED_POLICY_METRIC_COLUMNS = [
    "pair_id",
    "policy_name",
    "policy_family",
    "month_id",
    "target_month",
    "target_month_name",
    "season_year",
    "split_name",
    "n_candidate_blocks",
    "candidate_positive_units",
    "full_positive_units",
    "outside_candidate_positive_units",
    "candidate_recall_ceiling",
    "selected_alerts_candidate",
    "true_positives_candidate",
    "false_positives_candidate",
    "false_negatives_candidate",
    "candidate_precision",
    "candidate_recall",
    "candidate_f1",
    "full_domain_recall",
    "label_mismatch_count_vs_burned_cube",
]


def safe_precision_recall_f1(tp: int | float, fp: int | float, fn: int | float) -> dict[str, float]:
    tp_f = float(tp)
    fp_f = float(fp)
    fn_f = float(fn)
    precision = tp_f / (tp_f + fp_f) if (tp_f + fp_f) else float("nan")
    recall = tp_f / (tp_f + fn_f) if (tp_f + fn_f) else float("nan")
    f1 = 2.0 * precision * recall / (precision + recall) if np.isfinite(precision) and np.isfinite(recall) and (precision + recall) else float("nan")
    return {"candidate_precision": precision, "candidate_recall": recall, "candidate_f1": f1}


def compute_confusion_metrics(tp: int, fp: int, fn: int) -> dict[str, Any]:
    base = safe_precision_recall_f1(tp, fp, fn)
    return {
        "true_positives_candidate": int(tp),
        "false_positives_candidate": int(fp),
        "false_negatives_candidate": int(fn),
        **base,
    }


def split_name_for_year(config: PipelineConfig | None, season_year: int) -> str:
    cfg = config or load_pipeline_config()
    year = int(season_year)
    years = cfg.global_config["years"]
    train_start, train_end = [int(v) for v in years["train_years"]]
    calibration = {int(v) for v in years["calibration_years"]}
    test = {int(v) for v in years["test_years"]}
    if train_start <= year <= train_end:
        return "train_2010_2018"
    if year in calibration:
        return "calibration_2019_2020"
    if year in test:
        return "test_2021_2022"
    return "other"


def _years_for_split(config: PipelineConfig, split_name: str, requested_years: set[int]) -> list[int]:
    years = config.global_config["years"]
    train_start, train_end = [int(v) for v in years["train_years"]]
    train = list(range(train_start, train_end + 1))
    calibration = [int(v) for v in years["calibration_years"]]
    test = [int(v) for v in years["test_years"]]
    mapping = {
        "train_2010_2018": train,
        "calibration_2019_2020": calibration,
        "test_2021_2022": test,
        "focus_test_2021_2022": test,
        "all_2010_2022": train + calibration + test,
    }
    return [year for year in mapping[split_name] if year in requested_years]


def compute_policy_metrics_by_year(rows: list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(rows).copy()
    if df.empty:
        return pd.DataFrame(columns=EXPECTED_POLICY_METRIC_COLUMNS)
    for col in EXPECTED_POLICY_METRIC_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[EXPECTED_POLICY_METRIC_COLUMNS + [c for c in df.columns if c not in EXPECTED_POLICY_METRIC_COLUMNS]]


def compute_policy_metrics_combined_by_split(
    config: PipelineConfig | None,
    policy_metrics_by_year: pd.DataFrame,
) -> pd.DataFrame:
    cfg = config or load_pipeline_config()
    if policy_metrics_by_year.empty:
        return pd.DataFrame()
    requested_years = {int(v) for v in policy_metrics_by_year["season_year"].dropna().astype(int).unique()}
    split_names = ["train_2010_2018", "calibration_2019_2020", "test_2021_2022", "focus_test_2021_2022", "all_2010_2022"]
    rows: list[dict[str, Any]] = []
    group_cols = ["pair_id", "policy_name", "policy_family", "month_id", "target_month", "target_month_name"]
    for split_name in split_names:
        split_years = set(_years_for_split(cfg, split_name, requested_years))
        if not split_years:
            continue
        d_split = policy_metrics_by_year[policy_metrics_by_year["season_year"].astype(int).isin(split_years)]
        for keys, group in d_split.groupby(group_cols, sort=True):
            pair_id, policy_name, policy_family, month_id, target_month, target_month_name = keys
            selected = int(group["selected_alerts_candidate"].sum())
            tp = int(group["true_positives_candidate"].sum())
            fp = int(group["false_positives_candidate"].sum())
            cand_pos = int(group["candidate_positive_units"].sum())
            full_pos = int(group["full_positive_units"].sum())
            outside_pos = int(group["outside_candidate_positive_units"].sum())
            fn = int(cand_pos - tp)
            metrics = compute_confusion_metrics(tp, fp, fn)
            rows.append(
                {
                    "pair_id": pair_id,
                    "policy_name": policy_name,
                    "policy_family": policy_family,
                    "month_id": month_id,
                    "target_month": int(target_month),
                    "target_month_name": target_month_name,
                    "split_name": split_name,
                    "years": ",".join(map(str, sorted(split_years))),
                    "n_years": len(split_years),
                    "n_candidate_blocks": int(group["n_candidate_blocks"].sum()),
                    "candidate_positive_units": cand_pos,
                    "full_positive_units": full_pos,
                    "outside_candidate_positive_units": outside_pos,
                    "candidate_recall_ceiling": float(cand_pos / full_pos) if full_pos else float("nan"),
                    "selected_alerts_candidate": selected,
                    **metrics,
                    "full_domain_recall": float(tp / full_pos) if full_pos else float("nan"),
                    "label_mismatch_count_vs_burned_cube": int(group["label_mismatch_count_vs_burned_cube"].sum()),
                }
            )
    return pd.DataFrame(rows)


def compute_focus_test_comparison(policy_metrics_combined_by_split: pd.DataFrame) -> pd.DataFrame:
    if policy_metrics_combined_by_split.empty:
        return policy_metrics_combined_by_split.copy()
    focus = policy_metrics_combined_by_split[
        policy_metrics_combined_by_split["split_name"].isin(["test_2021_2022", "focus_test_2021_2022"])
    ].copy()
    sort_cols = [c for c in ["pair_id", "month_id", "candidate_f1", "full_domain_recall"] if c in focus.columns]
    if sort_cols:
        focus = focus.sort_values(sort_cols, ascending=[True, True, False, False][: len(sort_cols)])
    return focus


def compute_single_learn_year_transfer_matrix(policy_metrics_by_year: pd.DataFrame) -> pd.DataFrame:
    if policy_metrics_by_year.empty or "single_transfer_learn_year" not in policy_metrics_by_year.columns:
        return pd.DataFrame()
    d = policy_metrics_by_year[policy_metrics_by_year["policy_family"] == "single_learn_year_transfer"].copy()
    if d.empty:
        return pd.DataFrame()
    rows = []
    for keys, group in d.groupby(["pair_id", "month_id", "target_month", "target_month_name", "single_transfer_learn_year", "single_transfer_apply_year"], sort=True):
        pair_id, month_id, target_month, target_month_name, learn_year, apply_year = keys
        selected = int(group["selected_alerts_candidate"].sum())
        tp = int(group["true_positives_candidate"].sum())
        fp = int(group["false_positives_candidate"].sum())
        cand_pos = int(group["candidate_positive_units"].sum())
        full_pos = int(group["full_positive_units"].sum())
        fn = cand_pos - tp
        rows.append(
            {
                "pair_id": pair_id,
                "month_id": month_id,
                "target_month": int(target_month),
                "target_month_name": target_month_name,
                "single_transfer_learn_year": int(learn_year),
                "single_transfer_apply_year": int(apply_year),
                "selected_alerts_candidate": selected,
                "candidate_positive_units": cand_pos,
                "full_positive_units": full_pos,
                **compute_confusion_metrics(tp, fp, fn),
                "full_domain_recall": float(tp / full_pos) if full_pos else float("nan"),
            }
        )
    return pd.DataFrame(rows)
