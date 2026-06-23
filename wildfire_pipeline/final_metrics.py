from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_write_csv, ensure_dir
from wildfire_pipeline.path_resolver import resolve_pair_paths


EXPECTED_FINAL_METRIC_COLUMNS = [
    "pair_id",
    "month_id",
    "target_month",
    "target_month_name",
    "season_year",
    "target_calendar_year",
    "n_candidate_blocks",
    "candidate_positive_units",
    "full_positive_units",
    "outside_candidate_positive_units",
    "candidate_recall_ceiling",
    "final_alerts_candidate",
    "final_true_positives_candidate",
    "final_false_positives_candidate",
    "final_false_negatives_candidate",
    "candidate_precision",
    "candidate_recall",
    "candidate_f1",
    "full_domain_recall",
    "label_mismatch_count_vs_burned_cube",
    "region1_selected",
    "region2_selected",
    "region3_selected",
    "region4_selected",
    "outside_selected",
]


def safe_precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    tp_i = int(tp)
    fp_i = int(fp)
    fn_i = int(fn)
    precision = float(tp_i / (tp_i + fp_i)) if (tp_i + fp_i) else None
    recall = float(tp_i / (tp_i + fn_i)) if (tp_i + fn_i) else None
    if precision is None or recall is None or (precision + recall) == 0:
        f1 = None
    else:
        f1 = float(2 * precision * recall / (precision + recall))
    return {"precision": precision, "recall": recall, "f1": f1}


def _safe_div(numerator: int, denominator: int) -> float | None:
    return float(int(numerator) / int(denominator)) if int(denominator) else None


def compute_final_policy_metrics(
    config: PipelineConfig | None,
    pair_id: str,
    month_id: str | int,
    season_year: int,
    context: dict[str, Any],
    policy_result: dict[str, Any],
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    month = cfg.get_month_spec(month_id)
    y = np.asarray(context["y_true"], dtype=np.uint8)
    selected = np.asarray(policy_result["selected_bool_candidate"], dtype=np.bool_)
    if y.shape != selected.shape:
        raise ValueError(f"y shape {y.shape} != selected shape {selected.shape}")
    candidate_positive = int(y.sum(dtype=np.uint64))
    outside_positive = int(np.asarray(context["outside_candidate_positive_block_id"], dtype=np.int32).shape[0])
    full_positive = int(candidate_positive + outside_positive)
    tp = int(np.count_nonzero(selected & (y > 0)))
    fp = int(np.count_nonzero(selected & (y == 0)))
    fn = int(np.count_nonzero((~selected) & (y > 0)))
    prf = safe_precision_recall_f1(tp, fp, fn)
    counts = policy_result.get("counts", {})
    label_mismatch = context.get("label_mismatch_count_vs_burned_cube")
    if label_mismatch is None:
        label_mismatch = context.get("label_mismatch_count_vs_stage5_sidecar", 0)
    return {
        "pair_id": pair_id,
        "month_id": month.month_id,
        "target_month": int(month.target_month_number),
        "target_month_name": month.month_name,
        "season_year": int(season_year),
        "target_calendar_year": int(season_year) + int(month.target_calendar_year_offset_from_season_year),
        "n_candidate_blocks": int(y.shape[0]),
        "candidate_positive_units": candidate_positive,
        "full_positive_units": full_positive,
        "outside_candidate_positive_units": outside_positive,
        "candidate_recall_ceiling": _safe_div(candidate_positive, full_positive),
        "final_alerts_candidate": int(selected.sum(dtype=np.uint64)),
        "final_true_positives_candidate": tp,
        "final_false_positives_candidate": fp,
        "final_false_negatives_candidate": fn,
        "candidate_precision": prf["precision"],
        "candidate_recall": prf["recall"],
        "candidate_f1": prf["f1"],
        "full_domain_recall": _safe_div(tp, full_positive),
        "label_mismatch_count_vs_burned_cube": int(label_mismatch or 0),
        "region1_selected": int(counts.get("region1_selected", 0)),
        "region2_selected": int(counts.get("region2_selected", 0)),
        "region3_selected": int(counts.get("region3_selected", 0)),
        "region4_selected": int(counts.get("region4_selected", 0)),
        "outside_selected": int(counts.get("outside_selected", 0)),
    }


def compute_final_metrics_by_year(rows: list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=EXPECTED_FINAL_METRIC_COLUMNS)
    return df[[col for col in EXPECTED_FINAL_METRIC_COLUMNS if col in df.columns]]


def _aggregate_metric_group(group: pd.DataFrame, group_cols: list[str]) -> dict[str, Any]:
    first = group.iloc[0].to_dict()
    out = {col: first[col] for col in group_cols if col in first}
    sum_cols = [
        "n_candidate_blocks",
        "candidate_positive_units",
        "full_positive_units",
        "outside_candidate_positive_units",
        "final_alerts_candidate",
        "final_true_positives_candidate",
        "final_false_positives_candidate",
        "final_false_negatives_candidate",
        "label_mismatch_count_vs_burned_cube",
        "region1_selected",
        "region2_selected",
        "region3_selected",
        "region4_selected",
        "outside_selected",
    ]
    for col in sum_cols:
        out[col] = int(pd.to_numeric(group[col], errors="coerce").fillna(0).sum()) if col in group.columns else 0
    prf = safe_precision_recall_f1(
        out["final_true_positives_candidate"],
        out["final_false_positives_candidate"],
        out["final_false_negatives_candidate"],
    )
    out["candidate_precision"] = prf["precision"]
    out["candidate_recall"] = prf["recall"]
    out["candidate_f1"] = prf["f1"]
    out["candidate_recall_ceiling"] = _safe_div(out["candidate_positive_units"], out["full_positive_units"])
    out["full_domain_recall"] = _safe_div(out["final_true_positives_candidate"], out["full_positive_units"])
    return out


def compute_final_metrics_combined(
    metrics_by_year: pd.DataFrame,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    if metrics_by_year.empty:
        return pd.DataFrame(columns=[*(group_cols or []), *EXPECTED_FINAL_METRIC_COLUMNS])
    group_cols = group_cols or ["pair_id", "month_id", "target_month", "target_month_name"]
    rows = [_aggregate_metric_group(group, group_cols) for _, group in metrics_by_year.groupby(group_cols, dropna=False, sort=False)]
    return pd.DataFrame(rows)


def compute_final_metrics_combined_focus_years(
    metrics_by_year: pd.DataFrame,
    focus_years: list[int] | tuple[int, ...] | range,
) -> pd.DataFrame:
    if metrics_by_year.empty:
        return compute_final_metrics_combined(metrics_by_year)
    focus_set = {int(y) for y in focus_years}
    focus = metrics_by_year[metrics_by_year["season_year"].astype(int).isin(focus_set)].copy()
    combined = compute_final_metrics_combined(focus)
    if not combined.empty:
        combined["focus_years"] = ",".join(str(y) for y in sorted(focus_set))
    return combined


def write_final_metric_reports(
    config: PipelineConfig | None,
    pair_id: str,
    metrics_rows: list[dict[str, Any]] | pd.DataFrame,
    focus_years: list[int] | tuple[int, ...] | range,
) -> dict[str, str]:
    cfg = config or load_pipeline_config()
    root = resolve_pair_paths(pair_id, cfg)["final_output_root"] / "audits"
    ensure_dir(root)
    by_year = compute_final_metrics_by_year(metrics_rows)
    combined = compute_final_metrics_combined(by_year)
    focus = compute_final_metrics_combined_focus_years(by_year, focus_years)
    paths = {
        "final_policy_metrics_by_year": root / "final_policy_metrics_by_year.csv",
        "final_policy_metrics_combined": root / "final_policy_metrics_combined.csv",
        "final_policy_metrics_combined_focus": root / "final_policy_metrics_combined_2021_2022.csv",
    }
    atomic_write_csv(by_year, paths["final_policy_metrics_by_year"])
    atomic_write_csv(combined, paths["final_policy_metrics_combined"])
    atomic_write_csv(focus, paths["final_policy_metrics_combined_focus"])
    return {key: str(path) for key, path in paths.items()}
