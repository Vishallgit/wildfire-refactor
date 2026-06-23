#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 7A calibration-only policy selector. Reads calibration score "
            "files from run_stage7a_score_august_calibration.py and freezes one "
            "policy per August region. It never reads test labels."
        )
    )
    parser.add_argument("--stage7a-config", type=Path, default=PROJECT_ROOT / "configs" / "stage7a_august_policy_selection.yaml")
    parser.add_argument(
        "--parent-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument("--score-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--month", default=None)
    parser.add_argument("--regions", nargs="+", default=None)
    parser.add_argument("--execute-policy-selection", action="store_true")
    parser.add_argument("--write-doc", action="store_true")
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return payload


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_commit() -> str | None:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return None


def selected_month(args: argparse.Namespace, cfg: dict[str, Any]) -> str:
    return str(args.month or cfg["default_scope"]["month"]).lower()


def selected_regions(args: argparse.Namespace, cfg: dict[str, Any]) -> list[str]:
    source = args.regions if args.regions is not None else cfg["default_scope"]["regions"]
    return [str(region).upper() for region in source]


def score_root(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.score_root is not None:
        return args.score_root
    return args.parent_root / str(cfg["scoring"]["output_dir"])


def output_root(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.output_root is not None:
        return args.output_root
    return args.parent_root / str(cfg["policy_search"]["output_dir"])


def validate_score_inputs(score_root_path: Path, cfg: dict[str, Any], month: str, regions: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    scoring_report = score_root_path / str(cfg["scoring"]["validation_report_json"])
    checks.append({"name": "scoring_report_exists", "ok": scoring_report.exists(), "detail": str(scoring_report)})
    if not scoring_report.exists():
        errors.append(f"Missing scoring report: {scoring_report}")
    else:
        payload = read_json(scoring_report)
        checks.append({"name": "scoring_report_ok", "ok": bool(payload.get("ok")), "detail": str(payload.get("ok"))})
        summary = payload.get("summary", {}) if isinstance(payload.get("summary"), dict) else {}
        checks.append({"name": "scoring_test_split_not_scored", "ok": not bool(summary.get("test_split_scored")), "detail": str(summary.get("test_split_scored"))})
        if not payload.get("ok"):
            errors.append(f"Scoring report is not ok: {scoring_report}")
        if summary.get("split") != "calibration":
            errors.append(f"Scoring split is not calibration: {summary.get('split')}")
        if summary.get("test_split_scored"):
            errors.append("Scoring report says test split was scored; refusing policy selection.")
    for region in regions:
        npz_path = score_root_path / str(cfg["scoring"]["scores_subdir"]) / month / region / str(cfg["scoring"]["score_npz_name"])
        checks.append({"name": f"{month}_{region}_score_npz_exists", "ok": npz_path.exists(), "detail": str(npz_path)})
        if not npz_path.exists():
            errors.append(f"Missing score file for {month}/{region}: {npz_path}")
    return checks, errors


def load_scores(score_root_path: Path, cfg: dict[str, Any], month: str, region: str) -> dict[str, np.ndarray]:
    path = score_root_path / str(cfg["scoring"]["scores_subdir"]) / month / region / str(cfg["scoring"]["score_npz_name"])
    payload = np.load(path, allow_pickle=False)
    return {
        "row_id": np.asarray(payload["row_id"], dtype=np.uint32),
        "target_month_index": np.asarray(payload["target_month_index"], dtype=np.uint16),
        "score": np.asarray(payload["score"], dtype=np.float32),
        "label": np.asarray(payload["label"], dtype=np.uint8),
    }


def metric_from_mask(label: np.ndarray, selected: np.ndarray) -> dict[str, Any]:
    selected = selected.astype(bool, copy=False)
    label_bool = label.astype(bool, copy=False)
    tp = int(np.count_nonzero(selected & label_bool))
    fp = int(np.count_nonzero(selected & ~label_bool))
    fn = int(np.count_nonzero(~selected & label_bool))
    alerts = int(np.count_nonzero(selected))
    positives = int(np.count_nonzero(label_bool))
    precision = tp / alerts if alerts else 0.0
    recall = tp / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "rows": int(label.size),
        "positives": positives,
        "alerts": alerts,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def select_top_k_per_month(score: np.ndarray, target_month_index: np.ndarray, top_k: int) -> np.ndarray:
    selected = np.zeros(score.shape[0], dtype=bool)
    if top_k <= 0:
        return selected
    for month_index in np.unique(target_month_index):
        idx = np.flatnonzero(target_month_index == month_index)
        if idx.size == 0:
            continue
        k = min(int(top_k), int(idx.size))
        local = idx[np.argpartition(score[idx], -k)[-k:]]
        selected[local] = True
    return selected


def candidate_masks(cfg: dict[str, Any], score: np.ndarray, target_month_index: np.ndarray) -> list[tuple[dict[str, Any], np.ndarray]]:
    candidates: list[tuple[dict[str, Any], np.ndarray]] = []
    candidates.append(({"policy_type": "no_alert", "threshold": None, "top_k_per_target_month": 0}, np.zeros(score.shape[0], dtype=bool)))
    for threshold in cfg["policy_search"]["threshold_grid"]:
        threshold_f = float(threshold)
        candidates.append(
            (
                {"policy_type": "threshold", "threshold": threshold_f, "top_k_per_target_month": None},
                score >= threshold_f,
            )
        )
    for top_k in cfg["policy_search"]["top_k_per_target_month_grid"]:
        top_k_i = int(top_k)
        candidates.append(
            (
                {"policy_type": "top_k_per_target_month", "threshold": None, "top_k_per_target_month": top_k_i},
                select_top_k_per_month(score, target_month_index, top_k_i),
            )
        )
    for threshold in cfg["policy_search"]["hybrid_threshold_grid"]:
        for top_k in cfg["policy_search"]["hybrid_top_k_per_target_month_grid"]:
            threshold_f = float(threshold)
            top_k_i = int(top_k)
            candidates.append(
                (
                    {"policy_type": "threshold_or_top_k_per_target_month", "threshold": threshold_f, "top_k_per_target_month": top_k_i},
                    (score >= threshold_f) | select_top_k_per_month(score, target_month_index, top_k_i),
                )
            )
    return candidates


def score_candidate_for_sort(row: dict[str, Any], cfg: dict[str, Any]) -> tuple[float, ...]:
    objective = str(cfg["policy_search"]["objective"])
    values: list[float] = [float(row.get(objective, 0.0) or 0.0)]
    for tie in cfg["policy_search"]["tie_breakers"]:
        if tie == "negative_alerts":
            values.append(-float(row.get("alerts", 0) or 0))
        else:
            values.append(float(row.get(str(tie), 0.0) or 0.0))
    return tuple(values)


def evaluate_region_candidates(cfg: dict[str, Any], month: str, region: str, scores: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray, list[str]]:
    label = scores["label"]
    score = scores["score"]
    target_month_index = scores["target_month_index"]
    warnings: list[str] = []
    positives = int(label.sum())
    min_auto = int(cfg["policy_search"]["min_calibration_positives_for_automatic_selection"])
    candidate_rows: list[dict[str, Any]] = []

    for candidate_id, (policy, selected) in enumerate(candidate_masks(cfg, score, target_month_index)):
        metrics = metric_from_mask(label, selected)
        candidate_rows.append(
            {
                "month": month,
                "region": region,
                "candidate_id": candidate_id,
                "policy_id": f"{region}_{candidate_id:04d}_{policy['policy_type']}",
                **policy,
                **metrics,
            }
        )

    if positives < min_auto:
        warnings.append(
            f"{month}/{region} has only {positives} calibration positives; "
            f"using {cfg['policy_search']['zero_positive_strategy']}."
        )
        selected_row = next(row for row in candidate_rows if row["policy_type"] == "no_alert")
        selected_mask = np.zeros(label.shape[0], dtype=bool)
        selected_row = {
            **selected_row,
            "selected_by": "zero_positive_calibration_guard",
            "selection_warning": warnings[-1],
            "policy_id": str(cfg["policy_search"]["no_alert_policy_id"]),
        }
        return candidate_rows, selected_row, selected_mask, warnings

    selected_row = max(candidate_rows, key=lambda row: score_candidate_for_sort(row, cfg))
    selected_policy = {
        "policy_type": selected_row["policy_type"],
        "threshold": selected_row.get("threshold"),
        "top_k_per_target_month": selected_row.get("top_k_per_target_month"),
    }
    selected_mask = next(
        mask
        for policy, mask in candidate_masks(cfg, score, target_month_index)
        if policy == selected_policy
    )
    selected_row = {**selected_row, "selected_by": f"max_{cfg['policy_search']['objective']}_on_calibration", "selection_warning": ""}
    return candidate_rows, selected_row, selected_mask, warnings


def write_policy_yaml(path: Path, cfg: dict[str, Any], month: str, selected_rows: list[dict[str, Any]], overall: dict[str, Any]) -> None:
    payload = {
        "schema_version": 1,
        "stage": "stage7a_august_policy_selection",
        "created_at_utc": iso_now(),
        "month": month,
        "selection_split": "calibration",
        "test_labels_used_for_selection": False,
        "objective": cfg["policy_search"]["objective"],
        "overall_calibration_metrics": overall,
        "regions": {},
    }
    for row in selected_rows:
        payload["regions"][row["region"]] = {
            "policy_id": row["policy_id"],
            "policy_type": row["policy_type"],
            "threshold": None if pd.isna(row.get("threshold")) else row.get("threshold"),
            "top_k_per_target_month": None if pd.isna(row.get("top_k_per_target_month")) else row.get("top_k_per_target_month"),
            "selected_by": row["selected_by"],
            "calibration_metrics": {
                "rows": int(row["rows"]),
                "positives": int(row["positives"]),
                "alerts": int(row["alerts"]),
                "tp": int(row["tp"]),
                "fp": int(row["fp"]),
                "fn": int(row["fn"]),
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1"]),
            },
        }
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=True)
    tmp.replace(path)


def write_doc(path: Path, validation: dict[str, Any], selected_df: pd.DataFrame, overall: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    lines = [
        "# Stage 7A August Policy Selection Report",
        "",
        f"Generated at UTC: `{validation['created_at_utc']}`",
        f"Status: `{'PASS' if validation['ok'] else 'FAIL'}`",
        "",
        "Stage 7A selects policies using calibration labels only. Test years are not read.",
        "",
        "## Selected Policies",
        "",
    ]
    if selected_df.empty:
        lines.append("No selected policy rows were written.")
    else:
        for row in selected_df.sort_values(["region"]).to_dict("records"):
            lines.append(
                f"- `{row['region']}`: `{row['policy_type']}`, threshold=`{row.get('threshold')}`, "
                f"top_k_per_target_month=`{row.get('top_k_per_target_month')}`, "
                f"precision=`{row['precision']}`, recall=`{row['recall']}`, f1=`{row['f1']}`"
            )
    lines.extend(
        [
            "",
            "## Overall Calibration Metrics",
            "",
            f"- Alerts: `{overall.get('alerts')}`",
            f"- TP: `{overall.get('tp')}`",
            f"- Precision: `{overall.get('precision')}`",
            f"- Recall: `{overall.get('recall')}`",
            f"- F1: `{overall.get('f1')}`",
        ]
    )
    if validation["warnings"]:
        lines.extend(["", "## Warnings", ""])
        for warning in validation["warnings"]:
            lines.append(f"- {warning}")
    if validation["errors"]:
        lines.extend(["", "## Errors", ""])
        for error in validation["errors"]:
            lines.append(f"- {error}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    cfg = read_yaml(args.stage7a_config)
    month = selected_month(args, cfg)
    regions = selected_regions(args, cfg)
    score_root_path = score_root(args, cfg)
    out_root = ensure_dir(output_root(args, cfg))

    checks, errors = validate_score_inputs(score_root_path, cfg, month, regions)
    checks.extend(
        [
            {"name": "no_training", "ok": True, "detail": "Policy selector reads score files only."},
            {"name": "no_feature_rebuild", "ok": True, "detail": "Policy selector does not touch feature generation."},
            {"name": "calibration_only_selection", "ok": True, "detail": "Only Stage 7A calibration score files are read."},
            {"name": "test_labels_not_used", "ok": True, "detail": "No test score or label inputs are accepted."},
        ]
    )

    candidate_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    selected_counts = {"rows": 0, "positives": 0, "alerts": 0, "tp": 0, "fp": 0, "fn": 0}

    if args.execute_policy_selection and not errors:
        for region in regions:
            scores = load_scores(score_root_path, cfg, month, region)
            region_candidates, selected, selected_mask, region_warnings = evaluate_region_candidates(cfg, month, region, scores)
            candidate_rows.extend(region_candidates)
            selected_rows.append(selected)
            warnings.extend(region_warnings)
            selected_metrics = metric_from_mask(scores["label"], selected_mask)
            for key in selected_counts:
                selected_counts[key] += int(selected_metrics[key])
    else:
        for region in regions:
            selected_rows.append({"month": month, "region": region, "planned_only": True})

    precision = selected_counts["tp"] / selected_counts["alerts"] if selected_counts["alerts"] else 0.0
    recall = selected_counts["tp"] / selected_counts["positives"] if selected_counts["positives"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    overall = {**selected_counts, "precision": precision, "recall": recall, "f1": f1}

    candidate_df = pd.DataFrame(candidate_rows)
    selected_df = pd.DataFrame(selected_rows)
    overall_df = pd.DataFrame([{ "month": month, "split": "calibration", **overall }])
    atomic_write_csv(candidate_df, out_root / cfg["policy_search"]["candidate_metrics_csv"])
    atomic_write_csv(selected_df, out_root / cfg["policy_search"]["selected_policy_csv"])
    atomic_write_csv(overall_df, out_root / cfg["policy_search"]["calibration_metrics_overall_csv"])

    policy_yaml_path = out_root / cfg["policy_search"]["selected_policy_yaml"]
    if args.execute_policy_selection and not errors:
        write_policy_yaml(policy_yaml_path, cfg, month, selected_rows, overall)

    no_test_audit = {
        "passed": True,
        "test_labels_not_used_for_policy_selection": True,
        "test_scores_not_loaded": True,
        "selection_split": "calibration",
        "test_reporting_deferred_to_stage7b": True,
        "no_feature_rebuild": True,
        "no_training": True,
    }
    atomic_write_json(out_root / cfg["policy_search"]["no_test_selection_audit_json"], no_test_audit)

    stamp = {
        "stage": "stage7a_august_policy_selection",
        "created_at_utc": iso_now(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "git_commit": git_commit(),
        "command": " ".join(sys.argv),
        "project_root": str(PROJECT_ROOT),
        "parent_root": str(args.parent_root),
        "score_root": str(score_root_path),
        "output_root": str(out_root),
        "test_labels_used_for_selection": False,
    }
    atomic_write_json(out_root / cfg["policy_search"]["reproducibility_stamp_json"], stamp)

    outputs = {
        "candidate_metrics_csv": str(out_root / cfg["policy_search"]["candidate_metrics_csv"]),
        "selected_policy_csv": str(out_root / cfg["policy_search"]["selected_policy_csv"]),
        "selected_policy_yaml": str(policy_yaml_path),
        "calibration_metrics_overall_csv": str(out_root / cfg["policy_search"]["calibration_metrics_overall_csv"]),
        "no_test_selection_audit_json": str(out_root / cfg["policy_search"]["no_test_selection_audit_json"]),
        "validation_report_json": str(out_root / cfg["policy_search"]["validation_report_json"]),
        "reproducibility_stamp_json": str(out_root / cfg["policy_search"]["reproducibility_stamp_json"]),
    }
    if args.write_doc:
        outputs["doc"] = str(PROJECT_ROOT / cfg["output"]["docs_file"])

    validation = {
        "ok": len(errors) == 0,
        "created_at_utc": iso_now(),
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "summary": {
            "month": month,
            "regions": regions,
            "execute_policy_selection": bool(args.execute_policy_selection),
            "candidate_rows": len(candidate_rows),
            "selected_policy_rows": len(selected_rows),
            "overall_calibration_metrics": overall,
            "no_training": True,
            "no_feature_rebuild": True,
            "test_labels_used_for_selection": False,
        },
        "outputs": outputs,
    }
    atomic_write_json(out_root / cfg["policy_search"]["validation_report_json"], validation)
    if args.write_doc:
        write_doc(PROJECT_ROOT / cfg["output"]["docs_file"], validation, selected_df, overall)

    if args.print_summary:
        print("Stage 7A Policy Selection")
        print("-------------------------")
        print(f"Status: {'PASS' if validation['ok'] else 'FAIL'}")
        print(f"Mode: {'execute-policy-selection' if args.execute_policy_selection else 'dry-run'}")
        print(f"Month: {month}")
        print(f"Regions: {' '.join(regions)}")
        print(f"Candidates: {len(candidate_rows)}")
        print(f"Overall calibration precision={precision} recall={recall} f1={f1} alerts={selected_counts['alerts']}")
        print(f"Output root: {out_root}")
        if not selected_df.empty and "policy_type" in selected_df.columns:
            print("Selected policies:")
            for row in selected_df.sort_values(["region"]).to_dict("records"):
                print(
                    f"  {row['region']}: {row['policy_type']} threshold={row.get('threshold')} "
                    f"top_k={row.get('top_k_per_target_month')} f1={row.get('f1')}"
                )
        if warnings:
            print("Warnings:")
            for warning in warnings:
                print(f"  - {warning}")
        if errors:
            print("Errors:")
            for error in errors:
                print(f"  - {error}")
    return 0 if validation["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
