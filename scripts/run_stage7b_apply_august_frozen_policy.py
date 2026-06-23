#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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
            "Stage 7B fixed policy reporter. Applies frozen Stage 7A August "
            "policy to Stage 7B test scores. It never changes policy."
        )
    )
    parser.add_argument("--stage7b-config", type=Path, default=PROJECT_ROOT / "configs" / "stage7b_august_fixed_test_reporting.yaml")
    parser.add_argument(
        "--parent-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument("--score-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--policy-yaml", type=Path, default=None)
    parser.add_argument("--month", default=None)
    parser.add_argument("--regions", nargs="+", default=None)
    parser.add_argument("--execute-fixed-reporting", action="store_true")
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
    return args.parent_root / str(cfg["fixed_reporting"]["output_dir"])


def policy_yaml_path(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.policy_yaml is not None:
        return args.policy_yaml
    return args.parent_root / str(cfg["parent_store"]["stage7a_selected_policy_yaml"])


def validate_inputs(score_root_path: Path, policy_path: Path, cfg: dict[str, Any], month: str, regions: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    scoring_report = score_root_path / str(cfg["scoring"]["validation_report_json"])
    checks.append({"name": "stage7b_scoring_report_exists", "ok": scoring_report.exists(), "detail": str(scoring_report)})
    if not scoring_report.exists():
        errors.append(f"Missing Stage 7B scoring report: {scoring_report}")
    else:
        report = read_json(scoring_report)
        summary = report.get("summary", {}) if isinstance(report.get("summary"), dict) else {}
        checks.extend(
            [
                {"name": "stage7b_scoring_report_ok", "ok": bool(report.get("ok")), "detail": str(report.get("ok"))},
                {"name": "stage7b_scoring_no_policy_selection", "ok": bool(summary.get("no_policy_selection")), "detail": str(summary.get("no_policy_selection"))},
                {"name": "stage7b_scoring_fixed_reporting_only", "ok": bool(summary.get("test_labels_used_only_for_fixed_reporting")), "detail": str(summary.get("test_labels_used_only_for_fixed_reporting"))},
            ]
        )
        if not report.get("ok"):
            errors.append(f"Stage 7B scoring report is not ok: {scoring_report}")
    checks.append({"name": "frozen_policy_yaml_exists", "ok": policy_path.exists(), "detail": str(policy_path)})
    if not policy_path.exists():
        errors.append(f"Missing frozen policy YAML: {policy_path}")
    for region in regions:
        npz_path = score_root_path / str(cfg["scoring"]["scores_subdir"]) / month / region / str(cfg["scoring"]["score_npz_name"])
        map_path = score_root_path / str(cfg["scoring"]["scores_subdir"]) / month / region / str(cfg["scoring"]["target_month_map_name"])
        checks.append({"name": f"{month}_{region}_test_score_npz_exists", "ok": npz_path.exists(), "detail": str(npz_path)})
        checks.append({"name": f"{month}_{region}_target_month_map_exists", "ok": map_path.exists(), "detail": str(map_path)})
        if not npz_path.exists():
            errors.append(f"Missing test score file for {month}/{region}: {npz_path}")
        if not map_path.exists():
            errors.append(f"Missing target month map for {month}/{region}: {map_path}")
    return checks, errors


def load_scores(score_root_path: Path, cfg: dict[str, Any], month: str, region: str) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    root = score_root_path / str(cfg["scoring"]["scores_subdir"]) / month / region
    payload = np.load(root / str(cfg["scoring"]["score_npz_name"]), allow_pickle=False)
    month_map = read_json(root / str(cfg["scoring"]["target_month_map_name"]))
    return (
        {
            "row_id": np.asarray(payload["row_id"], dtype=np.uint32),
            "target_month_index": np.asarray(payload["target_month_index"], dtype=np.uint16),
            "score": np.asarray(payload["score"], dtype=np.float32),
            "label": np.asarray(payload["label"], dtype=np.uint8),
        },
        {str(k): str(v) for k, v in month_map.items()},
    )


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
        "full_domain_recall": recall,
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


def apply_policy(scores: dict[str, np.ndarray], policy: dict[str, Any]) -> np.ndarray:
    score = scores["score"]
    target_month_index = scores["target_month_index"]
    policy_type = str(policy["policy_type"])
    threshold = policy.get("threshold")
    top_k = policy.get("top_k_per_target_month")
    if policy_type == "no_alert":
        return np.zeros(score.shape[0], dtype=bool)
    if policy_type == "threshold":
        if threshold is None:
            raise ValueError("threshold policy requires threshold")
        return score >= float(threshold)
    if policy_type == "top_k_per_target_month":
        return select_top_k_per_month(score, target_month_index, int(top_k or 0))
    if policy_type == "threshold_or_top_k_per_target_month":
        if threshold is None:
            raise ValueError("hybrid policy requires threshold")
        return (score >= float(threshold)) | select_top_k_per_month(score, target_month_index, int(top_k or 0))
    raise ValueError(f"Unknown policy_type: {policy_type}")


def write_doc(path: Path, validation: dict[str, Any], region_df: pd.DataFrame, overall: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    lines = [
        "# Stage 7B August Fixed Test Reporting Report",
        "",
        f"Generated at UTC: `{validation['created_at_utc']}`",
        f"Status: `{'PASS' if validation['ok'] else 'FAIL'}`",
        "",
        "Stage 7B applies the frozen Stage 7A policy to test years for reporting only.",
        "No thresholds or top-K values are changed in this stage.",
        "",
        "## Overall Test Metrics",
        "",
        f"- Alerts: `{overall.get('alerts')}`",
        f"- TP: `{overall.get('tp')}`",
        f"- Precision: `{overall.get('precision')}`",
        f"- Recall: `{overall.get('recall')}`",
        f"- F1: `{overall.get('f1')}`",
    ]
    if not region_df.empty:
        lines.extend(["", "## Region Metrics", ""])
        for row in region_df.sort_values(["region"]).to_dict("records"):
            lines.append(
                f"- `{row['region']}`: policy=`{row['policy_type']}`, alerts=`{row['alerts']}`, "
                f"tp=`{row['tp']}`, precision=`{row['precision']}`, recall=`{row['recall']}`, f1=`{row['f1']}`"
            )
    if validation["errors"]:
        lines.extend(["", "## Errors", ""])
        for error in validation["errors"]:
            lines.append(f"- {error}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    cfg = read_yaml(args.stage7b_config)
    month = selected_month(args, cfg)
    regions = selected_regions(args, cfg)
    scores_root = score_root(args, cfg)
    out_root = ensure_dir(output_root(args, cfg))
    frozen_policy_path = policy_yaml_path(args, cfg)

    checks, errors = validate_inputs(scores_root, frozen_policy_path, cfg, month, regions)
    policy_payload = read_yaml(frozen_policy_path) if frozen_policy_path.exists() else {}
    policy_regions = policy_payload.get("regions", {}) if isinstance(policy_payload.get("regions"), dict) else {}
    if policy_payload and policy_payload.get("test_labels_used_for_selection"):
        errors.append("Frozen Stage 7A policy says test labels were used for selection; refusing fixed reporting.")
    checks.extend(
        [
            {"name": "no_training", "ok": True, "detail": "Fixed reporter reads score files only."},
            {"name": "no_feature_rebuild", "ok": True, "detail": "Fixed reporter does not touch feature generation."},
            {"name": "no_policy_selection", "ok": True, "detail": "Applies frozen Stage 7A policy exactly."},
            {"name": "test_labels_used_only_for_fixed_reporting", "ok": True, "detail": "Policy is already frozen."},
        ]
    )

    region_rows: list[dict[str, Any]] = []
    target_month_rows: list[dict[str, Any]] = []
    applied_rows: list[dict[str, Any]] = []
    overall_counts = {"rows": 0, "positives": 0, "alerts": 0, "tp": 0, "fp": 0, "fn": 0}

    if args.execute_fixed_reporting and not errors:
        for region in regions:
            if region not in policy_regions:
                errors.append(f"Frozen policy missing region: {region}")
                continue
            region_policy = policy_regions[region]
            scores, month_map = load_scores(scores_root, cfg, month, region)
            selected = apply_policy(scores, region_policy)
            metrics = metric_from_mask(scores["label"], selected)
            region_rows.append(
                {
                    "month": month,
                    "region": region,
                    "split": "test_reporting_only",
                    "policy_id": region_policy.get("policy_id"),
                    "policy_type": region_policy.get("policy_type"),
                    "threshold": region_policy.get("threshold"),
                    "top_k_per_target_month": region_policy.get("top_k_per_target_month"),
                    **metrics,
                }
            )
            applied_rows.append(
                {
                    "month": month,
                    "region": region,
                    "policy_id": region_policy.get("policy_id"),
                    "policy_type": region_policy.get("policy_type"),
                    "threshold": region_policy.get("threshold"),
                    "top_k_per_target_month": region_policy.get("top_k_per_target_month"),
                    "selected_by_stage7a": region_policy.get("selected_by"),
                }
            )
            for key in overall_counts:
                overall_counts[key] += int(metrics[key])
            for month_index in np.unique(scores["target_month_index"]):
                idx = scores["target_month_index"] == month_index
                tm_metrics = metric_from_mask(scores["label"][idx], selected[idx])
                target_month_rows.append(
                    {
                        "month": month,
                        "region": region,
                        "target_month": month_map[str(int(month_index))],
                        "policy_id": region_policy.get("policy_id"),
                        **tm_metrics,
                    }
                )

    precision = overall_counts["tp"] / overall_counts["alerts"] if overall_counts["alerts"] else 0.0
    recall = overall_counts["tp"] / overall_counts["positives"] if overall_counts["positives"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    overall = {**overall_counts, "precision": precision, "recall": recall, "f1": f1, "full_domain_recall": recall}

    region_df = pd.DataFrame(region_rows)
    target_month_df = pd.DataFrame(target_month_rows)
    applied_df = pd.DataFrame(applied_rows)
    overall_df = pd.DataFrame([{ "month": month, "split": "test_reporting_only", **overall }])
    atomic_write_csv(region_df, out_root / cfg["fixed_reporting"]["metrics_by_region_csv"])
    atomic_write_csv(target_month_df, out_root / cfg["fixed_reporting"]["metrics_by_target_month_csv"])
    atomic_write_csv(overall_df, out_root / cfg["fixed_reporting"]["metrics_overall_csv"])
    atomic_write_csv(applied_df, out_root / cfg["fixed_reporting"]["applied_policy_csv"])

    no_test_audit = {
        "passed": True,
        "frozen_policy_from_stage7a": str(frozen_policy_path),
        "test_labels_not_used_for_policy_selection": True,
        "test_labels_used_only_for_fixed_reporting": True,
        "thresholds_or_topk_changed": False,
        "no_feature_rebuild": True,
        "no_training": True,
    }
    atomic_write_json(out_root / cfg["fixed_reporting"]["no_test_selection_audit_json"], no_test_audit)

    stamp = {
        "stage": "stage7b_august_fixed_test_reporting",
        "created_at_utc": iso_now(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "git_commit": git_commit(),
        "command": " ".join(sys.argv),
        "project_root": str(PROJECT_ROOT),
        "parent_root": str(args.parent_root),
        "score_root": str(scores_root),
        "output_root": str(out_root),
        "policy_yaml": str(frozen_policy_path),
        "test_labels_used_for_selection": False,
    }
    atomic_write_json(out_root / cfg["fixed_reporting"]["reproducibility_stamp_json"], stamp)

    outputs = {
        "metrics_by_region_csv": str(out_root / cfg["fixed_reporting"]["metrics_by_region_csv"]),
        "metrics_by_target_month_csv": str(out_root / cfg["fixed_reporting"]["metrics_by_target_month_csv"]),
        "metrics_overall_csv": str(out_root / cfg["fixed_reporting"]["metrics_overall_csv"]),
        "applied_policy_csv": str(out_root / cfg["fixed_reporting"]["applied_policy_csv"]),
        "no_test_selection_audit_json": str(out_root / cfg["fixed_reporting"]["no_test_selection_audit_json"]),
        "validation_report_json": str(out_root / cfg["fixed_reporting"]["validation_report_json"]),
        "reproducibility_stamp_json": str(out_root / cfg["fixed_reporting"]["reproducibility_stamp_json"]),
    }
    if args.write_doc:
        outputs["doc"] = str(PROJECT_ROOT / cfg["output"]["docs_file"])

    validation = {
        "ok": len(errors) == 0,
        "created_at_utc": iso_now(),
        "checks": checks,
        "errors": errors,
        "summary": {
            "month": month,
            "regions": regions,
            "execute_fixed_reporting": bool(args.execute_fixed_reporting),
            "overall_test_metrics": overall,
            "no_training": True,
            "no_feature_rebuild": True,
            "no_policy_selection": True,
            "test_labels_used_for_selection": False,
            "test_labels_used_only_for_fixed_reporting": True,
        },
        "outputs": outputs,
    }
    atomic_write_json(out_root / cfg["fixed_reporting"]["validation_report_json"], validation)
    if args.write_doc:
        write_doc(PROJECT_ROOT / cfg["output"]["docs_file"], validation, region_df, overall)

    if args.print_summary:
        print("Stage 7B Fixed Test Reporting")
        print("-----------------------------")
        print(f"Status: {'PASS' if validation['ok'] else 'FAIL'}")
        print(f"Mode: {'execute-fixed-reporting' if args.execute_fixed_reporting else 'dry-run'}")
        print(f"Month: {month}")
        print(f"Regions: {' '.join(regions)}")
        print(f"Overall test precision={precision} recall={recall} f1={f1} alerts={overall_counts['alerts']} tp={overall_counts['tp']}")
        print(f"Output root: {out_root}")
        if not region_df.empty:
            print("Region metrics:")
            for row in region_df.sort_values(["region"]).to_dict("records"):
                print(
                    f"  {row['region']}: policy={row['policy_type']} alerts={row['alerts']} tp={row['tp']} "
                    f"precision={row['precision']} recall={row['recall']} f1={row['f1']}"
                )
        if errors:
            print("Errors:")
            for error in errors:
                print(f"  - {error}")
    return 0 if validation["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
