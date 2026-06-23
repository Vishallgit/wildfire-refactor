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

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 6G metadata-only audit of Stage 6F month-region training "
            "artifacts. This script does not train, rebuild features, load model "
            "weights, or select policies."
        )
    )
    parser.add_argument("--stage6g-config", type=Path, default=PROJECT_ROOT / "configs" / "stage6g_august_training_audit.yaml")
    parser.add_argument(
        "--parent-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument("--input-root", type=Path, default=None, help="Override Stage 6F model_artifacts root.")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--month", default=None)
    parser.add_argument("--regions", nargs="+", default=None)
    parser.add_argument("--write-doc", action="store_true")
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return payload


def read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload if isinstance(payload, dict) else {"payload": payload}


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


def output_root(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.output_root is not None:
        return args.output_root
    return args.parent_root / str(cfg["output"]["audit_dir"])


def input_root(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.input_root is not None:
        return args.input_root
    return args.parent_root / str(cfg["parent_store"]["stage6f_artifacts_root"])


def selected_month(args: argparse.Namespace, cfg: dict[str, Any]) -> str:
    return str(args.month or cfg["default_audit_scope"]["month"]).lower()


def selected_regions(args: argparse.Namespace, cfg: dict[str, Any]) -> list[str]:
    source = args.regions if args.regions is not None else cfg["default_audit_scope"]["regions"]
    return [str(region).upper() for region in source]


def file_size(path: Path) -> int | None:
    if not path.exists() or not path.is_file():
        return None
    return int(path.stat().st_size)


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def validate_stage6f(parent: Path, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str], dict[str, Any] | None]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    path = parent / str(cfg["parent_store"]["stage6f_validation_report"])
    payload = read_json_if_exists(path)
    checks.append({"name": "stage6f_validation_report_exists", "ok": payload is not None, "detail": str(path)})
    if payload is None:
        errors.append(f"Missing Stage 6F validation report: {path}")
        return checks, errors, None

    stage6f_ok = bool(payload.get("ok"))
    summary = payload.get("summary", {}) if isinstance(payload.get("summary"), dict) else {}
    no_feature_rebuild = bool(summary.get("no_feature_rebuild"))
    no_policy_selection = bool(summary.get("no_policy_selection"))
    checks.extend(
        [
            {"name": "stage6f_validation_ok", "ok": stage6f_ok, "detail": str(path)},
            {"name": "stage6f_no_feature_rebuild", "ok": no_feature_rebuild, "detail": str(no_feature_rebuild)},
            {"name": "stage6f_no_policy_selection", "ok": no_policy_selection, "detail": str(no_policy_selection)},
        ]
    )
    if not stage6f_ok:
        errors.append(f"Stage 6F validation report is not ok: {path}")
    if not no_feature_rebuild:
        errors.append("Stage 6F validation did not confirm no_feature_rebuild=true.")
    if not no_policy_selection:
        errors.append("Stage 6F validation did not confirm no_policy_selection=true.")
    return checks, errors, payload


def collect_region_audit(
    cfg: dict[str, Any],
    artifacts_root: Path,
    month: str,
    region: str,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[str],
]:
    required = cfg["required_artifacts"]
    region_root = artifacts_root / month / region
    paths = {name: region_root / rel for name, rel in required.items()}
    manifest = read_json_if_exists(paths["training_manifest"])
    no_test = read_json_if_exists(paths["no_test_selection_audit"])
    warnings: list[str] = []
    errors: list[str] = []

    inventory: dict[str, Any] = {
        "month": month,
        "region": region,
        "artifact_root": str(region_root),
        "artifact_root_exists": region_root.exists(),
    }
    for name, path in paths.items():
        inventory[f"{name}_path"] = str(path)
        inventory[f"{name}_exists"] = path.exists()
        inventory[f"{name}_bytes"] = file_size(path)
        if not path.exists():
            errors.append(f"{month}/{region} missing required artifact {name}: {path}")

    min_checkpoint_bytes = int(cfg["warning_rules"]["warn_if_checkpoint_bytes_below"])
    checkpoint_bytes = inventory.get("checkpoint_bytes")
    if checkpoint_bytes is not None and int(checkpoint_bytes) < min_checkpoint_bytes:
        warnings.append(f"{month}/{region} checkpoint is unusually small: {checkpoint_bytes} bytes")

    training_result = manifest.get("training_result") if manifest else None
    training_result_present = isinstance(training_result, dict) and bool(training_result)
    manifest_mode = manifest.get("mode") if manifest else None
    executed_training = bool(manifest_mode == "execute-training" and training_result_present)

    inventory.update(
        {
            "manifest_ok": bool(manifest.get("ok")) if manifest else False,
            "manifest_mode": manifest_mode,
            "training_result_present": training_result_present,
            "executed_training": executed_training,
            "architecture_family": manifest.get("architecture_family") if manifest else None,
            "manifest_created_at_utc": manifest.get("created_at_utc") if manifest else None,
            "manifest_no_feature_rebuild": bool(manifest.get("no_feature_rebuild")) if manifest else False,
            "manifest_no_policy_selection": bool(manifest.get("no_policy_selection")) if manifest else False,
            "manifest_error_count": len(manifest.get("errors", [])) if isinstance(manifest.get("errors") if manifest else None, list) else None,
            "manifest_warning_count": len(manifest.get("warnings", [])) if isinstance(manifest.get("warnings") if manifest else None, list) else None,
        }
    )
    if manifest is not None and not inventory["manifest_ok"]:
        errors.append(f"{month}/{region} training_manifest.json has ok=false.")
    if manifest is not None and not inventory["executed_training"]:
        errors.append(f"{month}/{region} manifest does not confirm executed_training=true.")
    if manifest is not None and not inventory["manifest_no_feature_rebuild"]:
        errors.append(f"{month}/{region} manifest does not confirm no_feature_rebuild=true.")
    if manifest is not None and not inventory["manifest_no_policy_selection"]:
        errors.append(f"{month}/{region} manifest does not confirm no_policy_selection=true.")

    no_test_row = {
        "month": month,
        "region": region,
        "audit_path": str(paths["no_test_selection_audit"]),
        "audit_exists": no_test is not None,
    }
    required_flags = cfg["no_test_selection_required_flags"]
    for flag in required_flags:
        no_test_row[flag] = as_bool(no_test.get(flag)) if no_test else False
    no_test_row["all_required_flags_pass"] = bool(no_test) and all(bool(no_test_row[flag]) for flag in required_flags)
    if not no_test_row["all_required_flags_pass"]:
        errors.append(f"{month}/{region} no-test-label-selection audit failed or is incomplete.")

    metrics_rows: list[dict[str, Any]] = []
    metrics_path = paths["metrics_by_split"]
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        for raw in metrics.to_dict("records"):
            row = {"month": month, "region": region, **raw}
            metrics_rows.append(row)
    required_metric_splits = set(str(split) for split in cfg["required_metric_splits"])
    observed_metric_splits = {str(row.get("split")) for row in metrics_rows}
    missing_metric_splits = sorted(required_metric_splits - observed_metric_splits)
    if missing_metric_splits:
        errors.append(f"{month}/{region} metrics missing required splits: {missing_metric_splits}")

    warn_positive_below = int(cfg["warning_rules"]["warn_if_calibration_positives_below"])
    for row in metrics_rows:
        split = str(row.get("split"))
        positives = int(as_float(row.get("positives")) or 0)
        auprc = as_float(row.get("auprc"))
        auroc = as_float(row.get("auroc"))
        if split == "calibration" and positives < warn_positive_below:
            warnings.append(f"{month}/{region} calibration positives below {warn_positive_below}: {positives}")
        if cfg["warning_rules"].get("warn_if_metric_nan_for_positive_split") and positives > 0:
            if auprc is None:
                warnings.append(f"{month}/{region} {split} AUPRC missing despite positives={positives}")
            if auroc is None:
                warnings.append(f"{month}/{region} {split} AUROC missing despite positives={positives}")

    split_summary_rows: list[dict[str, Any]] = []
    if manifest is not None:
        split_summaries = manifest.get("split_summaries", [])
        if isinstance(split_summaries, list):
            for split_summary in split_summaries:
                if isinstance(split_summary, dict):
                    split_summary_rows.append(
                        {
                            "month": month,
                            "region": region,
                            "split": split_summary.get("split"),
                            "rows": split_summary.get("rows"),
                            "positives": split_summary.get("positives"),
                            "positive_rate": split_summary.get("positive_rate"),
                            "target_month_count": len(split_summary.get("by_target_month", []))
                            if isinstance(split_summary.get("by_target_month"), list)
                            else None,
                        }
                    )
    required_manifest_splits = set(str(split) for split in cfg["required_manifest_splits"])
    observed_manifest_splits = {str(row.get("split")) for row in split_summary_rows}
    missing_manifest_splits = sorted(required_manifest_splits - observed_manifest_splits)
    if missing_manifest_splits:
        if cfg["warning_rules"].get("warn_if_missing_test_reporting_split_in_manifest"):
            warnings.append(f"{month}/{region} manifest missing splits: {missing_manifest_splits}")
        else:
            errors.append(f"{month}/{region} manifest missing splits: {missing_manifest_splits}")

    warning_rows = [{"month": month, "region": region, "warning": warning} for warning in warnings]
    inventory["error_count"] = len(errors)
    inventory["warning_count"] = len(warnings)
    inventory["region_audit_ok"] = len(errors) == 0
    return inventory, metrics_rows, split_summary_rows, [no_test_row], warning_rows, errors


def write_doc(path: Path, validation: dict[str, Any], inventory: pd.DataFrame, metrics: pd.DataFrame, warnings: pd.DataFrame) -> None:
    ensure_dir(path.parent)
    lines = [
        "# Stage 6G August Training Audit Report",
        "",
        f"Generated at UTC: `{validation['created_at_utc']}`",
        f"Status: `{'PASS' if validation['ok'] else 'FAIL'}`",
        "",
        "## Purpose",
        "",
        "Stage 6G audits completed Stage 6F model training artifacts before",
        "Stage 7 calibration-only policy selection. It is metadata-only: it",
        "does not rebuild features, train models, load model weights, select",
        "thresholds, or use test labels for selection.",
        "",
        "## Summary",
        "",
        f"- Month: `{validation['summary']['month']}`",
        f"- Regions checked: `{validation['summary']['regions_checked']}`",
        f"- Regions passed: `{validation['summary']['regions_passed']}`",
        f"- Regions with warnings: `{validation['summary']['regions_with_warnings']}`",
        f"- Errors: `{len(validation['errors'])}`",
        f"- Warnings: `{validation['summary']['warning_count']}`",
        f"- Stage 7 gate: `{'OPEN' if validation['summary']['stage7_gate_open'] else 'BLOCKED'}`",
        "",
        "## Region Inventory",
        "",
    ]
    if inventory.empty:
        lines.append("No inventory rows were created.")
    else:
        for row in inventory.sort_values(["month", "region"]).to_dict("records"):
            lines.append(
                f"- `{row['region']}`: ok=`{row['region_audit_ok']}`, "
                f"checkpoint=`{row['checkpoint_exists']}`, metrics=`{row['metrics_by_split_exists']}`, "
                f"no-test-audit=`{row['no_test_selection_audit_exists']}`, "
                f"warnings=`{row['warning_count']}`"
            )
    if not metrics.empty:
        lines.extend(["", "## Calibration Metrics", ""])
        calibration = metrics[metrics["split"].astype(str) == "calibration"].copy()
        for row in calibration.sort_values(["month", "region"]).to_dict("records"):
            lines.append(
                f"- `{row['region']}`: positives=`{row.get('positives')}`, "
                f"AUPRC=`{row.get('auprc')}`, AUROC=`{row.get('auroc')}`, "
                f"precision@0.5=`{row.get('precision')}`, recall@0.5=`{row.get('recall')}`, "
                f"F1@0.5=`{row.get('f1')}`"
            )
    if not warnings.empty:
        lines.extend(["", "## Warnings", ""])
        for row in warnings.to_dict("records"):
            lines.append(f"- `{row['month']}/{row['region']}`: {row['warning']}")
    if validation["errors"]:
        lines.extend(["", "## Errors", ""])
        for error in validation["errors"]:
            lines.append(f"- {error}")
    lines.extend(["", "## Outputs", ""])
    for name, value in validation["outputs"].items():
        lines.append(f"- `{name}`: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    cfg = read_yaml(args.stage6g_config)
    month = selected_month(args, cfg)
    regions = selected_regions(args, cfg)
    out_root = ensure_dir(output_root(args, cfg))
    artifacts_root = input_root(args, cfg)

    checks, errors, stage6f_validation = validate_stage6f(args.parent_root, cfg)
    checks.extend(
        [
            {"name": "stage6g_no_feature_rebuild", "ok": True, "detail": "Stage 6G reads metadata only."},
            {"name": "stage6g_no_training", "ok": True, "detail": "Stage 6G never calls trainer scripts."},
            {"name": "stage6g_no_policy_selection", "ok": True, "detail": "Stage 6G does not choose thresholds or top-K policies."},
            {"name": "stage6g_does_not_load_model_weights", "ok": True, "detail": "Stage 6G checks checkpoint existence/size only."},
        ]
    )
    if not artifacts_root.exists():
        errors.append(f"Missing Stage 6F model artifacts root: {artifacts_root}")

    inventory_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    split_summary_rows: list[dict[str, Any]] = []
    no_test_rows: list[dict[str, Any]] = []
    warning_rows: list[dict[str, Any]] = []

    for region in regions:
        inventory, metrics, splits, no_tests, warnings, region_errors = collect_region_audit(cfg, artifacts_root, month, region)
        inventory_rows.append(inventory)
        metric_rows.extend(metrics)
        split_summary_rows.extend(splits)
        no_test_rows.extend(no_tests)
        warning_rows.extend(warnings)
        errors.extend(region_errors)

    inventory_df = pd.DataFrame(inventory_rows)
    metrics_df = pd.DataFrame(metric_rows)
    split_summary_df = pd.DataFrame(split_summary_rows)
    no_test_df = pd.DataFrame(no_test_rows)
    warnings_df = pd.DataFrame(warning_rows)

    outputs = {
        "model_inventory_csv": str(out_root / cfg["output"]["model_inventory_csv"]),
        "metrics_by_region_split_csv": str(out_root / cfg["output"]["metrics_by_region_split_csv"]),
        "manifest_split_summary_csv": str(out_root / cfg["output"]["manifest_split_summary_csv"]),
        "no_test_selection_audit_csv": str(out_root / cfg["output"]["no_test_selection_audit_csv"]),
        "warnings_csv": str(out_root / cfg["output"]["warnings_csv"]),
        "validation_report_json": str(out_root / cfg["output"]["validation_report_json"]),
        "reproducibility_stamp_json": str(out_root / cfg["output"]["reproducibility_stamp_json"]),
    }
    if args.write_doc:
        outputs["doc"] = str(PROJECT_ROOT / cfg["output"]["docs_file"])

    atomic_write_csv(inventory_df, out_root / cfg["output"]["model_inventory_csv"])
    atomic_write_csv(metrics_df, out_root / cfg["output"]["metrics_by_region_split_csv"])
    atomic_write_csv(split_summary_df, out_root / cfg["output"]["manifest_split_summary_csv"])
    atomic_write_csv(no_test_df, out_root / cfg["output"]["no_test_selection_audit_csv"])
    atomic_write_csv(warnings_df, out_root / cfg["output"]["warnings_csv"])

    stamp = {
        "stage": "stage6g_august_training_audit",
        "created_at_utc": iso_now(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "git_commit": git_commit(),
        "command": " ".join(sys.argv),
        "project_root": str(PROJECT_ROOT),
        "parent_root": str(args.parent_root),
        "artifacts_root": str(artifacts_root),
        "output_root": str(out_root),
        "stage6g_read_only": True,
    }
    atomic_write_json(out_root / cfg["output"]["reproducibility_stamp_json"], stamp)

    regions_passed = int(inventory_df["region_audit_ok"].sum()) if not inventory_df.empty else 0
    regions_with_warnings = int((inventory_df["warning_count"].fillna(0).astype(int) > 0).sum()) if not inventory_df.empty else 0
    all_no_test_pass = bool(not no_test_df.empty and no_test_df["all_required_flags_pass"].all())
    all_artifacts_present = bool(
        not inventory_df.empty
        and all(
            inventory_df[f"{artifact}_exists"].all()
            for artifact in cfg["required_artifacts"].keys()
            if f"{artifact}_exists" in inventory_df.columns
        )
    )
    stage6f_ok = bool(stage6f_validation.get("ok")) if stage6f_validation else False
    stage7_gate_open = (
        len(errors) == 0
        and regions_passed == len(regions)
        and all_no_test_pass
        and all_artifacts_present
        and stage6f_ok
    )

    validation = {
        "ok": len(errors) == 0,
        "created_at_utc": iso_now(),
        "checks": checks,
        "errors": errors,
        "summary": {
            "month": month,
            "regions": regions,
            "regions_checked": len(regions),
            "regions_passed": regions_passed,
            "regions_with_warnings": regions_with_warnings,
            "warning_count": len(warning_rows),
            "all_required_artifacts_present": all_artifacts_present,
            "all_no_test_selection_audits_pass": all_no_test_pass,
            "stage6f_validation_ok": stage6f_ok,
            "stage7_gate_open": stage7_gate_open,
            "no_feature_rebuild": True,
            "no_training": True,
            "no_policy_selection": True,
            "does_not_load_model_weights": True,
        },
        "outputs": outputs,
    }
    atomic_write_json(out_root / cfg["output"]["validation_report_json"], validation)

    if args.write_doc:
        write_doc(PROJECT_ROOT / cfg["output"]["docs_file"], validation, inventory_df, metrics_df, warnings_df)

    if args.print_summary:
        print("Stage 6G August Training Audit")
        print("-------------------------------")
        print(f"Status: {'PASS' if validation['ok'] else 'FAIL'}")
        print(f"Month: {month}")
        print(f"Regions checked: {len(regions)}")
        print(f"Regions passed: {regions_passed}/{len(regions)}")
        print(f"Warnings: {len(warning_rows)}")
        print(f"Stage 7 gate: {'OPEN' if stage7_gate_open else 'BLOCKED'}")
        print(f"Output root: {out_root}")
        if not metrics_df.empty:
            calibration = metrics_df[metrics_df["split"].astype(str) == "calibration"].copy()
            print("Calibration metrics:")
            for row in calibration.sort_values(["month", "region"]).to_dict("records"):
                print(
                    f"  {row['region']}: positives={row.get('positives')} "
                    f"auprc={row.get('auprc')} auroc={row.get('auroc')} "
                    f"precision={row.get('precision')} recall={row.get('recall')} f1={row.get('f1')}"
                )
        if warning_rows:
            print("Warnings:")
            for row in warning_rows:
                print(f"  - {row['month']}/{row['region']}: {row['warning']}")
        if errors:
            print("Errors:")
            for error in errors:
                print(f"  - {error}")

    return 0 if validation["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
