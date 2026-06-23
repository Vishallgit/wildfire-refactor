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
            "Stage 6B month-region model training recipe planner. This step is "
            "plan-only: no feature rebuilds, no model training, and no policy selection."
        )
    )
    parser.add_argument("--stage6b-config", type=Path, default=PROJECT_ROOT / "configs" / "stage6b_model_training_plan.yaml")
    parser.add_argument(
        "--parent-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument("--model-registry", type=Path, default=PROJECT_ROOT / "models" / "model_architecture_registry.yaml")
    parser.add_argument("--months-config", type=Path, default=PROJECT_ROOT / "configs" / "months.yaml")
    parser.add_argument("--region-schema", type=Path, default=PROJECT_ROOT / "configs" / "region_schema.yaml")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--regions", nargs="+", default=None)
    parser.add_argument("--fail-on-undecided-months", action="store_true")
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


def write_json(path: Path, payload: Any) -> Path:
    ensure_dir(path.parent)
    return atomic_write_json(path, payload)


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> Path:
    ensure_dir(path.parent)
    return atomic_write_csv(pd.DataFrame(rows, columns=columns), path)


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


def selected_order(configured: list[str], selected: list[str] | None, upper: bool = False) -> list[str]:
    if selected is None:
        return list(configured)
    wanted = {str(value).upper() if upper else str(value).lower() for value in selected}
    return [value for value in configured if (value.upper() if upper else value.lower()) in wanted]


def output_root(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.output_root is not None:
        return args.output_root
    return args.parent_root / str(cfg["output"]["audit_dir"])


def validate_prerequisites(parent: Path, cfg: dict[str, Any], args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    required = [
        ("stage5c_validation", parent / cfg["parent_store"]["stage5c_validation_report"]),
        ("stage5c_model_view_inventory", parent / cfg["parent_store"]["stage5c_model_view_inventory"]),
        ("stage6a_validation", parent / cfg["parent_store"]["stage6a_validation_report"]),
        ("model_architecture_registry", args.model_registry),
        ("months_config", args.months_config),
        ("region_schema", args.region_schema),
    ]
    for name, path in required:
        ok = path.exists()
        checks.append({"name": f"{name}_exists", "ok": ok, "detail": str(path)})
        if not ok:
            errors.append(f"Missing {name}: {path}")
    for name, path in [
        ("stage5c_validation_ok", parent / cfg["parent_store"]["stage5c_validation_report"]),
        ("stage6a_validation_ok", parent / cfg["parent_store"]["stage6a_validation_report"]),
    ]:
        if path.exists():
            payload = read_json(path)
            ok = bool(payload.get("ok"))
            checks.append({"name": name, "ok": ok, "detail": str(path)})
            if not ok:
                errors.append(f"{name} is false: {path}")
    return checks, errors


def lookup_views(view_inventory: pd.DataFrame) -> dict[tuple[str, str, str], dict[str, Any]]:
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in view_inventory.to_dict("records"):
        key = (str(row["month_id"]).lower(), str(row["region_id"]).upper(), str(row["split"]))
        records[key] = row
    return records


def policy_hint_for_region(month_spec: dict[str, Any], region_id: str) -> dict[str, Any]:
    hints = month_spec.get("previous_policy_hints") or {}
    if not isinstance(hints, dict):
        return {}
    region_prefix = f"{region_id}_"
    out: dict[str, Any] = {}
    for key, value in hints.items():
        key_text = str(key)
        if key_text.startswith(region_prefix):
            out[key_text[len(region_prefix) :]] = value
    return out


def architecture_for_region(month_spec: dict[str, Any], region_id: str) -> str:
    by_region = month_spec.get("architecture_by_region")
    if isinstance(by_region, dict):
        return str(by_region.get(region_id, "missing_region_architecture"))
    return str(month_spec.get("architecture", "missing_month_architecture"))


def json_text(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def build_training_plan(
    cfg: dict[str, Any],
    registry: dict[str, Any],
    months_cfg: dict[str, Any],
    region_schema: dict[str, Any],
    view_lookup: dict[tuple[str, str, str], dict[str, Any]],
    months: list[str],
    regions: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []
    readiness: list[dict[str, Any]] = []
    parallel_rows: list[dict[str, Any]] = []

    registry_months = registry.get("months") or {}
    schema_regions = region_schema.get("regions") or {}
    split_names = ["train", "calibration", "test_reporting_only"]
    max_parallel = int(cfg["training_contract"]["max_parallel_regions_per_month"])

    for month_id in months:
        month_spec = registry_months.get(month_id)
        month_cfg = (months_cfg.get("months") or {}).get(month_id, {})
        if not isinstance(month_spec, dict):
            errors.append(f"Missing month in model registry: {month_id}")
            month_spec = {"status": "missing_registry_entry"}
        status = str(month_spec.get("status", "unknown"))
        undecided = status == "to_be_decided"
        known_architecture = not undecided and status != "missing_registry_entry"
        ready_regions: list[str] = []

        for region_id in regions:
            region_info = schema_regions.get(region_id, {})
            region_name = str(region_info.get("name", "unknown"))
            training_scope = str(region_info.get("training_scope", "unknown"))
            arch = architecture_for_region(month_spec, region_id)
            policy_hint = policy_hint_for_region(month_spec, region_id)
            view_fields: dict[str, Any] = {}
            views_ok = True
            for split in split_names:
                record = view_lookup.get((month_id, region_id, split))
                found = record is not None
                views_ok = views_ok and found
                view_fields[f"{split}_view_found"] = bool(found)
                view_fields[f"{split}_target_month_count"] = int(record["target_month_count"]) if found else None
                view_fields[f"{split}_row_count"] = int(record["row_count"]) if found else None
                view_fields[f"{split}_positive_count"] = int(record["positive_count_observed"]) if found else None
                view_fields[f"{split}_positive_rate"] = float(record["positive_rate"]) if found else None

            if training_scope != cfg["training_contract"]["region_scope"]:
                errors.append(f"{month_id}/{region_id} training_scope={training_scope}, expected inside_region_only")

            train_ready = bool(known_architecture and views_ok and training_scope == cfg["training_contract"]["region_scope"])
            if train_ready:
                ready_regions.append(region_id)
            elif undecided:
                warnings.append(f"{month_id}/{region_id} is planned but architecture is still to_be_decided")
            elif not views_ok:
                errors.append(f"{month_id}/{region_id} missing one or more Stage 5C split views")

            model_root = cfg["training_contract"]["model_output_root_template"].replace("MONTH_ID", month_id).replace(
                "REGION_ID", region_id
            )
            rows.append(
                {
                    "month_id": month_id,
                    "target_month_number": month_cfg.get("target_month_number"),
                    "anchor_month": month_cfg.get("anchor_month"),
                    "region_id": region_id,
                    "region_name": region_name,
                    "training_scope": training_scope,
                    "registry_status": status,
                    "previous_final_policy_family": month_spec.get("previous_final_policy_family", ""),
                    "architecture_family": arch,
                    "policy_hint_json": json_text(policy_hint),
                    "train_ready": train_ready,
                    "ready_reason": "ready" if train_ready else ("architecture_to_be_decided" if undecided else "blocked"),
                    "model_output_root": model_root,
                    "checkpoint_dir": f"{model_root}/{cfg['training_contract']['checkpoint_dir_name']}",
                    "metrics_dir": f"{model_root}/{cfg['training_contract']['metrics_dir_name']}",
                    "predictions_dir": f"{model_root}/{cfg['training_contract']['predictions_dir_name']}",
                    "plots_dir": f"{model_root}/{cfg['training_contract']['plots_dir_name']}",
                    "selection_splits": "train,calibration",
                    "test_usage": "reporting_only",
                    **view_fields,
                }
            )

        readiness.append(
            {
                "month_id": month_id,
                "registry_status": status,
                "known_architecture": known_architecture,
                "train_ready_region_count": len(ready_regions),
                "total_region_count": len(regions),
                "ready_regions": " ".join(ready_regions),
                "blocked_regions": " ".join([region_id for region_id in regions if region_id not in ready_regions]),
            }
        )
        for batch_number, start in enumerate(range(0, len(ready_regions), max_parallel), start=1):
            batch_regions = ready_regions[start : start + max_parallel]
            parallel_rows.append(
                {
                    "month_id": month_id,
                    "batch_id": f"{month_id}_region_batch_{batch_number:02d}",
                    "regions": " ".join(batch_regions),
                    "region_count": len(batch_regions),
                    "max_parallel_regions": max_parallel,
                    "recommended_execution": "train_these_regions_concurrently_after_stage6c_script_exists",
                }
            )

    return rows, readiness, parallel_rows, errors, warnings


def write_doc(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    lines = [
        "# Stage 6B Model Training Plan",
        "",
        f"Generated at UTC: `{payload['created_at_utc']}`",
        f"Status: `{'PASS' if payload['ok'] else 'FAIL'}`",
        "",
        "## Purpose",
        "",
        "Stage 6B compiles the production month-region training recipe from the",
        "model architecture registry and Stage 5C model views. It is a plan-only",
        "stage: no models are trained, no features are rebuilt, and no policies",
        "are selected.",
        "",
        "## Contract",
        "",
        "- Training rows are region-only: data outside a region is not part of that specialist.",
        "- Train target months: Jan 2008 through Dec 2018.",
        "- Calibration target months: Jan 2019 through Dec 2020.",
        "- Test target months are reporting-only: Jan 2021 through Dec 2022.",
        "- Known architecture months: Aug, Sep, Oct, Nov, Dec.",
        "- Undecided architecture months: Jan through Jul.",
        "",
        "## Summary",
        "",
        f"- Month-region rows: `{payload['summary']['training_plan_rows']}`",
        f"- Train-ready rows: `{payload['summary']['train_ready_rows']}`",
        f"- Undecided rows: `{payload['summary']['undecided_rows']}`",
        f"- Parallel batches: `{payload['summary']['parallel_batch_rows']}`",
        f"- Expected feature count: `{payload['summary']['expected_feature_count']}`",
        f"- Errors: `{len(payload['errors'])}`",
        f"- Warnings: `{len(payload['warnings'])}`",
        "",
        "## Outputs",
        "",
    ]
    for name, value in payload["outputs"].items():
        lines.append(f"- `{name}`: `{value}`")
    if payload["warnings"]:
        lines.extend(["", "## Warnings", ""])
        for warning in payload["warnings"][:40]:
            lines.append(f"- {warning}")
    if payload["errors"]:
        lines.extend(["", "## Errors", ""])
        for error in payload["errors"]:
            lines.append(f"- {error}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    cfg = read_yaml(args.stage6b_config)
    out_root = ensure_dir(output_root(args, cfg))

    checks, prereq_errors = validate_prerequisites(args.parent_root, cfg, args)
    errors = list(prereq_errors)
    warnings: list[str] = []

    registry = read_yaml(args.model_registry) if args.model_registry.exists() else {}
    months_cfg = read_yaml(args.months_config) if args.months_config.exists() else {}
    region_schema = read_yaml(args.region_schema) if args.region_schema.exists() else {}

    configured_months = [str(m).lower() for m in cfg["months"]["order"]]
    configured_regions = [str(r).upper() for r in cfg["regions"]["order"]]
    months = selected_order(configured_months, args.months, upper=False)
    regions = selected_order(configured_regions, args.regions, upper=True)
    if not months:
        errors.append("No months selected.")
    if not regions:
        errors.append("No regions selected.")

    inventory_path = args.parent_root / cfg["parent_store"]["stage5c_model_view_inventory"]
    view_inventory = pd.read_csv(inventory_path) if inventory_path.exists() else pd.DataFrame()
    view_lookup = lookup_views(view_inventory) if not view_inventory.empty else {}

    rows, readiness, parallel_rows, plan_errors, plan_warnings = build_training_plan(
        cfg, registry, months_cfg, region_schema, view_lookup, months, regions
    )
    errors.extend(plan_errors)
    warnings.extend(plan_warnings)

    if args.fail_on_undecided_months:
        undecided_rows_for_error = [row for row in rows if row["ready_reason"] == "architecture_to_be_decided"]
        if undecided_rows_for_error:
            errors.append(f"Undecided month-region rows found: {len(undecided_rows_for_error)}")

    train_ready_rows = [row for row in rows if row["train_ready"]]
    undecided_rows = [row for row in rows if row["ready_reason"] == "architecture_to_be_decided"]
    checks.extend(
        [
            {"name": "no_feature_rebuild", "ok": True, "detail": "Stage 6B writes plans only."},
            {"name": "no_model_training", "ok": True, "detail": "No fitting commands are run."},
            {"name": "no_policy_selection", "ok": True, "detail": "Policy hints are copied for recipe context only."},
            {
                "name": "test_reporting_only_no_selection",
                "ok": True,
                "detail": "Test split is listed only for future fixed reporting.",
            },
            {
                "name": "known_architecture_months_ready_or_warned",
                "ok": not any(row["ready_reason"] == "blocked" for row in rows),
                "detail": "Blocked means missing views or missing architecture for a non-undecided month.",
            },
        ]
    )

    plan_json = {
        "stage": "stage6b_model_training_plan",
        "created_at_utc": iso_now(),
        "parent_root": str(args.parent_root),
        "months": months,
        "regions": regions,
        "split_contract": cfg["splits"],
        "training_contract": cfg["training_contract"],
        "model_registry": str(args.model_registry),
        "no_training": True,
        "no_feature_rebuild": True,
        "no_policy_selection": True,
        "train_ready_month_regions": [
            {"month_id": row["month_id"], "region_id": row["region_id"], "architecture_family": row["architecture_family"]}
            for row in train_ready_rows
        ],
        "undecided_month_regions": [
            {"month_id": row["month_id"], "region_id": row["region_id"]} for row in undecided_rows
        ],
    }

    outputs = {
        "training_plan_csv": str(out_root / "stage6b_month_region_training_plan.csv"),
        "architecture_readiness_csv": str(out_root / "stage6b_architecture_readiness.csv"),
        "parallel_execution_plan_csv": str(out_root / "stage6b_parallel_execution_plan.csv"),
        "training_recipe_plan_json": str(out_root / "stage6b_training_recipe_plan.json"),
        "validation_report": str(out_root / "stage6b_validation_report.json"),
        "reproducibility_stamp": str(out_root / "stage6b_reproducibility_stamp.json"),
    }
    if args.write_doc:
        outputs["doc"] = str(PROJECT_ROOT / cfg["output"]["docs_file"])

    write_csv(
        out_root / "stage6b_month_region_training_plan.csv",
        rows,
        [
            "month_id",
            "target_month_number",
            "anchor_month",
            "region_id",
            "region_name",
            "training_scope",
            "registry_status",
            "previous_final_policy_family",
            "architecture_family",
            "policy_hint_json",
            "train_ready",
            "ready_reason",
            "model_output_root",
            "checkpoint_dir",
            "metrics_dir",
            "predictions_dir",
            "plots_dir",
            "selection_splits",
            "test_usage",
            "train_view_found",
            "train_target_month_count",
            "train_row_count",
            "train_positive_count",
            "train_positive_rate",
            "calibration_view_found",
            "calibration_target_month_count",
            "calibration_row_count",
            "calibration_positive_count",
            "calibration_positive_rate",
            "test_reporting_only_view_found",
            "test_reporting_only_target_month_count",
            "test_reporting_only_row_count",
            "test_reporting_only_positive_count",
            "test_reporting_only_positive_rate",
        ],
    )
    write_csv(
        out_root / "stage6b_architecture_readiness.csv",
        readiness,
        [
            "month_id",
            "registry_status",
            "known_architecture",
            "train_ready_region_count",
            "total_region_count",
            "ready_regions",
            "blocked_regions",
        ],
    )
    write_csv(
        out_root / "stage6b_parallel_execution_plan.csv",
        parallel_rows,
        ["month_id", "batch_id", "regions", "region_count", "max_parallel_regions", "recommended_execution"],
    )
    write_json(out_root / "stage6b_training_recipe_plan.json", plan_json)

    stamp = {
        "stage": "stage6b_model_training_plan",
        "created_at_utc": iso_now(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "git_commit": git_commit(),
        "command": " ".join(sys.argv),
        "project_root": str(PROJECT_ROOT),
        "parent_root": str(args.parent_root),
    }
    write_json(out_root / "stage6b_reproducibility_stamp.json", stamp)

    validation = {
        "ok": not errors,
        "created_at_utc": iso_now(),
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "summary": {
            "training_plan_rows": len(rows),
            "train_ready_rows": len(train_ready_rows),
            "undecided_rows": len(undecided_rows),
            "parallel_batch_rows": len(parallel_rows),
            "expected_feature_count": int(cfg["training_contract"]["expected_feature_count"]),
            "no_training": True,
            "no_feature_rebuild": True,
            "no_policy_selection": True,
        },
        "outputs": outputs,
    }
    write_json(out_root / "stage6b_validation_report.json", validation)

    if args.write_doc:
        write_doc(PROJECT_ROOT / cfg["output"]["docs_file"], validation)

    if args.print_summary:
        print("Stage 6B Model Training Plan")
        print("----------------------------")
        print(f"Status: {'PASS' if validation['ok'] else 'FAIL'}")
        print(f"Parent root: {args.parent_root}")
        print(f"Output root: {out_root}")
        print(f"Month-region rows: {len(rows)}")
        print(f"Train-ready rows: {len(train_ready_rows)}")
        print(f"Undecided rows: {len(undecided_rows)}")
        print(f"Parallel batches: {len(parallel_rows)}")
        print(f"Validation: {outputs['validation_report']}")
        if args.write_doc:
            print(f"Doc: {outputs['doc']}")
        if errors:
            print("Errors:")
            for error in errors:
                print(f"  - {error}")
        if warnings:
            print(f"Warnings: {len(warnings)}")
            for warning in warnings[:10]:
                print(f"  - {warning}")
            if len(warnings) > 10:
                print(f"  ... {len(warnings) - 10} more")

    return 0 if validation["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
