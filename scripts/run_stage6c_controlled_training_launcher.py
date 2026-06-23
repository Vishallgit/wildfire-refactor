#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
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
            "Stage 6C controlled training launcher. Default mode writes command "
            "plans only. Model training requires --execute-training and explicit "
            "--months/--regions."
        )
    )
    parser.add_argument("--stage6c-config", type=Path, default=PROJECT_ROOT / "configs" / "stage6c_controlled_training_launcher.yaml")
    parser.add_argument(
        "--parent-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--regions", nargs="+", default=None)
    parser.add_argument("--max-parallel-regions", type=int, default=None)
    parser.add_argument("--trainer-script", type=Path, default=None)
    parser.add_argument("--write-run-scripts", action="store_true")
    parser.add_argument("--execute-training", action="store_true")
    parser.add_argument("--allow-missing-trainer-for-dry-run", action="store_true")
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


def output_root(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.output_root is not None:
        return args.output_root
    return args.parent_root / str(cfg["output"]["audit_dir"])


def trainer_script_path(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    script = args.trainer_script or Path(str(cfg["trainer"]["canonical_trainer_script"]))
    if script.is_absolute():
        return script
    return PROJECT_ROOT / script


def shell_join(parts: list[str | Path]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def normalize_months(values: list[str] | None) -> set[str] | None:
    if values is None:
        return None
    return {str(value).lower() for value in values}


def normalize_regions(values: list[str] | None) -> set[str] | None:
    if values is None:
        return None
    return {str(value).upper() for value in values}


def validate_prerequisites(parent: Path, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    required = [
        ("stage6b_validation", parent / cfg["parent_store"]["stage6b_validation_report"]),
        ("stage6b_training_plan", parent / cfg["parent_store"]["stage6b_training_plan_csv"]),
        ("stage6b_parallel_plan", parent / cfg["parent_store"]["stage6b_parallel_plan_csv"]),
    ]
    for name, path in required:
        ok = path.exists()
        checks.append({"name": f"{name}_exists", "ok": ok, "detail": str(path)})
        if not ok:
            errors.append(f"Missing {name}: {path}")
    validation_path = parent / cfg["parent_store"]["stage6b_validation_report"]
    if validation_path.exists():
        payload = read_json(validation_path)
        ok = bool(payload.get("ok"))
        checks.append({"name": "stage6b_validation_ok", "ok": ok, "detail": str(validation_path)})
        if not ok:
            errors.append(f"Stage 6B validation is not ok: {validation_path}")
    return checks, errors


def build_command(
    cfg: dict[str, Any],
    trainer: Path,
    row: dict[str, Any],
    parent_root: Path,
    output_root: Path,
    execute_training: bool,
) -> str:
    model_output_root = output_root / "model_artifacts" / str(row["month_id"]) / str(row["region_id"])
    parts: list[str | Path] = [
        cfg["training_execution"]["command_python"],
        trainer,
        "--parent-root",
        parent_root,
        "--month",
        str(row["month_id"]),
        "--region",
        str(row["region_id"]),
        "--architecture-family",
        str(row["architecture_family"]),
        "--model-output-root",
        model_output_root,
    ]
    parts.extend(str(flag) for flag in cfg["training_execution"]["common_flags"])
    if execute_training:
        parts.append("--execute-training")
    return shell_join(parts)


def selected_plan_rows(plan: pd.DataFrame, months: set[str] | None, regions: set[str] | None) -> pd.DataFrame:
    df = plan.copy()
    df["month_id"] = df["month_id"].astype(str).str.lower()
    df["region_id"] = df["region_id"].astype(str).str.upper()
    if months is not None:
        df = df[df["month_id"].isin(months)]
    if regions is not None:
        df = df[df["region_id"].isin(regions)]
    df = df[df["train_ready"].map(bool_value)]
    return df.sort_values(["month_id", "region_id"]).reset_index(drop=True)


def build_command_plan(args: argparse.Namespace, cfg: dict[str, Any], rows: pd.DataFrame, out_root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    trainer = trainer_script_path(args, cfg)
    trainer_exists = trainer.exists()
    adapter_status = str(cfg["trainer"]["current_adapter_status"])
    trainer_runnable = bool(trainer_exists and adapter_status == "stage5c_adapter_ready")
    if not trainer_exists:
        warnings.append(f"Canonical trainer script does not exist yet: {trainer}")
    elif not trainer_runnable:
        warnings.append(f"Canonical trainer exists but adapter status is not runnable: {adapter_status}")

    command_rows: list[dict[str, Any]] = []
    for row in rows.to_dict("records"):
        command = build_command(cfg, trainer, row, args.parent_root, out_root, bool(args.execute_training))
        reason = "ready_to_execute" if trainer_runnable else "blocked_until_stage5c_trainer_adapter_exists"
        command_rows.append(
            {
                "month_id": row["month_id"],
                "region_id": row["region_id"],
                "region_name": row["region_name"],
                "architecture_family": row["architecture_family"],
                "previous_final_policy_family": row.get("previous_final_policy_family", ""),
                "policy_hint_json": row.get("policy_hint_json", "{}"),
                "trainer_script": str(trainer),
                "trainer_exists": trainer_exists,
                "trainer_adapter_status": adapter_status,
                "runnable": trainer_runnable,
                "blocked_reason": "" if trainer_runnable else reason,
                "command": command,
                "train_row_count": int(row["train_row_count"]),
                "train_positive_count": int(row["train_positive_count"]),
                "calibration_row_count": int(row["calibration_row_count"]),
                "calibration_positive_count": int(row["calibration_positive_count"]),
                "test_reporting_only_row_count": int(row["test_reporting_only_row_count"]),
                "test_reporting_only_positive_count": int(row["test_reporting_only_positive_count"]),
                "selection_splits": row["selection_splits"],
                "test_usage": row["test_usage"],
            }
        )
    return command_rows, warnings


def write_batch_scripts(
    cfg: dict[str, Any],
    out_root: Path,
    command_rows: list[dict[str, Any]],
    max_parallel_regions: int,
) -> list[dict[str, Any]]:
    run_root = ensure_dir(out_root / cfg["output"]["run_scripts_dir"])
    log_root = ensure_dir(out_root / cfg["output"]["logs_dir"])
    script_rows: list[dict[str, Any]] = []
    by_month: dict[str, list[dict[str, Any]]] = {}
    for row in command_rows:
        by_month.setdefault(str(row["month_id"]), []).append(row)

    for month_id in sorted(by_month):
        rows = sorted(by_month[month_id], key=lambda item: item["region_id"])
        for batch_number, start in enumerate(range(0, len(rows), max_parallel_regions), start=1):
            batch = rows[start : start + max_parallel_regions]
            batch_id = f"{month_id}_stage6c_batch_{batch_number:02d}"
            script_path = run_root / f"run_{batch_id}.sh"
            lines = [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                "cd /home/ubuntu/wildfire_refactor",
            ]
            for key, value in cfg["training_execution"]["environment"].items():
                lines.append(f"export {key}={shlex.quote(str(value))}")
            lines.append("")
            lines.append(f"echo '[Stage6C] Starting {batch_id}'")
            pids: list[str] = []
            for row in batch:
                log_path = log_root / f"{batch_id}_{row['region_id']}.log"
                if bool(row["runnable"]):
                    lines.append(f"({row['command']}) 2>&1 | tee {shlex.quote(str(log_path))} &")
                    pids.append("$!")
                    lines.append(f"pids+=(\"$!\")")
                else:
                    lines.append(
                        "echo "
                        + shlex.quote(
                            f"BLOCKED {row['month_id']}/{row['region_id']}: {row['blocked_reason']}"
                        )
                    )
                script_rows.append(
                    {
                        "batch_id": batch_id,
                        "month_id": month_id,
                        "regions": " ".join(str(item["region_id"]) for item in batch),
                        "script_path": str(script_path),
                        "log_dir": str(log_root),
                        "runnable": all(bool(item["runnable"]) for item in batch),
                    }
                )
            if pids:
                lines.insert(5, "pids=()")
                lines.append('for pid in "${pids[@]}"; do wait "$pid"; done')
            lines.append(f"echo '[Stage6C] Finished {batch_id}'")
            script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            try:
                script_path.chmod(0o755)
            except OSError:
                pass
    return script_rows


def write_doc(path: Path, validation: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    lines = [
        "# Stage 6C Controlled Training Launcher",
        "",
        f"Generated at UTC: `{validation['created_at_utc']}`",
        f"Status: `{'PASS' if validation['ok'] else 'FAIL'}`",
        "",
        "## Purpose",
        "",
        "Stage 6C turns the Stage 6B month-region training recipe into guarded",
        "training commands and optional shell run scripts. It does not rebuild",
        "Stage 3, Stage 4, or Stage 5 features.",
        "",
        "## Safety",
        "",
        "- Dry-run mode never trains models.",
        "- Execute mode requires explicit months and regions.",
        "- Execute mode refuses missing or unadapted canonical trainers.",
        "- Test labels remain reporting-only and are not used for selection.",
        "- Older month scripts must not be called directly unless adapted to Stage 5C views.",
        "",
        "## Summary",
        "",
        f"- Selected command rows: `{validation['summary']['selected_command_rows']}`",
        f"- Runnable command rows: `{validation['summary']['runnable_command_rows']}`",
        f"- Run scripts written: `{validation['summary']['run_script_rows']}`",
        f"- Execute requested: `{validation['summary']['execute_training']}`",
        f"- Errors: `{len(validation['errors'])}`",
        f"- Warnings: `{len(validation['warnings'])}`",
        "",
        "## Outputs",
        "",
    ]
    for name, value in validation["outputs"].items():
        lines.append(f"- `{name}`: `{value}`")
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
    cfg = read_yaml(args.stage6c_config)
    out_root = ensure_dir(output_root(args, cfg))
    checks, errors = validate_prerequisites(args.parent_root, cfg)
    warnings: list[str] = []

    if args.execute_training:
        if cfg["execution_guard"]["require_explicit_months_for_execute"] and args.months is None:
            errors.append("Execute mode requires explicit --months.")
        if cfg["execution_guard"]["require_explicit_regions_for_execute"] and args.regions is None:
            errors.append("Execute mode requires explicit --regions.")

    training_plan_path = args.parent_root / cfg["parent_store"]["stage6b_training_plan_csv"]
    training_plan = pd.read_csv(training_plan_path) if training_plan_path.exists() else pd.DataFrame()
    selected = selected_plan_rows(training_plan, normalize_months(args.months), normalize_regions(args.regions))
    if selected.empty:
        errors.append("No train-ready Stage 6B rows selected.")

    max_parallel = int(args.max_parallel_regions or cfg["training_execution"]["max_parallel_regions"])
    if max_parallel < 1:
        errors.append("--max-parallel-regions must be >= 1")

    command_rows, command_warnings = build_command_plan(args, cfg, selected, out_root)
    warnings.extend(command_warnings)
    runnable_count = sum(1 for row in command_rows if bool(row["runnable"]))
    if args.execute_training and runnable_count != len(command_rows):
        errors.append("Execute mode refused because one or more selected trainer commands are not runnable.")

    run_script_rows: list[dict[str, Any]] = []
    if args.write_run_scripts or args.execute_training:
        run_script_rows = write_batch_scripts(cfg, out_root, command_rows, max_parallel)

    outputs = {
        "command_plan_csv": str(out_root / "stage6c_training_command_plan.csv"),
        "batch_run_scripts_csv": str(out_root / "stage6c_batch_run_scripts.csv"),
        "validation_report": str(out_root / "stage6c_validation_report.json"),
        "reproducibility_stamp": str(out_root / "stage6c_reproducibility_stamp.json"),
    }
    if args.write_doc:
        outputs["doc"] = str(PROJECT_ROOT / cfg["output"]["docs_file"])

    write_csv(
        out_root / "stage6c_training_command_plan.csv",
        command_rows,
        [
            "month_id",
            "region_id",
            "region_name",
            "architecture_family",
            "previous_final_policy_family",
            "policy_hint_json",
            "trainer_script",
            "trainer_exists",
            "trainer_adapter_status",
            "runnable",
            "blocked_reason",
            "command",
            "train_row_count",
            "train_positive_count",
            "calibration_row_count",
            "calibration_positive_count",
            "test_reporting_only_row_count",
            "test_reporting_only_positive_count",
            "selection_splits",
            "test_usage",
        ],
    )
    write_csv(
        out_root / "stage6c_batch_run_scripts.csv",
        run_script_rows,
        ["batch_id", "month_id", "regions", "script_path", "log_dir", "runnable"],
    )
    stamp = {
        "stage": "stage6c_controlled_training_launcher",
        "created_at_utc": iso_now(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "git_commit": git_commit(),
        "command": " ".join(sys.argv),
        "project_root": str(PROJECT_ROOT),
        "parent_root": str(args.parent_root),
        "output_root": str(out_root),
    }
    write_json(out_root / "stage6c_reproducibility_stamp.json", stamp)

    checks.extend(
        [
            {"name": "no_feature_rebuild", "ok": True, "detail": "Stage 6C never calls Stage3/4/5 builders."},
            {"name": "dry_run_no_training", "ok": not args.execute_training, "detail": "Dry-run mode does not train models."},
            {
                "name": "no_policy_selection",
                "ok": True,
                "detail": "Stage 6C only forwards previous policy hints for later training/reporting context.",
            },
            {
                "name": "test_reporting_only_no_selection",
                "ok": True,
                "detail": "Test split is passed only as reporting-only to the future trainer.",
            },
            {
                "name": "trainer_adapter_runnable",
                "ok": runnable_count == len(command_rows),
                "detail": f"runnable={runnable_count} selected={len(command_rows)}",
            },
        ]
    )
    validation = {
        "ok": not errors,
        "created_at_utc": iso_now(),
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "summary": {
            "selected_command_rows": len(command_rows),
            "runnable_command_rows": runnable_count,
            "run_script_rows": len(run_script_rows),
            "execute_training": bool(args.execute_training),
            "max_parallel_regions": max_parallel,
            "no_feature_rebuild": True,
            "no_policy_selection": True,
        },
        "outputs": outputs,
    }
    write_json(out_root / "stage6c_validation_report.json", validation)

    if args.write_doc:
        write_doc(PROJECT_ROOT / cfg["output"]["docs_file"], validation)

    if args.print_summary:
        print("Stage 6C Controlled Training Launcher")
        print("-------------------------------------")
        print(f"Status: {'PASS' if validation['ok'] else 'FAIL'}")
        print(f"Mode: {'execute-training' if args.execute_training else 'dry-run'}")
        print(f"Parent root: {args.parent_root}")
        print(f"Output root: {out_root}")
        print(f"Selected command rows: {len(command_rows)}")
        print(f"Runnable command rows: {runnable_count}")
        print(f"Run script rows: {len(run_script_rows)}")
        print(f"Validation: {outputs['validation_report']}")
        if args.write_doc:
            print(f"Doc: {outputs['doc']}")
        if warnings:
            print(f"Warnings: {len(warnings)}")
            for warning in warnings:
                print(f"  - {warning}")
        if errors:
            print("Errors:")
            for error in errors:
                print(f"  - {error}")

    return 0 if validation["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
