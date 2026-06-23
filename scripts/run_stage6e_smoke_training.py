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
            "Stage 6E tiny smoke training wrapper. Default mode writes a plan only; "
            "use --execute-smoke-training to run one capped smoke-training job."
        )
    )
    parser.add_argument("--stage6e-config", type=Path, default=PROJECT_ROOT / "configs" / "stage6e_smoke_training.yaml")
    parser.add_argument(
        "--parent-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--month", default=None)
    parser.add_argument("--region", default=None)
    parser.add_argument("--execute-smoke-training", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-rows-per-target-month", type=int, default=None)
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


def output_root(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.output_root is not None:
        return args.output_root
    return args.parent_root / str(cfg["output"]["audit_dir"])


def selected_job(args: argparse.Namespace, cfg: dict[str, Any]) -> tuple[str, str]:
    month = str(args.month or cfg["default_smoke_job"]["month_id"]).lower()
    region = str(args.region or cfg["default_smoke_job"]["region_id"]).upper()
    return month, region


def validate_prerequisites(parent: Path, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    required = [
        ("stage6c_validation", parent / cfg["parent_store"]["stage6c_validation_report"]),
        ("stage6c_command_plan", parent / cfg["parent_store"]["stage6c_command_plan_csv"]),
        ("trainer_script", PROJECT_ROOT / cfg["trainer"]["script"]),
    ]
    for name, path in required:
        ok = path.exists()
        checks.append({"name": f"{name}_exists", "ok": ok, "detail": str(path)})
        if not ok:
            errors.append(f"Missing {name}: {path}")
    validation_path = parent / cfg["parent_store"]["stage6c_validation_report"]
    if validation_path.exists():
        payload = read_json(validation_path)
        ok = bool(payload.get("ok"))
        checks.append({"name": "stage6c_validation_ok", "ok": ok, "detail": str(validation_path)})
        if not ok:
            errors.append(f"Stage 6C validation is not ok: {validation_path}")
    return checks, errors


def command_row(parent: Path, cfg: dict[str, Any], month: str, region: str) -> tuple[dict[str, Any] | None, str | None]:
    plan_path = parent / cfg["parent_store"]["stage6c_command_plan_csv"]
    if not plan_path.exists():
        return None, f"Missing Stage 6C command plan: {plan_path}"
    plan = pd.read_csv(plan_path)
    plan["month_id"] = plan["month_id"].astype(str).str.lower()
    plan["region_id"] = plan["region_id"].astype(str).str.upper()
    match = plan[(plan["month_id"] == month) & (plan["region_id"] == region)]
    if match.empty:
        return None, f"No Stage 6C command row for {month}/{region}"
    row = match.iloc[0].to_dict()
    runnable = str(row.get("runnable", "")).lower() == "true" or row.get("runnable") is True
    if not runnable:
        return row, f"Stage 6C command row is not runnable for {month}/{region}: {row.get('blocked_reason')}"
    return row, None


def build_smoke_command(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    row: dict[str, Any],
    month: str,
    region: str,
    out_root: Path,
) -> list[str]:
    trainer = PROJECT_ROOT / cfg["trainer"]["script"]
    smoke_cfg = cfg["smoke_training"]
    model_output_root = out_root / "model_artifacts" / month / region
    return [
        "python3",
        str(trainer),
        "--parent-root",
        str(args.parent_root),
        "--month",
        month,
        "--region",
        region,
        "--architecture-family",
        str(row["architecture_family"]),
        "--model-output-root",
        str(model_output_root),
        "--use-stage5c-views",
        "--train-split",
        "train",
        "--selection-split",
        "calibration",
        "--test-split",
        "test_reporting_only",
        "--no-test-label-selection",
        "--write-manifest",
        "--write-metrics",
        "--smoke-train",
        "--epochs",
        str(args.epochs or smoke_cfg["epochs"]),
        "--batch-size",
        str(args.batch_size or smoke_cfg["batch_size"]),
        "--max-rows-per-target-month",
        str(args.max_rows_per_target_month or smoke_cfg["max_rows_per_target_month"]),
        "--print-summary",
    ]


def run_command(command: list[str], log_path: Path) -> dict[str, Any]:
    ensure_dir(log_path.parent)
    started = iso_now()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1", "HDF5_USE_FILE_LOCKING": "FALSE"},
        )
        log.write(proc.stdout)
    return {
        "started_at_utc": started,
        "finished_at_utc": iso_now(),
        "returncode": int(proc.returncode),
        "log_path": str(log_path),
        "stdout_tail": proc.stdout.splitlines()[-40:],
    }


def write_doc(path: Path, validation: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    lines = [
        "# Stage 6E Smoke Training Report",
        "",
        f"Generated at UTC: `{validation['created_at_utc']}`",
        f"Status: `{'PASS' if validation['ok'] else 'FAIL'}`",
        "",
        "## Purpose",
        "",
        "Stage 6E runs one tiny capped smoke-training job through the canonical",
        "Stage 6D trainer. It validates the training path without launching full",
        "month-region training.",
        "",
        "## Summary",
        "",
        f"- Job: `{validation['summary']['month']}/{validation['summary']['region']}`",
        f"- Executed: `{validation['summary']['executed']}`",
        f"- Return code: `{validation['summary']['returncode']}`",
        f"- Checkpoint exists: `{validation['summary']['checkpoint_exists']}`",
        f"- Metrics exists: `{validation['summary']['metrics_exists']}`",
        f"- Errors: `{len(validation['errors'])}`",
        "",
        "## Outputs",
        "",
    ]
    for name, value in validation["outputs"].items():
        lines.append(f"- `{name}`: `{value}`")
    if validation["errors"]:
        lines.extend(["", "## Errors", ""])
        for error in validation["errors"]:
            lines.append(f"- {error}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    cfg = read_yaml(args.stage6e_config)
    month, region = selected_job(args, cfg)
    out_root = ensure_dir(output_root(args, cfg))
    log_root = ensure_dir(out_root / cfg["output"]["logs_dir"])

    checks, errors = validate_prerequisites(args.parent_root, cfg)
    row, row_error = command_row(args.parent_root, cfg, month, region)
    if row_error:
        errors.append(row_error)
    command: list[str] = []
    if row is not None:
        command = build_smoke_command(args, cfg, row, month, region, out_root)

    run_result: dict[str, Any] | None = None
    if args.execute_smoke_training and not errors:
        log_path = log_root / f"stage6e_smoke_{month}_{region}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.log"
        run_result = run_command(command, log_path)
        if run_result["returncode"] != 0:
            errors.append(f"Smoke training command failed with return code {run_result['returncode']}")

    model_root = out_root / "model_artifacts" / month / region
    checkpoint = model_root / "checkpoints" / "model.pt"
    metrics = model_root / "metrics" / "model_metrics_by_split.csv"
    manifest = model_root / "training_manifest.json"
    audit = model_root / "no_test_label_selection_audit.json"
    executed = bool(args.execute_smoke_training)
    if executed and not checkpoint.exists():
        errors.append(f"Expected smoke checkpoint missing: {checkpoint}")
    if executed and not metrics.exists():
        errors.append(f"Expected smoke metrics missing: {metrics}")
    if executed and not audit.exists():
        errors.append(f"Expected no-test-selection audit missing: {audit}")

    checks.extend(
        [
            {"name": "no_feature_rebuild", "ok": True, "detail": "Stage 6E only calls Stage 6D trainer."},
            {"name": "no_policy_selection", "ok": True, "detail": "No threshold/policy search is performed."},
            {"name": "smoke_train_only", "ok": True, "detail": "Uses --smoke-train, capped rows, and one epoch by default."},
            {"name": "checkpoint_exists_if_executed", "ok": (not executed) or checkpoint.exists(), "detail": str(checkpoint)},
            {"name": "metrics_exists_if_executed", "ok": (not executed) or metrics.exists(), "detail": str(metrics)},
        ]
    )

    outputs = {
        "command_plan_csv": str(out_root / "stage6e_smoke_command_plan.csv"),
        "validation_report": str(out_root / "stage6e_validation_report.json"),
        "reproducibility_stamp": str(out_root / "stage6e_reproducibility_stamp.json"),
        "model_root": str(model_root),
        "checkpoint": str(checkpoint),
        "metrics": str(metrics),
        "manifest": str(manifest),
        "no_test_selection_audit": str(audit),
    }
    if run_result is not None:
        outputs["log_path"] = str(run_result["log_path"])
    if args.write_doc:
        outputs["doc"] = str(PROJECT_ROOT / cfg["output"]["docs_file"])

    command_row_payload = {
        "month": month,
        "region": region,
        "execute_smoke_training": bool(args.execute_smoke_training),
        "command": " ".join(shlex.quote(part) for part in command),
        "model_root": str(model_root),
    }
    atomic_write_csv(pd.DataFrame([command_row_payload]), out_root / "stage6e_smoke_command_plan.csv")

    stamp = {
        "stage": "stage6e_smoke_training",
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
    atomic_write_json(out_root / "stage6e_reproducibility_stamp.json", stamp)

    validation = {
        "ok": not errors,
        "created_at_utc": iso_now(),
        "checks": checks,
        "errors": errors,
        "run_result": run_result,
        "summary": {
            "month": month,
            "region": region,
            "executed": executed,
            "returncode": None if run_result is None else run_result["returncode"],
            "checkpoint_exists": checkpoint.exists(),
            "metrics_exists": metrics.exists(),
            "no_feature_rebuild": True,
            "no_policy_selection": True,
        },
        "outputs": outputs,
    }
    atomic_write_json(out_root / "stage6e_validation_report.json", validation)
    if args.write_doc:
        write_doc(PROJECT_ROOT / cfg["output"]["docs_file"], validation)

    if args.print_summary:
        print("Stage 6E Smoke Training")
        print("-----------------------")
        print(f"Status: {'PASS' if validation['ok'] else 'FAIL'}")
        print(f"Mode: {'execute-smoke-training' if executed else 'dry-run'}")
        print(f"Job: {month}/{region}")
        print(f"Output root: {out_root}")
        print(f"Checkpoint exists: {checkpoint.exists()}")
        print(f"Metrics exists: {metrics.exists()}")
        if run_result is not None:
            print(f"Return code: {run_result['returncode']}")
            print(f"Log: {run_result['log_path']}")
            print("Log tail:")
            for line in run_result["stdout_tail"][-12:]:
                print(f"  {line}")
        if errors:
            print("Errors:")
            for error in errors:
                print(f"  - {error}")

    return 0 if validation["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
