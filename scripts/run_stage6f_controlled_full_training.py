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
            "Stage 6F controlled full-training launcher. Default mode writes run "
            "plans/scripts only. Use --execute-full-training to actually train."
        )
    )
    parser.add_argument("--stage6f-config", type=Path, default=PROJECT_ROOT / "configs" / "stage6f_controlled_full_training.yaml")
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
    parser.add_argument("--execute-full-training", action="store_true")
    parser.add_argument("--execute-batch-id", default=None)
    parser.add_argument("--no-skip-existing", action="store_true")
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


def normalize_months(values: list[str] | None, cfg: dict[str, Any]) -> list[str]:
    source = values if values is not None else cfg["default_training_scope"]["months"]
    return [str(value).lower() for value in source]


def normalize_regions(values: list[str] | None, cfg: dict[str, Any]) -> list[str]:
    source = values if values is not None else cfg["default_training_scope"]["regions"]
    return [str(value).upper() for value in source]


def validate_prerequisites(parent: Path, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    required = [
        ("stage6c_validation", parent / cfg["parent_store"]["stage6c_validation_report"]),
        ("stage6c_command_plan", parent / cfg["parent_store"]["stage6c_command_plan_csv"]),
        ("stage6e_validation", parent / cfg["parent_store"]["stage6e_validation_report"]),
        ("trainer_script", PROJECT_ROOT / cfg["trainer"]["script"]),
    ]
    for name, path in required:
        ok = path.exists()
        checks.append({"name": f"{name}_exists", "ok": ok, "detail": str(path)})
        if not ok:
            errors.append(f"Missing {name}: {path}")
    for name, rel in [
        ("stage6c_validation_ok", cfg["parent_store"]["stage6c_validation_report"]),
        ("stage6e_validation_ok", cfg["parent_store"]["stage6e_validation_report"]),
    ]:
        path = parent / rel
        if path.exists():
            payload = read_json(path)
            ok = bool(payload.get("ok"))
            checks.append({"name": name, "ok": ok, "detail": str(path)})
            if not ok:
                errors.append(f"{name} is false: {path}")
    return checks, errors


def load_selected_commands(parent: Path, cfg: dict[str, Any], months: list[str], regions: list[str]) -> tuple[pd.DataFrame, list[str]]:
    errors: list[str] = []
    path = parent / cfg["parent_store"]["stage6c_command_plan_csv"]
    if not path.exists():
        return pd.DataFrame(), [f"Missing Stage 6C command plan: {path}"]
    plan = pd.read_csv(path)
    plan["month_id"] = plan["month_id"].astype(str).str.lower()
    plan["region_id"] = plan["region_id"].astype(str).str.upper()
    selected = plan[plan["month_id"].isin(set(months)) & plan["region_id"].isin(set(regions))].copy()
    if selected.empty:
        errors.append(f"No Stage 6C runnable rows selected for months={months} regions={regions}")
    selected["runnable_bool"] = selected["runnable"].astype(str).str.lower().isin(["true", "1", "yes"])
    blocked = selected[~selected["runnable_bool"]]
    if not blocked.empty:
        errors.append(f"{len(blocked)} selected command rows are not runnable.")
    return selected.sort_values(["month_id", "region_id"]).reset_index(drop=True), errors


def build_full_command(row: dict[str, Any], cfg: dict[str, Any], out_root: Path, parent_root: Path) -> tuple[str, Path, Path]:
    month = str(row["month_id"]).lower()
    region = str(row["region_id"]).upper()
    model_root = out_root / "model_artifacts" / month / region
    checkpoint = model_root / "checkpoints" / "model.pt"
    trainer = PROJECT_ROOT / cfg["trainer"]["script"]
    command = [
        "python3",
        str(trainer),
        "--parent-root",
        str(parent_root),
        "--month",
        month,
        "--region",
        region,
        "--architecture-family",
        str(row["architecture_family"]),
        "--model-output-root",
        str(model_root),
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
        "--execute-training",
        "--epochs",
        str(cfg["training_execution"]["epochs"]),
        "--batch-size",
        str(cfg["training_execution"]["batch_size"]),
        "--print-summary",
    ]
    return " ".join(shlex.quote(part) for part in command), model_root, checkpoint


def make_batches(command_rows: list[dict[str, Any]], max_parallel: int) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    by_month: dict[str, list[dict[str, Any]]] = {}
    for row in command_rows:
        by_month.setdefault(str(row["month_id"]), []).append(row)
    for month in sorted(by_month):
        rows = sorted(by_month[month], key=lambda item: str(item["region_id"]))
        for start in range(0, len(rows), max_parallel):
            batches.append(rows[start : start + max_parallel])
    return batches


def write_batch_scripts(
    cfg: dict[str, Any],
    out_root: Path,
    command_rows: list[dict[str, Any]],
    max_parallel: int,
    skip_existing: bool,
) -> list[dict[str, Any]]:
    run_root = ensure_dir(out_root / cfg["output"]["run_scripts_dir"])
    log_root = ensure_dir(out_root / cfg["output"]["logs_dir"])
    rows: list[dict[str, Any]] = []
    for batch_number, batch in enumerate(make_batches(command_rows, max_parallel), start=1):
        month = str(batch[0]["month_id"])
        batch_id = f"{month}_full_train_batch_{batch_number:02d}"
        script_path = run_root / f"run_{batch_id}.sh"
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "cd /home/ubuntu/wildfire_refactor",
            "pids=()",
        ]
        for key, value in cfg["training_execution"]["environment"].items():
            lines.append(f"export {key}={shlex.quote(str(value))}")
        lines.append(f"echo '[Stage6F] Starting {batch_id}'")
        for row in batch:
            log_path = log_root / f"{batch_id}_{row['region_id']}.log"
            checkpoint = Path(str(row["checkpoint_path"]))
            if skip_existing:
                lines.append(f"if [ -f {shlex.quote(str(checkpoint))} ]; then")
                lines.append(f"  echo '[Stage6F] Skipping existing checkpoint: {checkpoint}'")
                lines.append("else")
                lines.append(f"  ({row['full_training_command']}) 2>&1 | tee {shlex.quote(str(log_path))} &")
                lines.append("  pids+=(\"$!\")")
                lines.append("fi")
            else:
                lines.append(f"({row['full_training_command']}) 2>&1 | tee {shlex.quote(str(log_path))} &")
                lines.append("pids+=(\"$!\")")
        lines.append('for pid in "${pids[@]}"; do wait "$pid"; done')
        lines.append(f"echo '[Stage6F] Finished {batch_id}'")
        script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            script_path.chmod(0o755)
        except OSError:
            pass
        rows.append(
            {
                "batch_id": batch_id,
                "month_id": month,
                "regions": " ".join(str(row["region_id"]) for row in batch),
                "script_path": str(script_path),
                "log_dir": str(log_root),
                "region_count": len(batch),
            }
        )
    return rows


def run_script(script_path: Path, timeout_minutes: int) -> dict[str, Any]:
    started = iso_now()
    proc = subprocess.run(
        ["bash", str(script_path)],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=int(timeout_minutes) * 60,
        env={**os.environ, "PYTHONUNBUFFERED": "1", "HDF5_USE_FILE_LOCKING": "FALSE"},
    )
    return {
        "started_at_utc": started,
        "finished_at_utc": iso_now(),
        "returncode": int(proc.returncode),
        "stdout_tail": proc.stdout.splitlines()[-80:],
    }


def write_doc(path: Path, validation: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    lines = [
        "# Stage 6F Controlled Full Training Report",
        "",
        f"Generated at UTC: `{validation['created_at_utc']}`",
        f"Status: `{'PASS' if validation['ok'] else 'FAIL'}`",
        "",
        "## Purpose",
        "",
        "Stage 6F prepares or executes full month-region training through the",
        "canonical Stage 6D trainer. It does not rebuild Stage 3, Stage 4, or",
        "Stage 5 features, and it does not select thresholds or policies.",
        "",
        "## Summary",
        "",
        f"- Mode: `{validation['summary']['mode']}`",
        f"- Months: `{validation['summary']['months']}`",
        f"- Regions: `{validation['summary']['regions']}`",
        f"- Selected commands: `{validation['summary']['selected_command_rows']}`",
        f"- Batches: `{validation['summary']['batch_rows']}`",
        f"- Executed batch: `{validation['summary']['executed_batch_id']}`",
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
    cfg = read_yaml(args.stage6f_config)
    out_root = ensure_dir(output_root(args, cfg))
    months = normalize_months(args.months, cfg)
    regions = normalize_regions(args.regions, cfg)
    max_parallel = int(args.max_parallel_regions or cfg["training_execution"]["max_parallel_regions"])
    skip_existing = bool(cfg["training_execution"]["skip_existing_checkpoints"] and not args.no_skip_existing)

    checks, errors = validate_prerequisites(args.parent_root, cfg)
    selected, select_errors = load_selected_commands(args.parent_root, cfg, months, regions)
    errors.extend(select_errors)
    if max_parallel < 1:
        errors.append("--max-parallel-regions must be >= 1")

    command_rows: list[dict[str, Any]] = []
    if not selected.empty:
        for row in selected.to_dict("records"):
            command, model_root, checkpoint = build_full_command(row, cfg, out_root, args.parent_root)
            command_rows.append(
                {
                    "month_id": str(row["month_id"]),
                    "region_id": str(row["region_id"]),
                    "region_name": str(row["region_name"]),
                    "architecture_family": str(row["architecture_family"]),
                    "previous_final_policy_family": str(row["previous_final_policy_family"]),
                    "policy_hint_json": str(row["policy_hint_json"]),
                    "train_row_count": int(row["train_row_count"]),
                    "train_positive_count": int(row["train_positive_count"]),
                    "calibration_row_count": int(row["calibration_row_count"]),
                    "calibration_positive_count": int(row["calibration_positive_count"]),
                    "test_reporting_only_row_count": int(row["test_reporting_only_row_count"]),
                    "test_reporting_only_positive_count": int(row["test_reporting_only_positive_count"]),
                    "model_output_root": str(model_root),
                    "checkpoint_path": str(checkpoint),
                    "checkpoint_exists_before": checkpoint.exists(),
                    "full_training_command": command,
                }
            )

    batch_rows = write_batch_scripts(cfg, out_root, command_rows, max_parallel, skip_existing)
    executed_batch_id: str | None = None
    run_result: dict[str, Any] | None = None
    if args.execute_full_training:
        if not args.execute_batch_id:
            errors.append("Execute mode requires --execute-batch-id.")
        else:
            matches = [row for row in batch_rows if row["batch_id"] == args.execute_batch_id]
            if not matches:
                errors.append(f"Unknown --execute-batch-id {args.execute_batch_id}")
            elif not errors:
                executed_batch_id = args.execute_batch_id
                timeout = int(cfg["training_execution"]["command_timeout_minutes_per_region"]) * max_parallel
                run_result = run_script(Path(matches[0]["script_path"]), timeout)
                if run_result["returncode"] != 0:
                    errors.append(f"Batch {args.execute_batch_id} failed with return code {run_result['returncode']}")

    for row in command_rows:
        row["checkpoint_exists_after"] = Path(str(row["checkpoint_path"])).exists()

    command_plan_path = out_root / "stage6f_full_training_command_plan.csv"
    batch_plan_path = out_root / "stage6f_full_training_batch_plan.csv"
    validation_path = out_root / "stage6f_validation_report.json"
    stamp_path = out_root / "stage6f_reproducibility_stamp.json"
    outputs = {
        "command_plan_csv": str(command_plan_path),
        "batch_plan_csv": str(batch_plan_path),
        "validation_report": str(validation_path),
        "reproducibility_stamp": str(stamp_path),
        "model_artifacts_root": str(out_root / "model_artifacts"),
    }
    if args.write_doc:
        outputs["doc"] = str(PROJECT_ROOT / cfg["output"]["docs_file"])

    atomic_write_csv(pd.DataFrame(command_rows), command_plan_path)
    atomic_write_csv(pd.DataFrame(batch_rows), batch_plan_path)
    stamp = {
        "stage": "stage6f_controlled_full_training",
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
    atomic_write_json(stamp_path, stamp)
    checks.extend(
        [
            {"name": "no_feature_rebuild", "ok": True, "detail": "Stage 6F only calls Stage 6D trainer."},
            {"name": "no_policy_selection", "ok": True, "detail": "No threshold/policy selection in Stage 6F."},
            {"name": "execute_requires_batch_id", "ok": (not args.execute_full_training) or bool(args.execute_batch_id), "detail": str(args.execute_batch_id)},
            {"name": "selected_commands_present", "ok": bool(command_rows), "detail": f"count={len(command_rows)}"},
        ]
    )
    validation = {
        "ok": not errors,
        "created_at_utc": iso_now(),
        "checks": checks,
        "errors": errors,
        "run_result": run_result,
        "summary": {
            "mode": "execute-full-training" if args.execute_full_training else "dry-run",
            "months": " ".join(months),
            "regions": " ".join(regions),
            "selected_command_rows": len(command_rows),
            "batch_rows": len(batch_rows),
            "max_parallel_regions": max_parallel,
            "skip_existing_checkpoints": skip_existing,
            "executed_batch_id": executed_batch_id,
            "no_feature_rebuild": True,
            "no_policy_selection": True,
        },
        "outputs": outputs,
    }
    atomic_write_json(validation_path, validation)
    if args.write_doc:
        write_doc(PROJECT_ROOT / cfg["output"]["docs_file"], validation)

    if args.print_summary:
        print("Stage 6F Controlled Full Training")
        print("---------------------------------")
        print(f"Status: {'PASS' if validation['ok'] else 'FAIL'}")
        print(f"Mode: {validation['summary']['mode']}")
        print(f"Months: {' '.join(months)}")
        print(f"Regions: {' '.join(regions)}")
        print(f"Selected command rows: {len(command_rows)}")
        print(f"Batch rows: {len(batch_rows)}")
        print(f"Output root: {out_root}")
        print(f"Validation: {validation_path}")
        if args.write_doc:
            print(f"Doc: {outputs['doc']}")
        if run_result:
            print(f"Executed batch: {executed_batch_id}")
            print(f"Return code: {run_result['returncode']}")
            print("Run tail:")
            for line in run_result["stdout_tail"][-20:]:
                print(f"  {line}")
        if errors:
            print("Errors:")
            for error in errors:
                print(f"  - {error}")

    return 0 if validation["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
