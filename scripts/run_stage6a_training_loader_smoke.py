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

from wildfire_pipeline.io_utils import atomic_save_npy, atomic_write_csv, atomic_write_json, ensure_dir  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 6A training-loader contract and smoke test. Default mode is "
            "plan-only; sample loading requires --execute-loader-smoke."
        )
    )
    parser.add_argument("--stage6a-config", type=Path, default=PROJECT_ROOT / "configs" / "stage6a_training_loader_smoke.yaml")
    parser.add_argument(
        "--parent-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--execute-loader-smoke", action="store_true")
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--regions", nargs="+", default=None)
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--write-sample-batches", action="store_true")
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


def rel_template(root: Path, template: str, target_month: str) -> Path:
    return root / template.replace("YYYY-MM", target_month)


def select_smoke_views(args: argparse.Namespace, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    configured = [dict(row) for row in cfg["smoke_views"]]
    months = {str(m).lower() for m in args.months} if args.months else None
    regions = {str(r).upper() for r in args.regions} if args.regions else None
    splits = {str(s) for s in args.splits} if args.splits else None
    out: list[dict[str, Any]] = []
    for row in configured:
        month_id = str(row["month_id"]).lower()
        region_id = str(row["region_id"]).upper()
        if months is not None and month_id not in months:
            continue
        if regions is not None and region_id not in regions:
            continue
        row["month_id"] = month_id
        row["region_id"] = region_id
        if splits is not None:
            row["splits"] = [s for s in row["splits"] if s in splits]
        if row["splits"]:
            out.append(row)
    if not out:
        raise ValueError("No smoke views selected.")
    return out


def selected_view_keys(smoke_views: list[dict[str, Any]]) -> list[tuple[str, str, str, str]]:
    keys: list[tuple[str, str, str, str]] = []
    for row in smoke_views:
        for split in row["splits"]:
            keys.append((str(row["month_id"]), str(row["region_id"]), str(split), str(row.get("reason", ""))))
    return keys


def choose_target_months(target_months: list[str], limit: int) -> list[str]:
    if len(target_months) <= limit:
        return target_months
    if limit <= 1:
        return [target_months[0]]
    idx = np.linspace(0, len(target_months) - 1, int(limit), dtype=np.int64)
    return [target_months[int(i)] for i in idx]


def choose_rows(row_index: np.ndarray, sample_rows: int) -> np.ndarray:
    if row_index.size <= sample_rows:
        return row_index.astype(np.uint32, copy=False)
    idx = np.linspace(0, row_index.size - 1, int(sample_rows), dtype=np.int64)
    return row_index[idx].astype(np.uint32, copy=False)


def batch_slices(n_rows: int, batch_size: int) -> list[tuple[int, int]]:
    if n_rows <= 0:
        return []
    out: list[tuple[int, int]] = []
    start = 0
    while start < n_rows:
        end = min(start + batch_size, n_rows)
        out.append((start, end))
        start = end
    return out


def feature_manifest_for_month(parent: Path, cfg: dict[str, Any], target_month: str) -> dict[str, Any]:
    return {
        "static_features": str(parent / cfg["parent_store"]["static_features"]),
        "static_feature_names": str(parent / cfg["parent_store"]["static_feature_names"]),
        "monthly_features": str(rel_template(parent, cfg["parent_store"]["monthly_features_template"], target_month)),
        "monthly_feature_names": str(rel_template(parent, cfg["parent_store"]["monthly_feature_names_template"], target_month)),
        "labels": str(rel_template(parent, cfg["parent_store"]["labels_template"], target_month)),
    }


def validate_prerequisites(parent: Path, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    required_paths = [
        ("stage5c_validation", parent / cfg["parent_store"]["stage5c_validation_report"]),
        ("model_view_inventory", parent / cfg["parent_store"]["model_view_inventory"]),
        ("static_features", parent / cfg["parent_store"]["static_features"]),
        ("static_feature_names", parent / cfg["parent_store"]["static_feature_names"]),
    ]
    for name, path in required_paths:
        ok = path.exists()
        checks.append({"name": f"{name}_exists", "ok": ok, "detail": str(path)})
        if not ok:
            errors.append(f"Missing {name}: {path}")
    validation_path = parent / cfg["parent_store"]["stage5c_validation_report"]
    if validation_path.exists():
        validation = read_json(validation_path)
        ok = bool(validation.get("ok"))
        checks.append({"name": "stage5c_validation_ok", "ok": ok, "detail": str(validation_path)})
        if not ok:
            errors.append(f"Stage 5C validation not ok: {validation_path}")
    return checks, errors


def build_plan(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    smoke_views: list[dict[str, Any]],
    view_inventory: pd.DataFrame | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sample_rows = int(args.sample_rows or cfg["sample_policy"]["sample_rows_per_target_month"])
    batch_size = int(args.batch_size or cfg["sample_policy"]["batch_size"])
    rows: list[dict[str, Any]] = []
    view_lookup = None
    if view_inventory is not None:
        view_lookup = view_inventory.set_index(["month_id", "region_id", "split"])
    for month_id, region_id, split, reason in selected_view_keys(smoke_views):
        found = False
        target_months = ""
        row_count = None
        positive_count = None
        manifest_path = ""
        if view_lookup is not None and (month_id, region_id, split) in view_lookup.index:
            record = view_lookup.loc[(month_id, region_id, split)]
            found = True
            manifest_path = str(record["manifest_path"])
            row_count = int(record["row_count"])
            positive_count = int(record["positive_count_observed"])
            manifest = read_json(Path(manifest_path)) if Path(manifest_path).exists() else {}
            target_months = " ".join(manifest.get("target_months", []))
        rows.append(
            {
                "month_id": month_id,
                "region_id": region_id,
                "split": split,
                "reason": reason,
                "view_found": found,
                "view_manifest_path": manifest_path,
                "target_months": target_months,
                "row_count": row_count,
                "positive_count": positive_count,
                "sample_rows_per_target_month": sample_rows,
                "batch_size": batch_size,
                "execute_loader_smoke": bool(args.execute_loader_smoke),
            }
        )
    plan = {
        "stage": "stage6a_training_loader_smoke",
        "created_at_utc": iso_now(),
        "default_mode": "execute_loader_smoke" if args.execute_loader_smoke else "plan_only",
        "parent_root": str(args.parent_root),
        "selected_view_count": len(rows),
        "feature_assembly_order": cfg["loader_contract"]["feature_assembly_order"],
        "expected_features": {
            "static": int(cfg["loader_contract"]["expected_static_features"]),
            "monthly": int(cfg["loader_contract"]["expected_monthly_features"]),
            "full": int(cfg["loader_contract"]["expected_full_features"]),
        },
        "sample_policy": {
            "sample_rows_per_target_month": sample_rows,
            "sample_target_months_per_view": int(cfg["sample_policy"]["sample_target_months_per_view"]),
            "batch_size": batch_size,
            "write_sample_batches": bool(args.write_sample_batches or cfg["sample_policy"]["write_sample_batches"]),
        },
        "no_training": True,
        "no_policy_selection": True,
        "no_feature_rebuild": True,
        "test_split_usage": cfg["splits"]["test_reporting_only"],
    }
    return plan, rows


def execute_loader_smoke(
    parent: Path,
    cfg: dict[str, Any],
    plan_rows: list[dict[str, Any]],
    out: Path,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    sample_rows_out: list[dict[str, Any]] = []
    static_path = parent / cfg["parent_store"]["static_features"]
    static_names_path = parent / cfg["parent_store"]["static_feature_names"]
    x_static = np.load(static_path, mmap_mode="r", allow_pickle=False)
    static_names = read_json(static_names_path)
    expected_static = int(cfg["loader_contract"]["expected_static_features"])
    expected_monthly = int(cfg["loader_contract"]["expected_monthly_features"])
    expected_full = int(cfg["loader_contract"]["expected_full_features"])
    sample_rows_per_target = int(args.sample_rows or cfg["sample_policy"]["sample_rows_per_target_month"])
    sample_target_months = int(cfg["sample_policy"]["sample_target_months_per_view"])
    batch_size = int(args.batch_size or cfg["sample_policy"]["batch_size"])
    write_batches = bool(args.write_sample_batches or cfg["sample_policy"]["write_sample_batches"])
    if x_static.ndim != 2 or x_static.shape[1] != expected_static or len(static_names) != expected_static:
        errors.append(
            f"Static feature shape/name mismatch: shape={x_static.shape} names={len(static_names)} expected={expected_static}"
        )

    for view in plan_rows:
        if not view["view_found"]:
            errors.append(f"Missing view for {view['month_id']}/{view['region_id']}/{view['split']}")
            continue
        manifest_path = Path(str(view["view_manifest_path"]))
        if not manifest_path.exists():
            errors.append(f"Missing view manifest: {manifest_path}")
            continue
        manifest = read_json(manifest_path)
        row_index_path = Path(str(manifest["row_index_path"]))
        if not row_index_path.exists():
            errors.append(f"Missing row index: {row_index_path}")
            continue
        row_index = np.load(row_index_path, mmap_mode="r", allow_pickle=False)
        row_index_arr = np.asarray(row_index, dtype=np.uint32)
        sorted_unique = bool(row_index_arr.dtype == np.uint32 and np.all(row_index_arr[:-1] < row_index_arr[1:]))
        if not sorted_unique:
            errors.append(f"Row index is not sorted/unique: {row_index_path}")
        sample_index = choose_rows(row_index_arr, sample_rows_per_target)
        selected_months = choose_target_months(list(manifest["target_months"]), sample_target_months)
        sample_dir = ensure_dir(out / "samples" / str(view["month_id"]) / str(view["region_id"]) / str(view["split"]))
        for target_month in selected_months:
            paths = feature_manifest_for_month(parent, cfg, target_month)
            x_monthly_path = Path(paths["monthly_features"])
            y_path = Path(paths["labels"])
            names_path = Path(paths["monthly_feature_names"])
            missing = [str(p) for p in [x_monthly_path, y_path, names_path] if not p.exists()]
            if missing:
                errors.append(f"Missing input paths for {view['month_id']}/{view['region_id']}/{view['split']}/{target_month}: {missing}")
                continue
            x_monthly = np.load(x_monthly_path, mmap_mode="r", allow_pickle=False)
            y = np.load(y_path, mmap_mode="r", allow_pickle=False)
            monthly_names = read_json(names_path)
            if x_monthly.ndim != 2 or x_monthly.shape[1] != expected_monthly or len(monthly_names) != expected_monthly:
                errors.append(
                    f"Monthly feature shape/name mismatch for {target_month}: "
                    f"shape={x_monthly.shape} names={len(monthly_names)} expected={expected_monthly}"
                )
                continue
            if y.ndim != 1 or y.shape[0] != x_monthly.shape[0] or str(y.dtype) != cfg["loader_contract"]["y_dtype"]:
                errors.append(f"Label shape/dtype mismatch for {target_month}: shape={y.shape} dtype={y.dtype}")
                continue
            batch_summaries = []
            selected_batches = batch_slices(int(sample_index.size), batch_size)
            total_positive = 0
            finite_all = True
            shape_all = True
            for batch_no, (start, end) in enumerate(selected_batches):
                rows = sample_index[start:end]
                static_batch = np.asarray(x_static[rows], dtype=np.float32)
                monthly_batch = np.asarray(x_monthly[rows], dtype=np.float32)
                x_batch = np.concatenate([static_batch, monthly_batch], axis=1).astype(np.float32, copy=False)
                y_batch = np.asarray(y[rows], dtype=np.uint8)
                finite = bool(np.isfinite(x_batch).all())
                shape_ok = x_batch.ndim == 2 and x_batch.shape[1] == expected_full and y_batch.shape[0] == x_batch.shape[0]
                finite_all = finite_all and finite
                shape_all = shape_all and shape_ok
                positives = int(y_batch.sum())
                total_positive += positives
                if not finite:
                    errors.append(f"Non-finite features in batch {batch_no}: {manifest_path} target={target_month}")
                if not shape_ok:
                    errors.append(f"Batch shape mismatch in batch {batch_no}: x={x_batch.shape} y={y_batch.shape}")
                if write_batches and batch_no == 0:
                    x_out = sample_dir / f"x_sample_{target_month}_batch{batch_no:02d}_float32.npy"
                    y_out = sample_dir / f"y_sample_{target_month}_batch{batch_no:02d}_uint8.npy"
                    atomic_save_npy(x_out, x_batch)
                    atomic_save_npy(y_out, y_batch)
                batch_summaries.append(
                    {
                        "batch_no": batch_no,
                        "row_start": int(start),
                        "row_end": int(end),
                        "batch_rows": int(end - start),
                        "positive_count": positives,
                        "finite": finite,
                        "shape_ok": shape_ok,
                    }
                )
            sample_rows_out.append(
                {
                    "month_id": view["month_id"],
                    "region_id": view["region_id"],
                    "split": view["split"],
                    "target_month": target_month,
                    "view_manifest_path": str(manifest_path),
                    "sample_row_count": int(sample_index.size),
                    "batch_size": batch_size,
                    "batch_count": len(selected_batches),
                    "full_feature_count": expected_full,
                    "x_dtype": "float32",
                    "y_dtype": str(y.dtype),
                    "sample_positive_count": int(total_positive),
                    "finite_all": finite_all,
                    "shape_all": shape_all,
                    "test_reporting_only_no_selection": bool(view["split"] != "test_reporting_only" or cfg["splits"]["test_reporting_only"]["forbidden_use"]),
                    "batch_summaries_json": json.dumps(batch_summaries, sort_keys=True),
                }
            )
    return sample_rows_out, errors


def write_doc(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    lines = [
        "# Stage 6A Training Loader Contract",
        "",
        f"Generated at UTC: `{payload['created_at_utc']}`",
        f"Status: `{'PASS' if payload['ok'] else 'FAIL'}`",
        "",
        "## Purpose",
        "",
        "Stage 6A defines and smoke-tests the training loader. It reads Stage 5C",
        "model-view manifests and lazily assembles `shared static + monthly`",
        "features into 408-feature batches.",
        "",
        "It does not train models, select hyperparameters, select policies, or rebuild features.",
        "",
        "## Contract",
        "",
        "- Static features: `52`",
        "- Monthly features: `356`",
        "- Full model features: `408`",
        "- X dtype: `float32`",
        "- y dtype: `uint8`",
        "- Test split: reporting only",
        "",
        "## Outputs",
        "",
    ]
    for name, value in payload["outputs"].items():
        lines.append(f"- `{name}`: `{value}`")
    if payload["errors"]:
        lines.extend(["", "## Errors", ""])
        for error in payload["errors"]:
            lines.append(f"- {error}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    cfg = read_yaml(args.stage6a_config)
    out = ensure_dir(output_root(args, cfg))
    checks, errors = validate_prerequisites(args.parent_root, cfg)
    view_inventory = None
    inventory_path = args.parent_root / cfg["parent_store"]["model_view_inventory"]
    if inventory_path.exists():
        view_inventory = pd.read_csv(inventory_path)
    smoke_views = select_smoke_views(args, cfg)
    plan, plan_rows = build_plan(args, cfg, smoke_views, view_inventory)

    plan_path = out / "stage6a_loader_smoke_plan.json"
    plan_csv_path = out / "stage6a_loader_smoke_view_plan.csv"
    sample_checks_path = out / "stage6a_loader_sample_checks.csv"
    validation_path = out / "stage6a_validation_report.json"
    reproducibility_path = out / "stage6a_reproducibility_stamp.json"
    write_json(plan_path, plan)
    write_csv(
        plan_csv_path,
        plan_rows,
        [
            "month_id",
            "region_id",
            "split",
            "reason",
            "view_found",
            "view_manifest_path",
            "target_months",
            "row_count",
            "positive_count",
            "sample_rows_per_target_month",
            "batch_size",
            "execute_loader_smoke",
        ],
    )

    sample_rows: list[dict[str, Any]] = []
    if args.execute_loader_smoke and not errors:
        sample_rows, smoke_errors = execute_loader_smoke(args.parent_root, cfg, plan_rows, out, args)
        errors.extend(smoke_errors)
    else:
        checks.append(
            {
                "name": "plan_only_no_sample_arrays",
                "ok": True,
                "detail": "Stage 6A was run without --execute-loader-smoke; no parent feature rows were loaded.",
            }
        )

    write_csv(
        sample_checks_path,
        sample_rows,
        [
            "month_id",
            "region_id",
            "split",
            "target_month",
            "view_manifest_path",
            "sample_row_count",
            "batch_size",
            "batch_count",
            "full_feature_count",
            "x_dtype",
            "y_dtype",
            "sample_positive_count",
            "finite_all",
            "shape_all",
            "test_reporting_only_no_selection",
            "batch_summaries_json",
        ],
    )

    found_missing = [row for row in plan_rows if not row["view_found"]]
    if found_missing:
        errors.append(f"Missing selected Stage 5C views: {len(found_missing)}")
    checks.extend(
        [
            {"name": "selected_views_found", "ok": not found_missing, "detail": f"missing={len(found_missing)} selected={len(plan_rows)}"},
            {"name": "no_feature_rebuild", "ok": True, "detail": "Stage 6A reads Stage 5C/4C outputs only."},
            {"name": "no_model_training", "ok": True, "detail": "No model fitting commands are run."},
            {"name": "no_policy_selection", "ok": True, "detail": "No threshold or policy selection is performed."},
            {"name": "test_labels_reporting_only", "ok": True, "detail": "Test labels may be loaded only for loader QA/reporting; they are not used for selection."},
        ]
    )
    if args.execute_loader_smoke:
        checks.append(
            {
                "name": "loader_sample_checks_present",
                "ok": bool(sample_rows),
                "detail": f"sample_rows={len(sample_rows)}",
            }
        )
        if not sample_rows:
            errors.append("Loader smoke executed but no sample rows were written.")

    reproducibility = {
        "created_at_utc": iso_now(),
        "cwd": str(Path.cwd()),
        "project_root": str(PROJECT_ROOT),
        "git_commit": git_commit(),
        "python": sys.version,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "command": " ".join(sys.argv),
    }
    write_json(reproducibility_path, reproducibility)

    validation = {
        "ok": not errors,
        "created_at_utc": iso_now(),
        "execute_loader_smoke": bool(args.execute_loader_smoke),
        "checks": checks,
        "errors": errors,
        "summary": {
            "selected_view_count": len(plan_rows),
            "sample_check_rows": len(sample_rows),
            "feature_count": int(cfg["loader_contract"]["expected_full_features"]),
            "no_training": True,
            "no_policy_selection": True,
            "no_feature_rebuild": True,
        },
        "outputs": {
            "plan_json": str(plan_path),
            "view_plan_csv": str(plan_csv_path),
            "sample_checks_csv": str(sample_checks_path),
            "validation_report": str(validation_path),
            "reproducibility_stamp": str(reproducibility_path),
        },
    }
    write_json(validation_path, validation)

    doc_path = PROJECT_ROOT / cfg["output"]["docs_file"]
    if args.write_doc:
        write_doc(
            doc_path,
            {
                "created_at_utc": iso_now(),
                "ok": validation["ok"],
                "outputs": {**validation["outputs"], "doc": str(doc_path)},
                "errors": errors,
            },
        )

    if args.print_summary:
        print("Stage 6A Training Loader Smoke")
        print("------------------------------")
        print(f"Status: {'PASS' if validation['ok'] else 'FAIL'}")
        print(f"Mode: {'execute-loader-smoke' if args.execute_loader_smoke else 'plan-only'}")
        print(f"Parent root: {args.parent_root}")
        print(f"Output root: {out}")
        print(f"Selected views: {len(plan_rows)}")
        print(f"Sample check rows: {len(sample_rows)}")
        print(f"Feature count: {cfg['loader_contract']['expected_full_features']}")
        print(f"Validation: {validation_path}")
        if args.write_doc:
            print(f"Doc: {doc_path}")
        if errors:
            print("Errors:")
            for error in errors:
                print(f"  {error}")
    return 0 if validation["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

