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
        description="Stage 5B smoke materialization for a tiny set of model-ready month-region views."
    )
    parser.add_argument("--stage5b-config", type=Path, default=PROJECT_ROOT / "configs" / "stage5b_smoke_views.yaml")
    parser.add_argument(
        "--parent-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--months", nargs="+", default=None, help="Optional smoke month IDs overriding config.")
    parser.add_argument("--regions", nargs="+", default=None, help="Optional smoke region IDs overriding config.")
    parser.add_argument("--splits", nargs="+", default=None, help="Optional splits overriding config.")
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--no-sample-arrays", action="store_true")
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


def rel_template(root: Path, template: str, target_month: str) -> Path:
    return root / template.replace("YYYY-MM", target_month)


def output_root(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.output_root is not None:
        return args.output_root
    return args.parent_root / str(cfg["output"]["smoke_dir"])


def selected_smoke_pairs(args: argparse.Namespace, cfg: dict[str, Any]) -> list[tuple[str, str, str]]:
    configured = [
        (str(row["month_id"]).lower(), str(row["region_id"]).upper(), str(row.get("reason", "")))
        for row in cfg["smoke_views"]
    ]
    if args.months is None and args.regions is None:
        return configured
    months = {m.lower() for m in args.months} if args.months else {m for m, _, _ in configured}
    regions = {r.upper() for r in args.regions} if args.regions else {r for _, r, _ in configured}
    pairs = [(m, r, reason) for m, r, reason in configured if m in months and r in regions]
    if not pairs:
        raise ValueError(f"No configured smoke views match months={sorted(months)} regions={sorted(regions)}")
    return pairs


def selected_splits(args: argparse.Namespace, cfg: dict[str, Any]) -> list[str]:
    splits = [str(s) for s in (args.splits if args.splits else cfg["splits"])]
    valid = {"train", "calibration", "test_reporting_only"}
    bad = sorted(set(splits) - valid)
    if bad:
        raise ValueError(f"Unknown splits {bad}; expected {sorted(valid)}")
    return splits


def choose_sample_rows(row_index: np.ndarray, n: int) -> np.ndarray:
    if row_index.size <= n:
        return row_index.astype(np.uint32, copy=True)
    take = np.linspace(0, row_index.size - 1, n, dtype=np.int64)
    return row_index[take].astype(np.uint32, copy=False)


def choose_sample_target_months(target_months: list[str], n: int) -> list[str]:
    if len(target_months) <= n:
        return target_months
    if n <= 1:
        return [target_months[0]]
    idx = np.linspace(0, len(target_months) - 1, n, dtype=np.int64)
    return [target_months[int(i)] for i in idx]


def build_region_index(region_ids: np.ndarray, region_numeric_id: int) -> np.ndarray:
    return np.flatnonzero(region_ids == region_numeric_id).astype(np.uint32)


def summarize_sample_matrix(
    x_static: np.ndarray,
    x_monthly: np.ndarray,
    y: np.ndarray,
    sample_rows: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    static_sample = np.asarray(x_static[sample_rows], dtype=np.float32)
    monthly_sample = np.asarray(x_monthly[sample_rows], dtype=np.float32)
    merged = np.concatenate([static_sample, monthly_sample], axis=1).astype(np.float32, copy=False)
    labels = np.asarray(y[sample_rows], dtype=np.uint8)
    summary = {
        "sample_rows": int(sample_rows.size),
        "static_shape": list(static_sample.shape),
        "monthly_shape": list(monthly_sample.shape),
        "merged_shape": list(merged.shape),
        "label_shape": list(labels.shape),
        "merged_dtype": str(merged.dtype),
        "label_dtype": str(labels.dtype),
        "finite": bool(np.isfinite(merged).all()),
        "positive_count": int(labels.sum()),
        "feature_min": float(np.nanmin(merged)) if merged.size else None,
        "feature_max": float(np.nanmax(merged)) if merged.size else None,
    }
    expected = cfg["sample_checks"]
    summary["shape_ok"] = (
        static_sample.shape[1] == int(expected["expected_static_features"])
        and monthly_sample.shape[1] == int(expected["expected_monthly_features"])
        and merged.shape[1] == int(expected["expected_full_features"])
    )
    return merged, labels, summary


def write_doc(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    lines = [
        "# Stage 5B Smoke View Report",
        "",
        f"Generated at UTC: `{payload['created_at_utc']}`",
        f"Status: `{'PASS' if payload['ok'] else 'FAIL'}`",
        "",
        "## Purpose",
        "",
        "Stage 5B materializes a tiny set of row-index smoke views and verifies",
        "lazy loading of shared static features plus monthly features.",
        "",
        "It does not rebuild features, train models, select policies, or create full training matrices.",
        "",
        "## Summary",
        "",
        f"- Smoke view manifests: `{payload['summary']['view_manifest_count']}`",
        f"- Sample checks: `{payload['summary']['sample_check_count']}`",
        f"- Errors: `{len(payload['errors'])}`",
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
    cfg = read_yaml(args.stage5b_config)
    parent = args.parent_root
    out = output_root(args, cfg)
    ensure_dir(out)

    stage5a_validation_path = parent / cfg["stage5a"]["validation_report"]
    stage5a_view_plan_path = parent / cfg["stage5a"]["model_view_plan"]
    target_counts_path = parent / cfg["stage5a"]["target_month_region_counts"]
    errors: list[str] = []
    checks: list[dict[str, Any]] = []

    for name, path in [
        ("stage5a_validation_report", stage5a_validation_path),
        ("stage5a_model_view_plan", stage5a_view_plan_path),
        ("stage5a_target_month_region_counts", target_counts_path),
    ]:
        ok = path.exists()
        checks.append({"name": f"{name}_exists", "ok": ok, "detail": str(path)})
        if not ok:
            errors.append(f"Missing {name}: {path}")
    if not errors:
        stage5a_validation = read_json(stage5a_validation_path)
        if not stage5a_validation.get("ok"):
            errors.append("Stage 5A validation report is not ok.")
        checks.append({"name": "stage5a_validation_ok", "ok": not errors, "detail": str(stage5a_validation_path)})

    parent_cfg = cfg["parent_store"]
    static_path = parent / parent_cfg["static_features"]
    region_path = parent / parent_cfg["domain_region_ids"]
    for name, path in [("static_features", static_path), ("domain_region_ids", region_path)]:
        ok = path.exists()
        checks.append({"name": f"{name}_exists", "ok": ok, "detail": str(path)})
        if not ok:
            errors.append(f"Missing {name}: {path}")
    if errors:
        validation = {"ok": False, "checks": checks, "errors": errors}
        write_json(out / "stage5b_validation_report.json", validation)
        return 2

    view_plan = pd.read_csv(stage5a_view_plan_path)
    target_counts = pd.read_csv(target_counts_path)
    x_static = np.load(static_path, mmap_mode="r", allow_pickle=False)
    region_ids = np.load(region_path, mmap_mode="r", allow_pickle=False)
    smoke_pairs = selected_smoke_pairs(args, cfg)
    splits = selected_splits(args, cfg)
    sample_rows_n = int(args.sample_rows or cfg["sample_checks"]["sample_rows_per_view"])
    sample_month_n = int(cfg["sample_checks"]["sample_target_months_per_view"])
    write_sample_arrays = bool(cfg["sample_checks"]["write_sample_arrays"] and not args.no_sample_arrays)

    manifest_rows: list[dict[str, Any]] = []
    sample_rows_summary: list[dict[str, Any]] = []
    view_manifest_count = 0

    region_numeric_lookup = (
        target_counts[["region_id", "region_numeric_id"]]
        .drop_duplicates()
        .set_index("region_id")["region_numeric_id"]
        .astype(int)
        .to_dict()
    )

    for month_id, region_id, reason in smoke_pairs:
        if region_id not in region_numeric_lookup:
            errors.append(f"Cannot resolve numeric ID for {region_id}")
            continue
        region_numeric_id = int(region_numeric_lookup[region_id])
        row_index = build_region_index(region_ids, region_numeric_id)
        if row_index.size == 0:
            errors.append(f"No rows for {month_id}/{region_id}")
            continue
        row_index_ok = bool(
            row_index.dtype == np.uint32
            and np.all(row_index[:-1] < row_index[1:])
            and np.all(np.asarray(region_ids[row_index], dtype=np.uint8) == region_numeric_id)
        )
        if not row_index_ok:
            errors.append(f"Row index failed validation for {month_id}/{region_id}")
        for split in splits:
            match = view_plan[
                (view_plan["month_id"] == month_id)
                & (view_plan["region_id"] == region_id)
                & (view_plan["split"] == split)
            ]
            if len(match) != 1:
                errors.append(f"Expected one Stage 5A view row for {month_id}/{region_id}/{split}, got {len(match)}")
                continue
            view_row = match.iloc[0].to_dict()
            target_months = str(view_row["target_months"]).split()
            view_dir = ensure_dir(out / "views" / month_id / region_id / split)
            row_index_path = view_dir / "row_index_uint32.npy"
            atomic_save_npy(row_index_path, row_index)

            observed_positive_total = 0
            target_positive_rows: list[dict[str, Any]] = []
            for target_month in target_months:
                y_path = rel_template(parent, parent_cfg["labels_template"], target_month)
                y = np.load(y_path, mmap_mode="r", allow_pickle=False)
                observed = int(np.count_nonzero(np.asarray(y[row_index], dtype=np.uint8)))
                expected_rows = target_counts[
                    (target_counts["target_month"] == target_month)
                    & (target_counts["month_id"] == month_id)
                    & (target_counts["region_id"] == region_id)
                ]
                expected = int(expected_rows.iloc[0]["positive_count"]) if len(expected_rows) == 1 else None
                if expected is None or observed != expected:
                    errors.append(
                        f"Positive count mismatch for {month_id}/{region_id}/{split}/{target_month}: "
                        f"observed={observed} expected={expected}"
                    )
                observed_positive_total += observed
                target_positive_rows.append(
                    {
                        "target_month": target_month,
                        "observed_positive_count": observed,
                        "expected_positive_count": expected,
                    }
                )

            expected_total = int(view_row["positive_count"])
            if observed_positive_total != expected_total:
                errors.append(
                    f"Split positive count mismatch for {month_id}/{region_id}/{split}: "
                    f"observed={observed_positive_total} expected={expected_total}"
                )

            sample_index = choose_sample_rows(row_index, sample_rows_n)
            sample_index_path = view_dir / "sample_row_index_uint32.npy"
            atomic_save_npy(sample_index_path, sample_index)
            sample_months = choose_sample_target_months(target_months, sample_month_n)
            sample_summaries = []
            for sample_month in sample_months:
                x_monthly_path = rel_template(parent, parent_cfg["monthly_features_template"], sample_month)
                y_path = rel_template(parent, parent_cfg["labels_template"], sample_month)
                x_monthly = np.load(x_monthly_path, mmap_mode="r", allow_pickle=False)
                y = np.load(y_path, mmap_mode="r", allow_pickle=False)
                merged, labels, summary = summarize_sample_matrix(x_static, x_monthly, y, sample_index, cfg)
                summary.update(
                    {
                        "month_id": month_id,
                        "region_id": region_id,
                        "split": split,
                        "target_month": sample_month,
                    }
                )
                if not summary["shape_ok"]:
                    errors.append(f"Sample shape check failed for {month_id}/{region_id}/{split}/{sample_month}")
                if cfg["sample_checks"]["require_finite_features"] and not summary["finite"]:
                    errors.append(f"Non-finite sample features for {month_id}/{region_id}/{split}/{sample_month}")
                if write_sample_arrays:
                    x_sample_path = view_dir / f"sample_x_full_{sample_month}_float32.npy"
                    y_sample_path = view_dir / f"sample_y_{sample_month}_uint8.npy"
                    atomic_save_npy(x_sample_path, merged)
                    atomic_save_npy(y_sample_path, labels)
                    summary["sample_x_path"] = str(x_sample_path)
                    summary["sample_y_path"] = str(y_sample_path)
                sample_summaries.append(summary)
                sample_rows_summary.append(summary)

            manifest = {
                "created_at_utc": iso_now(),
                "stage": "stage5b_smoke_views",
                "month_id": month_id,
                "region_id": region_id,
                "region_numeric_id": region_numeric_id,
                "split": split,
                "reason": reason,
                "target_months": target_months,
                "row_index_path": str(row_index_path),
                "row_count": int(row_index.size),
                "row_index_dtype": str(row_index.dtype),
                "row_index_sorted_unique": row_index_ok,
                "sample_row_index_path": str(sample_index_path),
                "sample_row_count": int(sample_index.size),
                "positive_count_observed": int(observed_positive_total),
                "positive_count_expected": expected_total,
                "target_positive_counts": target_positive_rows,
                "sample_checks": sample_summaries,
                "feature_assembly": {
                    "static_features": str(static_path),
                    "monthly_features_template": str(parent / parent_cfg["monthly_features_template"]),
                    "labels_template": str(parent / parent_cfg["labels_template"]),
                    "assembly_order": ["shared_static_features", "monthly_features"],
                },
                "no_heavy_arrays_written": True,
                "no_model_training": True,
            }
            manifest_path = view_dir / "view_manifest.json"
            write_json(manifest_path, manifest)
            view_manifest_count += 1
            manifest_rows.append(
                {
                    "month_id": month_id,
                    "region_id": region_id,
                    "split": split,
                    "target_month_count": len(target_months),
                    "row_count": int(row_index.size),
                    "sample_row_count": int(sample_index.size),
                    "positive_count_observed": int(observed_positive_total),
                    "positive_count_expected": expected_total,
                    "row_index_path": str(row_index_path),
                    "sample_row_index_path": str(sample_index_path),
                    "manifest_path": str(manifest_path),
                }
            )

    manifest_csv = out / "stage5b_smoke_view_inventory.csv"
    sample_csv = out / "stage5b_sample_feature_checks.csv"
    validation_path = out / "stage5b_validation_report.json"
    reproducibility_path = out / "stage5b_reproducibility_stamp.json"
    write_csv(
        manifest_csv,
        manifest_rows,
        [
            "month_id",
            "region_id",
            "split",
            "target_month_count",
            "row_count",
            "sample_row_count",
            "positive_count_observed",
            "positive_count_expected",
            "row_index_path",
            "sample_row_index_path",
            "manifest_path",
        ],
    )
    write_csv(
        sample_csv,
        sample_rows_summary,
        [
            "month_id",
            "region_id",
            "split",
            "target_month",
            "sample_rows",
            "static_shape",
            "monthly_shape",
            "merged_shape",
            "label_shape",
            "merged_dtype",
            "label_dtype",
            "finite",
            "positive_count",
            "feature_min",
            "feature_max",
            "shape_ok",
            "sample_x_path",
            "sample_y_path",
        ],
    )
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
    checks.append({"name": "smoke_view_manifest_count", "ok": view_manifest_count > 0, "detail": str(view_manifest_count)})
    checks.append({"name": "sample_checks_written", "ok": len(sample_rows_summary) > 0, "detail": str(len(sample_rows_summary))})
    checks.append({"name": "no_feature_rebuild", "ok": True, "detail": "Stage 5B reads Stage 4C parent arrays only."})
    checks.append({"name": "no_model_training", "ok": True, "detail": "No model fitting commands are run."})
    validation = {
        "ok": not errors,
        "created_at_utc": iso_now(),
        "checks": checks,
        "errors": errors,
        "summary": {
            "smoke_pairs": [{"month_id": m, "region_id": r, "reason": reason} for m, r, reason in smoke_pairs],
            "splits": splits,
            "view_manifest_count": view_manifest_count,
            "sample_check_count": len(sample_rows_summary),
            "write_sample_arrays": write_sample_arrays,
        },
        "outputs": {
            "smoke_view_inventory": str(manifest_csv),
            "sample_feature_checks": str(sample_csv),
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
                "summary": validation["summary"],
                "outputs": {**validation["outputs"], "doc": str(doc_path)},
                "errors": errors,
            },
        )

    if args.print_summary:
        print("Stage 5B Smoke Views")
        print("--------------------")
        print(f"Status: {'PASS' if validation['ok'] else 'FAIL'}")
        print(f"Parent root: {parent}")
        print(f"Output root: {out}")
        print(f"Smoke views: {view_manifest_count}")
        print(f"Sample checks: {len(sample_rows_summary)}")
        print(f"Sample arrays written: {write_sample_arrays}")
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

