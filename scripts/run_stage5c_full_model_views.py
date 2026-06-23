#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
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
        description="Stage 5C full lightweight month-region-split model-view materializer."
    )
    parser.add_argument("--stage5c-config", type=Path, default=PROJECT_ROOT / "configs" / "stage5c_full_model_views.yaml")
    parser.add_argument(
        "--parent-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-symlink", action="store_true", help="Copy shared row-index files into each view instead of symlinking.")
    parser.add_argument("--skip-parent-label-validation", action="store_true")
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


def reset_file(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        raise IsADirectoryError(f"Refusing to overwrite directory: {path}")


def link_or_copy(src: Path, dst: Path, prefer_symlink: bool) -> str:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        reset_file(dst)
    if prefer_symlink:
        try:
            rel_src = os.path.relpath(src, dst.parent)
            dst.symlink_to(rel_src)
            return "symlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def build_region_index(region_ids: np.ndarray, region_numeric_id: int) -> np.ndarray:
    return np.flatnonzero(region_ids == region_numeric_id).astype(np.uint32)


def validate_prerequisites(parent: Path, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    for label, rel in [
        ("stage5a_validation", cfg["stage5a"]["validation_report"]),
        ("stage5a_view_plan", cfg["stage5a"]["model_view_plan"]),
        ("stage5a_target_counts", cfg["stage5a"]["target_month_region_counts"]),
        ("stage5b_validation", cfg["stage5b"]["validation_report"]),
        ("static_features", cfg["parent_store"]["static_features"]),
        ("domain_region_ids", cfg["parent_store"]["domain_region_ids"]),
        ("static_feature_names", cfg["parent_store"]["static_feature_names"]),
    ]:
        path = parent / rel
        ok = path.exists()
        checks.append({"name": f"{label}_exists", "ok": ok, "detail": str(path)})
        if not ok:
            errors.append(f"Missing {label}: {path}")
    for label, rel in [
        ("stage5a_validation_ok", cfg["stage5a"]["validation_report"]),
        ("stage5b_validation_ok", cfg["stage5b"]["validation_report"]),
    ]:
        path = parent / rel
        if path.exists():
            payload = read_json(path)
            ok = bool(payload.get("ok"))
            checks.append({"name": label, "ok": ok, "detail": str(path)})
            if not ok:
                errors.append(f"{label} is false: {path}")
    return checks, errors


def parent_positive_counts(
    parent: Path,
    cfg: dict[str, Any],
    target_counts: pd.DataFrame,
    region_indexes: dict[str, np.ndarray],
) -> dict[tuple[str, str], int]:
    labels_template = cfg["parent_store"]["labels_template"]
    out: dict[tuple[str, str], int] = {}
    for target_month, month_rows in target_counts.groupby("target_month", sort=True):
        y = np.load(rel_template(parent, labels_template, str(target_month)), mmap_mode="r", allow_pickle=False)
        for _, row in month_rows.iterrows():
            region_id = str(row["region_id"])
            idx = region_indexes[region_id]
            out[(str(target_month), region_id)] = int(np.count_nonzero(np.asarray(y[idx], dtype=np.uint8)))
    return out


def write_doc(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    lines = [
        "# Stage 5C Full Model Views Report",
        "",
        f"Generated at UTC: `{payload['created_at_utc']}`",
        f"Status: `{'PASS' if payload['ok'] else 'FAIL'}`",
        "",
        "## Purpose",
        "",
        "Stage 5C materializes the full lightweight model-view index tree for all",
        "12 months, 7 regions, and 3 splits. It writes shared region row indexes",
        "and per-view manifests only.",
        "",
        "It does not rebuild parent features, copy feature matrices, train models,",
        "select policies, or use test labels for selection.",
        "",
        "## Summary",
        "",
        f"- Shared region indexes: `{payload['summary']['shared_region_index_count']}`",
        f"- View manifests: `{payload['summary']['view_manifest_count']}`",
        f"- Expected view manifests: `{payload['summary']['expected_view_count']}`",
        f"- Link mode counts: `{payload['summary']['link_mode_counts']}`",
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
    cfg = read_yaml(args.stage5c_config)
    parent = args.parent_root
    view_root = parent / cfg["output"]["view_root"]
    shared_root = parent / cfg["output"]["shared_region_index_root"]
    audit_root = ensure_dir(parent / cfg["output"]["audit_dir"])

    checks, errors = validate_prerequisites(parent, cfg)
    if errors:
        validation = {"ok": False, "created_at_utc": iso_now(), "checks": checks, "errors": errors}
        write_json(audit_root / "stage5c_validation_report.json", validation)
        return 2

    view_plan = pd.read_csv(parent / cfg["stage5a"]["model_view_plan"])
    target_counts = pd.read_csv(parent / cfg["stage5a"]["target_month_region_counts"])
    region_ids = np.load(parent / cfg["parent_store"]["domain_region_ids"], mmap_mode="r", allow_pickle=False)
    region_numeric_lookup = (
        target_counts[["region_id", "region_numeric_id"]]
        .drop_duplicates()
        .set_index("region_id")["region_numeric_id"]
        .astype(int)
        .to_dict()
    )
    region_name_lookup = (
        target_counts[["region_id", "region_name"]].drop_duplicates().set_index("region_id")["region_name"].to_dict()
    )
    expected = cfg["view_contract"]
    prefer_symlink = bool(expected["prefer_symlink_per_view"] and not args.no_symlink)

    expected_views = int(expected["expected_view_count"])
    expected_months = set(expected["months"])
    expected_regions = set(expected["regions"])
    expected_splits = set(expected["splits"])
    observed_months = set(view_plan["month_id"].astype(str))
    observed_regions = set(view_plan["region_id"].astype(str))
    observed_splits = set(view_plan["split"].astype(str))
    coverage_checks = [
        ("view_count_matches", len(view_plan) == expected_views, f"observed={len(view_plan)} expected={expected_views}"),
        ("month_coverage_matches", observed_months == expected_months, f"observed={sorted(observed_months)} expected={sorted(expected_months)}"),
        ("region_coverage_matches", observed_regions == expected_regions, f"observed={sorted(observed_regions)} expected={sorted(expected_regions)}"),
        ("split_coverage_matches", observed_splits == expected_splits, f"observed={sorted(observed_splits)} expected={sorted(expected_splits)}"),
    ]
    for name, ok, detail in coverage_checks:
        checks.append({"name": name, "ok": ok, "detail": detail})
        if not ok:
            errors.append(f"{name} failed: {detail}")

    region_indexes: dict[str, np.ndarray] = {}
    region_inventory: list[dict[str, Any]] = []
    ensure_dir(shared_root)
    if not errors:
        for region_id in sorted(region_numeric_lookup, key=lambda r: int(str(r).replace("R", ""))):
            numeric_id = int(region_numeric_lookup[region_id])
            row_index = build_region_index(region_ids, numeric_id)
            sorted_unique = bool(row_index.dtype == np.uint32 and np.all(row_index[:-1] < row_index[1:]))
            inside_region = bool(np.all(np.asarray(region_ids[row_index], dtype=np.uint8) == numeric_id))
            if not sorted_unique:
                errors.append(f"Shared row index is not sorted/unique for {region_id}")
            if not inside_region:
                errors.append(f"Shared row index includes rows outside {region_id}")
            region_indexes[region_id] = row_index
            region_dir = ensure_dir(shared_root / region_id)
            row_index_path = region_dir / expected["shared_index_name"]
            if args.force or not row_index_path.exists():
                atomic_save_npy(row_index_path, row_index)
            manifest = {
                "created_at_utc": iso_now(),
                "stage": "stage5c_full_model_views",
                "region_id": region_id,
                "region_numeric_id": numeric_id,
                "region_name": str(region_name_lookup.get(region_id, "")),
                "row_index_path": str(row_index_path),
                "row_count": int(row_index.size),
                "dtype": str(row_index.dtype),
                "sorted_unique": sorted_unique,
                "inside_region": inside_region,
                "source_region_id_path": str(parent / cfg["parent_store"]["domain_region_ids"]),
            }
            manifest_path = region_dir / expected["metadata_name"]
            write_json(manifest_path, manifest)
            region_inventory.append(
                {
                    "region_id": region_id,
                    "region_numeric_id": numeric_id,
                    "region_name": str(region_name_lookup.get(region_id, "")),
                    "row_count": int(row_index.size),
                    "row_index_path": str(row_index_path),
                    "manifest_path": str(manifest_path),
                    "sorted_unique": sorted_unique,
                    "inside_region": inside_region,
                }
            )

    positive_lookup: dict[tuple[str, str], int] = {}
    if not errors and not args.skip_parent_label_validation:
        positive_lookup = parent_positive_counts(parent, cfg, target_counts, region_indexes)

    view_inventory: list[dict[str, Any]] = []
    split_summary: list[dict[str, Any]] = []
    link_mode_counts: dict[str, int] = {}
    view_manifest_count = 0
    if not errors:
        static_path = parent / cfg["parent_store"]["static_features"]
        static_names_path = parent / cfg["parent_store"]["static_feature_names"]
        monthly_template = str(parent / cfg["parent_store"]["monthly_features_template"])
        monthly_names_template = str(parent / cfg["parent_store"]["monthly_feature_names_template"])
        labels_template = str(parent / cfg["parent_store"]["labels_template"])
        for _, row in view_plan.iterrows():
            month_id = str(row["month_id"])
            region_id = str(row["region_id"])
            split = str(row["split"])
            target_months = str(row["target_months"]).split()
            view_dir = ensure_dir(view_root / month_id / region_id / split)
            shared_index_path = shared_root / region_id / expected["shared_index_name"]
            view_index_path = view_dir / expected["symlink_name"]
            link_mode = link_or_copy(shared_index_path, view_index_path, prefer_symlink=prefer_symlink)
            link_mode_counts[link_mode] = link_mode_counts.get(link_mode, 0) + 1
            row_index = region_indexes[region_id]
            expected_positive_total = int(row["positive_count"])
            observed_positive_total = 0
            target_positive_counts = []
            for target_month in target_months:
                expected_rows = target_counts[
                    (target_counts["target_month"] == target_month)
                    & (target_counts["month_id"] == month_id)
                    & (target_counts["region_id"] == region_id)
                ]
                expected_positive = int(expected_rows.iloc[0]["positive_count"]) if len(expected_rows) == 1 else None
                if positive_lookup:
                    observed_positive = int(positive_lookup[(target_month, region_id)])
                else:
                    observed_positive = expected_positive if expected_positive is not None else -1
                if expected_positive is None or observed_positive != expected_positive:
                    errors.append(
                        f"Positive mismatch for {month_id}/{region_id}/{split}/{target_month}: "
                        f"observed={observed_positive} expected={expected_positive}"
                    )
                observed_positive_total += int(observed_positive)
                target_positive_counts.append(
                    {
                        "target_month": target_month,
                        "observed_positive_count": int(observed_positive),
                        "expected_positive_count": expected_positive,
                    }
                )
            if observed_positive_total != expected_positive_total:
                errors.append(
                    f"Split positive mismatch for {month_id}/{region_id}/{split}: "
                    f"observed={observed_positive_total} expected={expected_positive_total}"
                )
            manifest = {
                "created_at_utc": iso_now(),
                "stage": "stage5c_full_model_views",
                "month_id": month_id,
                "region_id": region_id,
                "split": split,
                "target_months": target_months,
                "target_month_count": int(row["target_month_count"]),
                "region_numeric_id": int(region_numeric_lookup[region_id]),
                "region_name": str(region_name_lookup.get(region_id, "")),
                "row_count": int(row_index.size),
                "row_index_path": str(view_index_path),
                "shared_row_index_path": str(shared_index_path),
                "row_index_link_mode": link_mode,
                "positive_count_observed": int(observed_positive_total),
                "positive_count_expected": expected_positive_total,
                "positive_rate": float(row["positive_rate"]),
                "target_positive_counts": target_positive_counts,
                "feature_assembly": {
                    "assembly_order": ["shared_static_features", "monthly_features"],
                    "static_features": str(static_path),
                    "static_feature_names": str(static_names_path),
                    "monthly_features_template": monthly_template,
                    "monthly_feature_names_template": monthly_names_template,
                    "labels_template": labels_template,
                    "feature_count": 408,
                    "static_feature_count": 52,
                    "monthly_feature_count": 356,
                },
                "selection_rules": {
                    "train_split": "model fitting only",
                    "calibration_split": "model/policy selection allowed",
                    "test_reporting_only": "reporting only; forbidden for model/policy/threshold selection",
                },
                "no_feature_matrix_copy": True,
                "no_model_training": True,
            }
            manifest_path = view_dir / expected["manifest_name"]
            write_json(manifest_path, manifest)
            view_manifest_count += 1
            view_inventory.append(
                {
                    "month_id": month_id,
                    "region_id": region_id,
                    "split": split,
                    "target_month_count": int(row["target_month_count"]),
                    "row_count": int(row_index.size),
                    "positive_count_observed": int(observed_positive_total),
                    "positive_count_expected": expected_positive_total,
                    "positive_rate": float(row["positive_rate"]),
                    "row_index_path": str(view_index_path),
                    "shared_row_index_path": str(shared_index_path),
                    "row_index_link_mode": link_mode,
                    "manifest_path": str(manifest_path),
                }
            )

    if view_inventory:
        inv_df = pd.DataFrame(view_inventory)
        for (month_id, split), group in inv_df.groupby(["month_id", "split"], sort=True):
            split_summary.append(
                {
                    "month_id": month_id,
                    "split": split,
                    "view_count": int(len(group)),
                    "total_rows_if_materialized": int(group["row_count"].sum() * group["target_month_count"].iloc[0]),
                    "positive_count": int(group["positive_count_observed"].sum()),
                }
            )

    inventory_path = audit_root / "stage5c_model_view_inventory.csv"
    region_inventory_path = audit_root / "stage5c_shared_region_index_inventory.csv"
    split_summary_path = audit_root / "stage5c_split_summary.csv"
    validation_path = audit_root / "stage5c_validation_report.json"
    reproducibility_path = audit_root / "stage5c_reproducibility_stamp.json"

    write_csv(
        region_inventory_path,
        region_inventory,
        ["region_id", "region_numeric_id", "region_name", "row_count", "row_index_path", "manifest_path", "sorted_unique", "inside_region"],
    )
    write_csv(
        inventory_path,
        view_inventory,
        [
            "month_id",
            "region_id",
            "split",
            "target_month_count",
            "row_count",
            "positive_count_observed",
            "positive_count_expected",
            "positive_rate",
            "row_index_path",
            "shared_row_index_path",
            "row_index_link_mode",
            "manifest_path",
        ],
    )
    write_csv(split_summary_path, split_summary, ["month_id", "split", "view_count", "total_rows_if_materialized", "positive_count"])

    checks.extend(
        [
            {
                "name": "shared_region_index_count",
                "ok": len(region_inventory) == int(expected["expected_region_count"]),
                "detail": f"observed={len(region_inventory)} expected={expected['expected_region_count']}",
            },
            {
                "name": "view_manifest_count",
                "ok": view_manifest_count == expected_views,
                "detail": f"observed={view_manifest_count} expected={expected_views}",
            },
            {
                "name": "positive_counts_match_stage5a",
                "ok": not any("Positive mismatch" in e or "Split positive mismatch" in e for e in errors),
                "detail": "Compared parent labels against Stage 5A counts." if not args.skip_parent_label_validation else "Skipped by flag.",
            },
            {
                "name": "no_feature_matrix_copy",
                "ok": True,
                "detail": "Stage 5C wrote row indexes and manifests only.",
            },
            {
                "name": "no_model_training",
                "ok": True,
                "detail": "No model fitting commands are run.",
            },
        ]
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

    validation = {
        "ok": not errors,
        "created_at_utc": iso_now(),
        "checks": checks,
        "errors": errors,
        "summary": {
            "shared_region_index_count": len(region_inventory),
            "view_manifest_count": view_manifest_count,
            "expected_view_count": expected_views,
            "link_mode_counts": link_mode_counts,
            "view_root": str(view_root),
            "audit_root": str(audit_root),
            "parent_label_validation": not args.skip_parent_label_validation,
        },
        "outputs": {
            "view_inventory": str(inventory_path),
            "shared_region_index_inventory": str(region_inventory_path),
            "split_summary": str(split_summary_path),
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
        print("Stage 5C Full Model Views")
        print("-------------------------")
        print(f"Status: {'PASS' if validation['ok'] else 'FAIL'}")
        print(f"Parent root: {parent}")
        print(f"View root: {view_root}")
        print(f"Shared region indexes: {len(region_inventory)}")
        print(f"View manifests: {view_manifest_count} / {expected_views}")
        print(f"Link mode counts: {link_mode_counts}")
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

