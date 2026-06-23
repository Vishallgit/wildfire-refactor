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

from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir  # noqa: E402


MONTH_NUMBER_TO_ID = {
    1: "jan",
    2: "feb",
    3: "mar",
    4: "apr",
    5: "may",
    6: "jun",
    7: "jul",
    8: "aug",
    9: "sep",
    10: "oct",
    11: "nov",
    12: "dec",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 5A model-view planner. Writes lightweight month-region view "
            "contracts and counts from the Stage 4C parent feature store."
        )
    )
    parser.add_argument("--config-dir", type=Path, default=PROJECT_ROOT / "configs")
    parser.add_argument("--stage5a-config", type=Path, default=PROJECT_ROOT / "configs" / "stage5a_model_view_plan.yaml")
    parser.add_argument(
        "--parent-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--months", nargs="+", default=None, help="Optional month IDs to plan, e.g. aug sep oct.")
    parser.add_argument("--regions", nargs="+", default=None, help="Optional region IDs to plan, e.g. R1 R2.")
    parser.add_argument("--skip-positive-counts", action="store_true", help="Only validate paths/shapes; do not sum labels.")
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


def month_range(start: str, end: str) -> list[str]:
    start_year, start_month = [int(x) for x in start.split("-")]
    end_year, end_month = [int(x) for x in end.split("-")]
    out: list[str] = []
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        out.append(f"{year:04d}-{month:02d}")
        month += 1
        if month == 13:
            year += 1
            month = 1
    return out


def split_for_month(target_month: str, stage5a: dict[str, Any]) -> str:
    cal = stage5a["calendar"]
    if cal["train_target_months"][0] <= target_month <= cal["train_target_months"][1]:
        return "train"
    if cal["calibration_target_months"][0] <= target_month <= cal["calibration_target_months"][1]:
        return "calibration"
    if cal["test_target_months_reporting_only"][0] <= target_month <= cal["test_target_months_reporting_only"][1]:
        return "test_reporting_only"
    return "outside_contract"


def month_id_for_target_month(target_month: str) -> str:
    return MONTH_NUMBER_TO_ID[int(target_month.split("-")[1])]


def rel_template(root: Path, template: str, target_month: str) -> Path:
    return root / template.replace("YYYY-MM", target_month)


def output_root(args: argparse.Namespace, stage5a: dict[str, Any]) -> Path:
    if args.output_root is not None:
        return args.output_root
    return args.parent_root / str(stage5a["output"]["plan_dir"])


def selected_month_ids(args: argparse.Namespace, stage5a: dict[str, Any]) -> list[str]:
    available = [str(m).lower() for m in stage5a["calendar"]["month_order"]]
    if args.months:
        requested = [str(m).lower() for m in args.months]
    else:
        requested = available
    bad = sorted(set(requested) - set(available))
    if bad:
        raise ValueError(f"Unknown months {bad}; expected one of {available}")
    return [m for m in available if m in set(requested)]


def selected_regions(args: argparse.Namespace, stage5a: dict[str, Any], region_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    available = []
    for key in stage5a["regions"]["region_order"]:
        region = dict(region_cfg["regions"][key])
        region["region_key"] = key
        region["id"] = int(region["id"])
        available.append(region)
    if args.regions:
        requested = {str(r).upper() for r in args.regions}
        bad = sorted(requested - {r["region_key"] for r in available})
        if bad:
            raise ValueError(f"Unknown regions {bad}; expected {[r['region_key'] for r in available]}")
        return [r for r in available if r["region_key"] in requested]
    return available


def npy_header(path: Path) -> dict[str, Any]:
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    return {
        "path": str(path),
        "exists": True,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "nbytes": int(arr.nbytes),
    }


def expected_target_months(stage5a: dict[str, Any]) -> list[str]:
    return month_range(stage5a["calendar"]["target_months"][0], stage5a["calendar"]["target_months"][1])


def validate_parent_store(args: argparse.Namespace, stage5a: dict[str, Any], target_months: list[str]) -> tuple[dict[str, Any], list[str]]:
    root = args.parent_root
    parent_cfg = stage5a["parent_store"]
    errors: list[str] = []
    checks: list[dict[str, Any]] = []

    execute_result_path = root / parent_cfg["stage4c_execute_result"]
    if not execute_result_path.exists():
        errors.append(f"Missing Stage 4C execute result: {execute_result_path}")
        stage4c = {}
    else:
        stage4c = read_json(execute_result_path)
    checks.append(
        {
            "name": "stage4c_execute_result_ok",
            "ok": bool(stage4c.get("ok") and stage4c.get("validation", {}).get("ok")),
            "detail": str(execute_result_path),
        }
    )
    if not checks[-1]["ok"]:
        errors.append("Stage 4C result is missing or not ok.")

    static_path = root / parent_cfg["static_features"]
    static_names_path = root / parent_cfg["static_feature_names"]
    region_path = root / parent_cfg["domain_region_ids"]
    for name, path in [
        ("static_features", static_path),
        ("static_feature_names", static_names_path),
        ("domain_region_ids", region_path),
    ]:
        checks.append({"name": f"{name}_exists", "ok": path.exists(), "detail": str(path)})
        if not path.exists():
            errors.append(f"Missing {name}: {path}")

    if errors:
        return {"ok": False, "checks": checks, "errors": errors}, errors

    static_header = npy_header(static_path)
    region_header = npy_header(region_path)
    static_names = read_json(static_names_path)
    expected_static = int(stage5a["validation_rules"]["require_feature_counts_match_stage4c"]["static_features"])
    checks.append(
        {
            "name": "static_feature_count_matches",
            "ok": int(static_header["shape"][1]) == expected_static and len(static_names) == expected_static,
            "detail": f"shape={static_header['shape']} names={len(static_names)} expected={expected_static}",
        }
    )
    checks.append(
        {
            "name": "region_rows_match_static_rows",
            "ok": int(region_header["shape"][0]) == int(static_header["shape"][0]),
            "detail": f"region_shape={region_header['shape']} static_shape={static_header['shape']}",
        }
    )
    if not checks[-2]["ok"]:
        errors.append("Static feature count mismatch.")
    if not checks[-1]["ok"]:
        errors.append("Domain region row count does not match static row count.")

    monthly_missing: list[str] = []
    label_missing: list[str] = []
    monthly_shape_errors: list[str] = []
    label_shape_errors: list[str] = []
    expected_monthly = int(stage5a["validation_rules"]["require_feature_counts_match_stage4c"]["monthly_features"])
    domain_rows = int(static_header["shape"][0])
    first_monthly_names: list[str] | None = None
    for target_month in target_months:
        x_path = rel_template(root, parent_cfg["monthly_features_template"], target_month)
        y_path = rel_template(root, parent_cfg["labels_template"], target_month)
        names_path = rel_template(root, parent_cfg["monthly_feature_names_template"], target_month)
        if not x_path.exists():
            monthly_missing.append(target_month)
        else:
            header = npy_header(x_path)
            if header["shape"] != [domain_rows, expected_monthly] or header["dtype"] != "float32":
                monthly_shape_errors.append(f"{target_month}: shape={header['shape']} dtype={header['dtype']}")
        if not y_path.exists():
            label_missing.append(target_month)
        else:
            header = npy_header(y_path)
            if header["shape"] != [domain_rows] or header["dtype"] != "uint8":
                label_shape_errors.append(f"{target_month}: shape={header['shape']} dtype={header['dtype']}")
        if first_monthly_names is None and names_path.exists():
            first_monthly_names = read_json(names_path)
    checks.extend(
        [
            {"name": "all_monthly_feature_files_exist", "ok": not monthly_missing, "detail": f"missing={monthly_missing[:10]} count={len(monthly_missing)}"},
            {"name": "all_label_files_exist", "ok": not label_missing, "detail": f"missing={label_missing[:10]} count={len(label_missing)}"},
            {"name": "monthly_feature_shapes_match", "ok": not monthly_shape_errors, "detail": f"errors={monthly_shape_errors[:5]} count={len(monthly_shape_errors)}"},
            {"name": "label_shapes_match", "ok": not label_shape_errors, "detail": f"errors={label_shape_errors[:5]} count={len(label_shape_errors)}"},
        ]
    )
    if monthly_missing:
        errors.append(f"Missing monthly feature files: {len(monthly_missing)}")
    if label_missing:
        errors.append(f"Missing label files: {len(label_missing)}")
    if monthly_shape_errors:
        errors.append(f"Monthly feature shape/dtype errors: {len(monthly_shape_errors)}")
    if label_shape_errors:
        errors.append(f"Label shape/dtype errors: {len(label_shape_errors)}")

    if first_monthly_names is not None:
        checks.append(
            {
                "name": "monthly_feature_name_count_matches",
                "ok": len(first_monthly_names) == expected_monthly,
                "detail": f"names={len(first_monthly_names)} expected={expected_monthly}",
            }
        )
        if not checks[-1]["ok"]:
            errors.append("Monthly feature name count mismatch.")

    validation = {
        "ok": not errors,
        "checks": checks,
        "errors": errors,
        "static_header": static_header,
        "region_header": region_header,
        "stage4c_execute_result": str(execute_result_path),
    }
    return validation, errors


def region_row_counts(region_ids: np.ndarray, regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    unique_ids = set(int(x) for x in np.unique(region_ids))
    for region in regions:
        rid = int(region["id"])
        count = int(np.count_nonzero(region_ids == rid))
        rows.append(
            {
                "region_id": region["region_key"],
                "region_numeric_id": rid,
                "region_name": region["name"],
                "row_count": count,
                "nonempty": count > 0,
            }
        )
    rows.append(
        {
            "region_id": "outside_valid_regions",
            "region_numeric_id": -1,
            "region_name": "outside_valid_regions",
            "row_count": int(np.count_nonzero(~np.isin(region_ids, [r["id"] for r in regions]))),
            "nonempty": False,
        }
    )
    rows.append(
        {
            "region_id": "unique_region_ids_seen",
            "region_numeric_id": -1,
            "region_name": ",".join(str(x) for x in sorted(unique_ids)),
            "row_count": len(unique_ids),
            "nonempty": True,
        }
    )
    return rows


def build_target_month_region_counts(
    root: Path,
    stage5a: dict[str, Any],
    target_months: list[str],
    selected_months: list[str],
    regions: list[dict[str, Any]],
    region_ids: np.ndarray,
    skip_positive_counts: bool,
) -> list[dict[str, Any]]:
    parent_cfg = stage5a["parent_store"]
    selected_set = set(selected_months)
    region_masks = {region["region_key"]: region_ids == int(region["id"]) for region in regions}
    region_counts = {key: int(np.count_nonzero(mask)) for key, mask in region_masks.items()}
    rows: list[dict[str, Any]] = []
    for target_month in target_months:
        month_id = month_id_for_target_month(target_month)
        if month_id not in selected_set:
            continue
        split = split_for_month(target_month, stage5a)
        y_path = rel_template(root, parent_cfg["labels_template"], target_month)
        y = None if skip_positive_counts else np.load(y_path, mmap_mode="r", allow_pickle=False)
        for region in regions:
            key = region["region_key"]
            mask = region_masks[key]
            row_count = region_counts[key]
            positive_count: int | None
            positive_rate: float | None
            if y is None:
                positive_count = None
                positive_rate = None
            else:
                positive_count = int(np.count_nonzero(np.asarray(y[mask], dtype=np.uint8)))
                positive_rate = float(positive_count / row_count) if row_count else None
            rows.append(
                {
                    "target_month": target_month,
                    "month_id": month_id,
                    "split": split,
                    "region_id": key,
                    "region_numeric_id": int(region["id"]),
                    "region_name": region["name"],
                    "row_count": row_count,
                    "positive_count": positive_count,
                    "positive_rate": positive_rate,
                    "x_static_path": str(root / parent_cfg["static_features"]),
                    "x_monthly_path": str(rel_template(root, parent_cfg["monthly_features_template"], target_month)),
                    "y_path": str(y_path),
                }
            )
    return rows


def aggregate_view_plan(
    target_region_rows: list[dict[str, Any]],
    stage5a: dict[str, Any],
) -> list[dict[str, Any]]:
    df = pd.DataFrame(target_region_rows)
    rows: list[dict[str, Any]] = []
    if df.empty:
        return rows
    for (month_id, region_id, split), group in df.groupby(["month_id", "region_id", "split"], sort=True):
        target_month_list = sorted(str(x) for x in group["target_month"].tolist())
        positive_sum = None
        if "positive_count" in group and not group["positive_count"].isna().all():
            positive_sum = int(group["positive_count"].fillna(0).sum())
        row_count_per_target = int(group["row_count"].iloc[0])
        total_rows = int(row_count_per_target * len(group))
        rows.append(
            {
                "month_id": month_id,
                "region_id": region_id,
                "split": split,
                "target_month_count": int(len(group)),
                "target_months": " ".join(target_month_list),
                "row_count_per_target_month": row_count_per_target,
                "total_rows": total_rows,
                "positive_count": positive_sum,
                "positive_rate": float(positive_sum / total_rows) if positive_sum is not None and total_rows else None,
                "future_view_dir": str(Path(stage5a["output"]["view_root"]) / str(month_id) / str(region_id) / str(split)),
                "future_row_index_file": str(Path(stage5a["output"]["view_root"]) / str(month_id) / str(region_id) / str(split) / stage5a["view_contract"]["future_index_file"]),
                "future_manifest_file": str(Path(stage5a["output"]["view_root"]) / str(month_id) / str(region_id) / str(split) / stage5a["view_contract"]["future_manifest_file"]),
            }
        )
    split_order = {"train": 0, "calibration": 1, "test_reporting_only": 2}
    return sorted(rows, key=lambda r: (r["month_id"], r["region_id"], split_order.get(r["split"], 99)))


def write_doc(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    validation = payload["validation"]
    lines = [
        "# Stage 5A Model View Contract",
        "",
        f"Generated at UTC: `{payload['created_at_utc']}`",
        f"Status: `{'PASS' if validation['ok'] else 'FAIL'}`",
        "",
        "## Purpose",
        "",
        "Stage 5A defines model-ready month-region views from the Stage 4C parent feature store.",
        "It does not rebuild features, materialize large matrices, train models, or select policies.",
        "",
        "## Calendar",
        "",
        "- Target months: `2008-01` through `2022-12`",
        "- Train: `2008-01` through `2018-12`",
        "- Calibration: `2019-01` through `2020-12`",
        "- Test/reporting only: `2021-01` through `2022-12`",
        "",
        "## View Rule",
        "",
        "Each month-region specialist sees only rows for that calendar month and region.",
        "For example, the August R2 view trains on Aug 2008-Aug 2018 rows inside R2 only.",
        "",
        "## Feature Assembly",
        "",
        "Training code should concatenate features lazily in this order:",
        "",
        "1. shared static features",
        "2. monthly features",
        "",
        "Static features are stored once and must not be copied into every month view.",
        "",
        "## Outputs",
        "",
    ]
    for name, value in payload["outputs"].items():
        lines.append(f"- `{name}`: `{value}`")
    lines.extend(["", "## Validation Checks", ""])
    for check in validation["checks"]:
        status = "OK" if check["ok"] else "FAIL"
        lines.append(f"- `{status}` {check['name']}: {check['detail']}")
    if validation["errors"]:
        lines.extend(["", "## Errors", ""])
        for error in validation["errors"]:
            lines.append(f"- {error}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    cfg = load_pipeline_config(args.config_dir)
    stage5a = read_yaml(args.stage5a_config)
    region_cfg = read_yaml(args.config_dir / "region_schema.yaml")
    out = output_root(args, stage5a)
    ensure_dir(out)

    selected_months = selected_month_ids(args, stage5a)
    regions = selected_regions(args, stage5a, region_cfg)
    targets = expected_target_months(stage5a)
    validation, _ = validate_parent_store(args, stage5a, targets)

    region_rows: list[dict[str, Any]] = []
    target_region_rows: list[dict[str, Any]] = []
    view_rows: list[dict[str, Any]] = []
    if validation["ok"]:
        region_ids = np.load(args.parent_root / stage5a["parent_store"]["domain_region_ids"], mmap_mode="r", allow_pickle=False)
        region_ids_arr = np.asarray(region_ids, dtype=np.uint8)
        region_rows = region_row_counts(region_ids_arr, regions)
        valid_ids = {int(r["id"]) for r in regions}
        bad_region_rows = int(np.count_nonzero(~np.isin(region_ids_arr, list(valid_ids))))
        nonempty_failures = [r["region_id"] for r in region_rows if r["region_id"].startswith("R") and not r["nonempty"]]
        validation["checks"].append(
            {
                "name": "domain_rows_have_valid_region_ids",
                "ok": bad_region_rows == 0,
                "detail": f"bad_region_rows={bad_region_rows}",
            }
        )
        validation["checks"].append(
            {
                "name": "all_selected_regions_nonempty",
                "ok": not nonempty_failures,
                "detail": f"empty_regions={nonempty_failures}",
            }
        )
        if bad_region_rows:
            validation["errors"].append(f"Found {bad_region_rows} domain rows outside selected valid region IDs.")
        if nonempty_failures:
            validation["errors"].append(f"Selected regions with zero rows: {nonempty_failures}")
        validation["ok"] = not validation["errors"]
        if validation["ok"]:
            target_region_rows = build_target_month_region_counts(
                args.parent_root,
                stage5a,
                targets,
                selected_months,
                regions,
                region_ids_arr,
                bool(args.skip_positive_counts),
            )
            view_rows = aggregate_view_plan(target_region_rows, stage5a)

    region_counts_path = out / "stage5a_region_row_counts.csv"
    target_counts_path = out / "stage5a_target_month_region_counts.csv"
    view_plan_path = out / "stage5a_model_view_plan.csv"
    feature_assembly_path = out / "stage5a_feature_assembly_plan.json"
    view_layout_path = out / "stage5a_view_layout.json"
    validation_path = out / "stage5a_validation_report.json"
    reproducibility_path = out / "stage5a_reproducibility_stamp.json"

    write_csv(
        region_counts_path,
        region_rows,
        ["region_id", "region_numeric_id", "region_name", "row_count", "nonempty"],
    )
    write_csv(
        target_counts_path,
        target_region_rows,
        [
            "target_month",
            "month_id",
            "split",
            "region_id",
            "region_numeric_id",
            "region_name",
            "row_count",
            "positive_count",
            "positive_rate",
            "x_static_path",
            "x_monthly_path",
            "y_path",
        ],
    )
    write_csv(
        view_plan_path,
        view_rows,
        [
            "month_id",
            "region_id",
            "split",
            "target_month_count",
            "target_months",
            "row_count_per_target_month",
            "total_rows",
            "positive_count",
            "positive_rate",
            "future_view_dir",
            "future_row_index_file",
            "future_manifest_file",
        ],
    )

    feature_assembly = {
        "stage": "stage5a_model_view_plan",
        "created_at_utc": iso_now(),
        "parent_root": str(args.parent_root),
        "feature_assembly_order": stage5a["view_contract"]["feature_assembly_order"],
        "static_features": str(args.parent_root / stage5a["parent_store"]["static_features"]),
        "static_feature_names": str(args.parent_root / stage5a["parent_store"]["static_feature_names"]),
        "monthly_features_template": str(args.parent_root / stage5a["parent_store"]["monthly_features_template"]),
        "monthly_feature_names_template": str(args.parent_root / stage5a["parent_store"]["monthly_feature_names_template"]),
        "labels_template": str(args.parent_root / stage5a["parent_store"]["labels_template"]),
        "feature_counts": stage5a["validation_rules"]["require_feature_counts_match_stage4c"],
        "row_scope": stage5a["view_contract"]["row_scope"],
        "split_scope": stage5a["view_contract"]["split_scope"],
        "no_heavy_arrays_written": True,
    }
    write_json(feature_assembly_path, feature_assembly)

    view_layout = {
        "stage": "stage5a_model_view_plan",
        "created_at_utc": iso_now(),
        "view_root": str(args.parent_root / stage5a["output"]["view_root"]),
        "future_view_layout_template": stage5a["view_contract"]["future_view_layout_template"],
        "months": selected_months,
        "regions": regions,
        "splits": ["train", "calibration", "test_reporting_only"],
        "materialization_policy": stage5a["view_contract"]["materialization_policy"],
    }
    write_json(view_layout_path, view_layout)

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

    validation["outputs"] = {
        "region_row_counts": str(region_counts_path),
        "target_month_region_counts": str(target_counts_path),
        "model_view_plan": str(view_plan_path),
        "feature_assembly_plan": str(feature_assembly_path),
        "view_layout": str(view_layout_path),
        "reproducibility_stamp": str(reproducibility_path),
    }
    write_json(validation_path, validation)

    doc_path = PROJECT_ROOT / stage5a["output"]["docs_file"]
    if args.write_doc:
        write_doc(
            doc_path,
            {
                "created_at_utc": iso_now(),
                "validation": validation,
                "outputs": {
                    **validation["outputs"],
                    "doc": str(doc_path),
                },
            },
        )

    if args.print_summary:
        total_views = len(view_rows)
        target_rows = len(target_region_rows)
        print("Stage 5A Model View Plan")
        print("------------------------")
        print(f"Status: {'PASS' if validation['ok'] else 'FAIL'}")
        print(f"Parent root: {args.parent_root}")
        print(f"Output root: {out}")
        print(f"Months planned: {', '.join(selected_months)}")
        print(f"Regions planned: {', '.join(r['region_key'] for r in regions)}")
        print(f"Target-month/region rows: {target_rows}")
        print(f"Aggregated month-region split views: {total_views}")
        print(f"Positive counts computed: {not args.skip_positive_counts}")
        print(f"Validation: {validation_path}")
        print(f"View plan: {view_plan_path}")
        if args.write_doc:
            print(f"Doc: {doc_path}")
        if validation["errors"]:
            print("Errors:")
            for error in validation["errors"]:
                print(f"  {error}")

    return 0 if validation["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

