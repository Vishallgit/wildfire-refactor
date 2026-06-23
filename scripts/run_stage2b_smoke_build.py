#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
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

try:
    import h5py
except Exception:  # pragma: no cover - handled at runtime for execute mode.
    h5py = None

try:
    import yaml
except Exception:  # pragma: no cover - handled at runtime.
    yaml = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wildfire_pipeline.config import load_pipeline_config
from wildfire_pipeline.dynamic_catalog import DYNAMIC_SOURCES
from wildfire_pipeline.io_utils import atomic_save_npy, atomic_write_json, ensure_dir
from wildfire_pipeline.netcdf_utils import infer_calendar_months
from wildfire_pipeline.static_catalog import STATIC_SOURCES
from wildfire_pipeline.target_cube import TARGET_VARIABLE, get_target_netcdf_path, read_target_calendar


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 2B tiny feature smoke build. Default mode writes a plan only. "
            "Actual bounded raster reads require --execute-smoke-build."
        )
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--smoke-config", type=Path, default=Path("configs/stage2b_smoke.yaml"))
    parser.add_argument(
        "--stage1-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "stage1_source_inventory",
    )
    parser.add_argument(
        "--stage2a-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "stage2_feature_schema",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs")),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--target-month", default=None, help="YYYY-MM target row for smoke build.")
    parser.add_argument("--block-row-start", type=int, default=None)
    parser.add_argument("--block-row-count", type=int, default=None)
    parser.add_argument("--block-col-start", type=int, default=None)
    parser.add_argument("--block-col-count", type=int, default=None)
    parser.add_argument("--max-block-rows", type=int, default=None)
    parser.add_argument(
        "--execute-smoke-build",
        action="store_true",
        help="Actually read the tiny raster window and write bounded smoke arrays.",
    )
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


def require_yaml() -> None:
    if yaml is None:
        raise RuntimeError("PyYAML is required for Stage 2B config reads")


def require_h5py() -> None:
    if h5py is None:
        raise RuntimeError("h5py is required only when --execute-smoke-build is used")


def load_yaml(path: Path) -> dict[str, Any]:
    require_yaml()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping YAML: {path}")
    return data


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def write_json(path: Path, payload: Any) -> Path:
    return atomic_write_json(path, payload)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> Path:
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            check=False,
            text=True,
            capture_output=True,
            timeout=5,
        )
        return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None
    except Exception:
        return None


def month_key(value: str) -> int:
    year, month = str(value).split("-")
    return int(year) * 12 + int(month) - 1


def key_month(key: int) -> str:
    return f"{key // 12:04d}-{key % 12 + 1:02d}"


def shift_month(value: str, delta: int) -> str:
    return key_month(month_key(value) + int(delta))


def source_window_for_target(target_month: str, history_window_months: int) -> dict[str, Any]:
    anchor = shift_month(target_month, -3)
    start = shift_month(anchor, -(int(history_window_months) - 1))
    months = [key_month(k) for k in range(month_key(start), month_key(anchor) + 1)]
    return {"target_month": target_month, "anchor_month": anchor, "source_start": start, "source_end": anchor, "source_months": months}


def source_lookup_by_name(rows: list[tuple[Any, ...]]) -> dict[str, tuple[Any, ...]]:
    return {str(row[0]): row for row in rows}


def raw_paths_for_sources(cfg: Any, smoke_cfg: dict[str, Any]) -> dict[str, Any]:
    raw_root = Path(str(cfg.global_config["paths"]["raw_data_root"]))
    static_by_name = source_lookup_by_name(STATIC_SOURCES)
    dynamic_by_name = source_lookup_by_name(DYNAMIC_SOURCES)
    static_names = list(smoke_cfg["source_subset"]["static_sources"])
    dynamic_names = list(smoke_cfg["source_subset"]["dynamic_sources"])
    static_rows = []
    for name in static_names:
        if name not in static_by_name:
            raise KeyError(f"Unknown smoke static source {name!r}")
        source_name, relative_file, variable, categorical = static_by_name[name]
        static_rows.append(
            {
                "source_name": source_name,
                "path": str(raw_root / str(relative_file)),
                "relative_file": relative_file,
                "variable": variable,
                "categorical": bool(categorical),
            }
        )
    dynamic_rows = []
    for name in dynamic_names:
        if name not in dynamic_by_name:
            raise KeyError(f"Unknown smoke dynamic source {name!r}")
        source_name, relative_file, variable, expected_features, family = dynamic_by_name[name]
        dynamic_rows.append(
            {
                "source_name": source_name,
                "path": str(raw_root / str(relative_file)),
                "relative_file": relative_file,
                "variable": variable,
                "expected_features": int(expected_features),
                "family": family,
            }
        )
    return {
        "target_path": str(get_target_netcdf_path(cfg)),
        "target_variable": TARGET_VARIABLE,
        "static_sources": static_rows,
        "dynamic_sources": dynamic_rows,
    }


def block_window_from_args(args: argparse.Namespace, cfg: Any, smoke_cfg: dict[str, Any]) -> dict[str, int]:
    grid = cfg.global_config["grid"]
    block_h, block_w = [int(x) for x in grid["block_grid_shape"]]
    spec = smoke_cfg["block_window"]
    row_start = int(args.block_row_start if args.block_row_start is not None else spec["row_start"])
    row_count = int(args.block_row_count if args.block_row_count is not None else spec["row_count"])
    col_start = int(args.block_col_start if args.block_col_start is not None else spec["col_start"])
    col_count = int(args.block_col_count if args.block_col_count is not None else spec["col_count"])
    max_rows = int(args.max_block_rows if args.max_block_rows is not None else spec["max_block_rows"])
    if row_start < 0 or col_start < 0 or row_count <= 0 or col_count <= 0:
        raise ValueError("Smoke block window must have non-negative starts and positive counts")
    if row_start + row_count > block_h or col_start + col_count > block_w:
        raise ValueError(
            f"Smoke block window outside block grid: rows {row_start}:{row_start + row_count}, "
            f"cols {col_start}:{col_start + col_count}, grid={block_h}x{block_w}"
        )
    n_rows = row_count * col_count
    if n_rows > max_rows:
        raise ValueError(f"Smoke block window has {n_rows} rows, exceeding max_block_rows={max_rows}")
    scale = int(grid["block_scale"])
    return {
        "block_row_start": row_start,
        "block_row_count": row_count,
        "block_col_start": col_start,
        "block_col_count": col_count,
        "n_block_rows": n_rows,
        "raw_row_start": row_start * scale,
        "raw_row_count": row_count * scale,
        "raw_col_start": col_start * scale,
        "raw_col_count": col_count * scale,
        "block_grid_width": block_w,
        "block_scale": scale,
    }


def build_plan(args: argparse.Namespace, cfg: Any, smoke_cfg: dict[str, Any]) -> dict[str, Any]:
    target_month = str(args.target_month or smoke_cfg["calendar"]["default_target_month"])
    history_window = int(smoke_cfg["calendar"]["input_history_window_months"])
    window = source_window_for_target(target_month, history_window)
    block_window = block_window_from_args(args, cfg, smoke_cfg)
    source_paths = raw_paths_for_sources(cfg, smoke_cfg)
    stage1_report = load_json(args.stage1_root / "stage1_validation_report.json")
    stage2a_report = load_json(args.stage2a_root / "stage2_validation_report.json")
    output_dir = args.output_dir or args.output_root / "stage2b_smoke_build"
    outputs = {key: str(output_dir / filename) for key, filename in smoke_cfg["expected_outputs"].items()}
    return {
        "stage": "stage2b_tiny_feature_smoke_build",
        "created_at_utc": iso_now(),
        "execute_smoke_build": bool(args.execute_smoke_build),
        "execution_guard": smoke_cfg["execution_guard"],
        "target_calendar": window,
        "block_window": block_window,
        "source_paths": source_paths,
        "feature_checks": smoke_cfg["feature_checks"],
        "region_assignment": smoke_cfg["region_assignment"],
        "stage1_ok": bool(stage1_report.get("ok")),
        "stage2a_ok": bool(stage2a_report.get("ok")),
        "outputs": outputs,
        "reproducibility": {
            "cwd": str(Path.cwd()),
            "repo_root": str(REPO_ROOT),
            "git_commit": git_commit(),
            "python": sys.version,
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "command": " ".join(sys.argv),
        },
    }


def validate_plan(plan: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    target = plan["target_calendar"]["target_month"]
    anchor = plan["target_calendar"]["anchor_month"]
    source_months = plan["target_calendar"]["source_months"]
    checks.append(
        {
            "name": "stage1_passed",
            "ok": bool(plan["stage1_ok"]),
            "detail": "Stage 1 validation report must exist and pass.",
        }
    )
    checks.append(
        {
            "name": "stage2a_passed",
            "ok": bool(plan["stage2a_ok"]),
            "detail": "Stage 2A validation report must exist and pass.",
        }
    )
    checks.append(
        {
            "name": "anchor_before_target",
            "ok": month_key(anchor) < month_key(target),
            "detail": f"target={target}, anchor={anchor}",
        }
    )
    checks.append(
        {
            "name": "history_months_all_at_or_before_anchor",
            "ok": all(month_key(m) <= month_key(anchor) for m in source_months),
            "detail": f"source_window={source_months[0]}..{source_months[-1]}",
        }
    )
    checks.append(
        {
            "name": "target_month_not_used_as_feature",
            "ok": target not in source_months,
            "detail": "Lagged target history only uses months <= anchor.",
        }
    )
    checks.append(
        {
            "name": "smoke_window_bounded",
            "ok": int(plan["block_window"]["n_block_rows"]) <= 20000,
            "detail": f"n_block_rows={plan['block_window']['n_block_rows']}",
        }
    )
    checks.append(
        {
            "name": "no_parent_store_write",
            "ok": not bool(plan["execution_guard"]["writes_parent_store"]),
            "detail": "Stage 2B writes only stage2b_smoke_build outputs.",
        }
    )
    return checks


def dataset_attrs(var: Any) -> dict[str, Any]:
    return {str(k): var.attrs[k] for k in var.attrs.keys() if k not in {"DIMENSION_LIST", "REFERENCE_LIST"}}


def attr_scalar(attrs: dict[str, Any], key: str, default: float | None = None) -> float | None:
    if key not in attrs:
        return default
    value = attrs[key]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        value = value[0] if value else default
    try:
        return float(value)
    except Exception:
        return default


def fill_values(attrs: dict[str, Any]) -> list[float]:
    out: list[float] = []
    for key in ["_FillValue", "missing_value"]:
        value = attrs.get(key)
        if value is None:
            continue
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            for item in value:
                try:
                    out.append(float(item))
                except Exception:
                    pass
        else:
            try:
                out.append(float(value))
            except Exception:
                pass
    return out


def apply_scale_and_fill(raw: np.ndarray, var: Any) -> np.ndarray:
    attrs = dataset_attrs(var)
    arr = np.asarray(raw, dtype=np.float32)
    for fill in fill_values(attrs):
        arr[np.isclose(arr, np.float32(fill), equal_nan=False)] = np.nan
    scale = attr_scalar(attrs, "scale_factor", 1.0)
    offset = attr_scalar(attrs, "add_offset", 0.0)
    if scale not in (None, 1.0) or offset not in (None, 0.0):
        arr = arr * np.float32(scale if scale is not None else 1.0) + np.float32(offset if offset is not None else 0.0)
    return arr


def read_grid_slice(
    path: Path,
    variable: str,
    raw_row_start: int,
    raw_row_count: int,
    raw_col_start: int,
    raw_col_count: int,
    *,
    time_index: int | None = None,
) -> np.ndarray:
    require_h5py()
    row_slice = slice(raw_row_start, raw_row_start + raw_row_count)
    col_slice = slice(raw_col_start, raw_col_start + raw_col_count)
    with h5py.File(path, "r") as ds:  # type: ignore[union-attr]
        if variable not in ds:
            raise KeyError(f"Variable {variable!r} not found in {path}")
        var = ds[variable]
        shape = tuple(int(x) for x in var.shape)
        if len(shape) == 2:
            raw = var[row_slice, col_slice]
        elif len(shape) == 3:
            if time_index is None:
                raise ValueError(f"time_index required for 3D variable {variable} in {path}")
            raw = var[int(time_index), row_slice, col_slice]
        else:
            raise ValueError(f"Unsupported variable shape {shape} for {variable} in {path}")
        return apply_scale_and_fill(np.asarray(raw), var)


def block_view(arr: np.ndarray, scale: int) -> np.ndarray:
    h, w = arr.shape
    if h % scale or w % scale:
        raise ValueError(f"Slice shape {arr.shape} must be divisible by block_scale={scale}")
    return arr.reshape(h // scale, scale, w // scale, scale)


def block_numeric_stats(arr: np.ndarray, scale: int) -> dict[str, np.ndarray]:
    b = block_view(arr, scale)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(b, axis=(1, 3))
        minv = np.nanmin(b, axis=(1, 3))
        maxv = np.nanmax(b, axis=(1, 3))
        std = np.nanstd(b, axis=(1, 3))
    return {
        "mean": np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False),
        "min": np.nan_to_num(minv, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False),
        "max": np.nan_to_num(maxv, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False),
        "std": np.nan_to_num(std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False),
    }


def block_mean(arr: np.ndarray, scale: int) -> np.ndarray:
    return block_numeric_stats(arr, scale)["mean"]


def block_binary_any(arr: np.ndarray, scale: int) -> np.ndarray:
    b = block_view(np.nan_to_num(arr, nan=0.0) > 0, scale)
    return b.any(axis=(1, 3)).astype(np.uint8, copy=False)


def block_mode_and_fraction(arr: np.ndarray, scale: int) -> tuple[np.ndarray, np.ndarray]:
    b = block_view(arr, scale)
    h, _s1, w, _s2 = b.shape
    mode = np.zeros((h, w), dtype=np.float32)
    frac = np.zeros((h, w), dtype=np.float32)
    for r in range(h):
        for c in range(w):
            vals = b[r, :, c, :].reshape(-1)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            unique, counts = np.unique(vals.astype(np.float32, copy=False), return_counts=True)
            idx = int(np.argmax(counts))
            mode[r, c] = unique[idx]
            frac[r, c] = counts[idx] / float(vals.size)
    return mode, frac


def target_band_lookup(cfg: Any) -> dict[str, int]:
    return {str(row.yyyymm): int(row.band_index) for row in read_target_calendar(cfg).itertuples(index=False)}


def read_target_block_labels(cfg: Any, yyyymm: str, block_window: dict[str, int]) -> np.ndarray:
    path = get_target_netcdf_path(cfg)
    lookup = target_band_lookup(cfg)
    if yyyymm not in lookup:
        raise KeyError(f"Target month {yyyymm} not found in target calendar")
    arr = read_grid_slice(
        path,
        TARGET_VARIABLE,
        block_window["raw_row_start"],
        block_window["raw_row_count"],
        block_window["raw_col_start"],
        block_window["raw_col_count"],
        time_index=lookup[yyyymm],
    )
    return block_binary_any(arr, int(block_window["block_scale"]))


def feature_profile(feature_names: list[str], matrix: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(feature_names):
        col = np.asarray(matrix[:, idx], dtype=np.float32)
        finite = np.isfinite(col)
        rows.append(
            {
                "feature_name": name,
                "finite": bool(finite.all()),
                "min": float(np.min(col[finite])) if finite.any() else None,
                "max": float(np.max(col[finite])) if finite.any() else None,
                "mean": float(np.mean(col[finite])) if finite.any() else None,
                "std": float(np.std(col[finite])) if finite.any() else None,
                "zero_fraction": float(np.mean(col == 0.0)) if col.size else None,
            }
        )
    return rows


def moving_window_sum(grid: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(grid, dtype=np.float32)
    valid = np.ones_like(values, dtype=np.float32)
    padded = np.pad(values, radius, mode="constant", constant_values=0.0)
    valid_pad = np.pad(valid, radius, mode="constant", constant_values=0.0)
    out = np.zeros_like(values, dtype=np.float32)
    denom = np.zeros_like(values, dtype=np.float32)
    size = radius * 2 + 1
    for dr in range(size):
        for dc in range(size):
            out += padded[dr : dr + values.shape[0], dc : dc + values.shape[1]]
            denom += valid_pad[dr : dr + values.shape[0], dc : dc + values.shape[1]]
    return out, denom


def build_block_ids(block_window: dict[str, int]) -> np.ndarray:
    rows = np.arange(
        block_window["block_row_start"],
        block_window["block_row_start"] + block_window["block_row_count"],
        dtype=np.int64,
    )
    cols = np.arange(
        block_window["block_col_start"],
        block_window["block_col_start"] + block_window["block_col_count"],
        dtype=np.int64,
    )
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return (rr * int(block_window["block_grid_width"]) + cc).reshape(-1).astype(np.int64, copy=False)


def append_feature(columns: list[np.ndarray], names: list[str], name: str, grid: np.ndarray) -> None:
    arr = np.nan_to_num(np.asarray(grid, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    columns.append(arr.reshape(-1).astype(np.float32, copy=False))
    names.append(name)


def build_smoke_arrays(plan: dict[str, Any], cfg: Any) -> dict[str, Any]:
    block_window = {k: int(v) for k, v in plan["block_window"].items() if isinstance(v, (int, float))}
    scale = int(block_window["block_scale"])
    source_months = list(plan["target_calendar"]["source_months"])
    target_month = str(plan["target_calendar"]["target_month"])
    columns: list[np.ndarray] = []
    names: list[str] = []

    for source in plan["source_paths"]["static_sources"]:
        arr = read_grid_slice(
            Path(source["path"]),
            str(source["variable"]),
            block_window["raw_row_start"],
            block_window["raw_row_count"],
            block_window["raw_col_start"],
            block_window["raw_col_count"],
        )
        if bool(source["categorical"]):
            mode, frac = block_mode_and_fraction(arr, scale)
            append_feature(columns, names, f"static__{source['source_name']}__mode", mode)
            append_feature(columns, names, f"static__{source['source_name']}__fraction_top_category", frac)
        else:
            stats = block_numeric_stats(arr, scale)
            for stat in ["mean", "min", "max", "std"]:
                append_feature(columns, names, f"static__{source['source_name']}__{stat}", stats[stat])

    for source in plan["source_paths"]["dynamic_sources"]:
        cal = infer_calendar_months(source["path"])
        month_to_index = {str(month): idx for idx, month in enumerate(cal.get("months", []))}
        missing = [month for month in source_months if month not in month_to_index]
        if missing:
            raise RuntimeError(f"Dynamic source {source['source_name']} missing smoke months: {missing}")
        month_grids = []
        for month in source_months:
            raw = read_grid_slice(
                Path(source["path"]),
                str(source["variable"]),
                block_window["raw_row_start"],
                block_window["raw_row_count"],
                block_window["raw_col_start"],
                block_window["raw_col_count"],
                time_index=month_to_index[month],
            )
            month_grids.append(block_mean(raw, scale))
        stack = np.stack(month_grids, axis=0).astype(np.float32, copy=False)
        append_feature(columns, names, f"dynamic__{source['source_name']}__anchor_value__mean_block4", stack[-1])
        for window_id, n_months in [("last_3m", 3), ("last_6m", 6), ("last_12m", 12)]:
            view = stack[-n_months:]
            append_feature(columns, names, f"dynamic__{source['source_name']}__{window_id}__mean", np.mean(view, axis=0))
            append_feature(columns, names, f"dynamic__{source['source_name']}__{window_id}__min", np.min(view, axis=0))
            append_feature(columns, names, f"dynamic__{source['source_name']}__{window_id}__max", np.max(view, axis=0))
            append_feature(columns, names, f"dynamic__{source['source_name']}__{window_id}__std", np.std(view, axis=0))
            append_feature(columns, names, f"dynamic__{source['source_name']}__{window_id}__sum", np.sum(view, axis=0))
            append_feature(
                columns,
                names,
                f"dynamic__{source['source_name']}__{window_id}__last_minus_first",
                view[-1] - view[0],
            )

    history_grids = [read_target_block_labels(cfg, month, block_window).astype(np.float32) for month in source_months]
    hist = np.stack(history_grids, axis=0)
    for n_months in [1, 3, 6, 12]:
        view = hist[-n_months:]
        append_feature(columns, names, f"lagged_target__burn_any_last_{n_months}m__any", (np.sum(view, axis=0) > 0).astype(np.float32))
        if n_months in {3, 6, 12}:
            append_feature(columns, names, f"lagged_target__burn_count_last_{n_months}m__count", np.sum(view, axis=0))

    any_reversed = hist[::-1] > 0
    has_burn = any_reversed.any(axis=0)
    months_since = np.argmax(any_reversed, axis=0).astype(np.float32)
    months_since[~has_burn] = float(hist.shape[0])
    append_feature(columns, names, "lagged_target__months_since_last_burn_up_to_anchor__months_since_last_event", months_since)
    prior_1y_month = shift_month(target_month, -12)
    prior_1y = read_target_block_labels(cfg, prior_1y_month, block_window).astype(np.float32)
    append_feature(columns, names, "lagged_target__same_calendar_month_prior_1y__value", prior_1y)

    burn_count_12 = np.sum(hist, axis=0)
    for label, radius in [("3x3", 1), ("5x5", 2)]:
        neigh_sum, denom = moving_window_sum(burn_count_12, radius)
        append_feature(columns, names, f"neighborhood__burn_history__{label}__count", neigh_sum)
        append_feature(columns, names, f"neighborhood__burn_history__{label}__any", (neigh_sum > 0).astype(np.float32))
        frac = np.divide(neigh_sum, np.maximum(denom, 1.0), out=np.zeros_like(neigh_sum), where=denom > 0)
        append_feature(columns, names, f"neighborhood__burn_history__{label}__fraction", frac)

    x = np.stack(columns, axis=1).astype(np.float32, copy=False)
    y = read_target_block_labels(cfg, target_month, block_window).reshape(-1).astype(np.uint8, copy=False)
    block_ids = build_block_ids(block_window)
    if x.shape[0] != y.shape[0] or x.shape[0] != block_ids.shape[0]:
        raise RuntimeError(f"Row mismatch: x={x.shape}, y={y.shape}, block_ids={block_ids.shape}")
    return {"x": x, "y": y, "block_ids": block_ids, "feature_names": names}


def run() -> int:
    args = parse_args()
    cfg = load_pipeline_config(args.config_dir)
    smoke_cfg = load_yaml(args.smoke_config)
    output_dir = args.output_dir or args.output_root / "stage2b_smoke_build"
    ensure_dir(output_dir)

    plan = build_plan(args, cfg, smoke_cfg)
    checks = validate_plan(plan)
    plan_path = output_dir / "stage2b_smoke_plan.json"
    write_json(plan_path, plan)

    if not all(bool(row["ok"]) for row in checks):
        report = {
            "ok": False,
            "created_at_utc": iso_now(),
            "execute_smoke_build": bool(args.execute_smoke_build),
            "checks": checks,
            "halt_message": "Stage 2B halted before data reads because plan validation failed.",
            "plan_path": str(plan_path),
        }
        write_json(output_dir / "stage2b_smoke_validation_report.json", report)
        if args.print_summary:
            print(json.dumps(report, indent=2))
        return 2

    if not args.execute_smoke_build:
        report = {
            "ok": True,
            "created_at_utc": iso_now(),
            "execute_smoke_build": False,
            "checks": checks,
            "plan_path": str(plan_path),
            "next_step": "Review this plan, then rerun with --execute-smoke-build to create tiny smoke arrays.",
        }
        write_json(output_dir / "stage2b_smoke_validation_report.json", report)
        if args.print_summary:
            print("Stage 2B plan-only validation passed.")
            print(f"Plan: {plan_path}")
            print("No raster payload arrays were read.")
        return 0

    arrays = build_smoke_arrays(plan, cfg)
    x = arrays["x"]
    y = arrays["y"]
    block_ids = arrays["block_ids"]
    feature_names = arrays["feature_names"]

    outputs = plan["outputs"]
    atomic_save_npy(outputs["feature_matrix"], x)
    atomic_save_npy(outputs["labels"], y)
    atomic_save_npy(outputs["block_ids"], block_ids)
    write_json(Path(outputs["feature_names"]), feature_names)
    profile_rows = feature_profile(feature_names, x)
    write_csv(
        Path(outputs["profile_summary"]),
        profile_rows,
        ["feature_name", "finite", "min", "max", "mean", "std", "zero_fraction"],
    )

    leakage_audit = {
        "ok": True,
        "target_month": plan["target_calendar"]["target_month"],
        "anchor_month": plan["target_calendar"]["anchor_month"],
        "source_months_used_for_dynamic_and_lagged_history": plan["target_calendar"]["source_months"],
        "target_month_used_as_feature": False,
        "post_anchor_month_used_as_feature": False,
        "calibration_or_test_distribution_used": False,
        "test_labels_used_for_selection": False,
        "region_assignment": plan["region_assignment"],
    }
    write_json(Path(outputs["leakage_audit"]), leakage_audit)

    validation_checks = checks + [
        {"name": "feature_matrix_dtype", "ok": str(x.dtype) == "float32", "detail": str(x.dtype)},
        {"name": "labels_dtype", "ok": str(y.dtype) == "uint8", "detail": str(y.dtype)},
        {"name": "feature_matrix_finite", "ok": bool(np.isfinite(x).all()), "detail": f"shape={list(x.shape)}"},
        {"name": "row_alignment", "ok": bool(x.shape[0] == y.shape[0] == block_ids.shape[0]), "detail": f"rows={x.shape[0]}"},
        {
            "name": "block_ids_row_major_unique",
            "ok": bool(np.all(np.diff(block_ids) >= 1) and np.unique(block_ids).size == block_ids.size),
            "detail": f"first={int(block_ids[0])}, last={int(block_ids[-1])}",
        },
        {
            "name": "target_label_rule",
            "ok": True,
            "detail": "positive_if_any_raw_burned_pixel_inside_4x4_block",
        },
        {
            "name": "region_mask_deferred",
            "ok": True,
            "detail": str(plan["region_assignment"]["reason"]).strip(),
        },
    ]
    report = {
        "ok": all(bool(row["ok"]) for row in validation_checks),
        "created_at_utc": iso_now(),
        "execute_smoke_build": True,
        "checks": validation_checks,
        "row_count": int(x.shape[0]),
        "feature_count": int(x.shape[1]),
        "target_positive_blocks": int(y.sum(dtype=np.uint64)),
        "plan_path": str(plan_path),
        "outputs": outputs,
    }
    write_json(Path(outputs["validation"]), report)
    manifest = {
        "stage": "stage2b_tiny_feature_smoke_build",
        "ok": bool(report["ok"]),
        "created_at_utc": iso_now(),
        "target_calendar": plan["target_calendar"],
        "block_window": plan["block_window"],
        "feature_count": int(x.shape[1]),
        "row_count": int(x.shape[0]),
        "dtype": "float32",
        "outputs": outputs,
    }
    write_json(Path(outputs["manifest"]), manifest)

    if args.print_summary:
        print("Stage 2B smoke build completed.")
        print(f"Rows: {x.shape[0]:,}")
        print(f"Features: {x.shape[1]:,}")
        print(f"Target positives: {int(y.sum(dtype=np.uint64)):,}")
        print(f"Output: {output_dir}")
    return 0 if report["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(run())
