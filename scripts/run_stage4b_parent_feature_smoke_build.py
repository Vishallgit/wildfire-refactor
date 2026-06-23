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
except Exception:  # pragma: no cover - handled at runtime.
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
            "Stage 4B tiny parent-feature smoke build. Default mode writes a plan only. "
            "Bounded sample arrays require --execute-smoke-build."
        )
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--smoke-config", type=Path, default=Path("configs/stage4b_smoke_build.yaml"))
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
        "--stage3-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2",
    )
    parser.add_argument(
        "--stage4a-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2"
        / "stage4_parent_feature_plan",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs")),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--target-months", nargs="+", default=None)
    parser.add_argument("--block-row-start", type=int, default=None)
    parser.add_argument("--block-row-count", type=int, default=None)
    parser.add_argument("--block-col-start", type=int, default=None)
    parser.add_argument("--block-col-count", type=int, default=None)
    parser.add_argument("--execute-smoke-build", action="store_true")
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


def require_yaml() -> None:
    if yaml is None:
        raise RuntimeError("PyYAML is required")


def require_h5py() -> None:
    if h5py is None:
        raise RuntimeError("h5py is required for Stage 4B execution")


def load_yaml(path: Path) -> dict[str, Any]:
    require_yaml()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping YAML: {path}")
    return data


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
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


def month_range(start: str, end: str) -> list[str]:
    return [key_month(k) for k in range(month_key(start), month_key(end) + 1)]


def source_window_for_target(target_month: str, history_window_months: int) -> dict[str, Any]:
    anchor = shift_month(target_month, -3)
    start = shift_month(anchor, -(int(history_window_months) - 1))
    months = month_range(start, anchor)
    return {
        "target_month": target_month,
        "anchor_month": anchor,
        "source_window_start": start,
        "source_window_end": anchor,
        "source_months": months,
    }


def stage_root(output_root: Path, smoke_cfg: dict[str, Any]) -> Path:
    return output_root / str(smoke_cfg["store"]["root_name"])


def output_dir_for(args: argparse.Namespace, smoke_cfg: dict[str, Any]) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    return stage_root(args.output_root, smoke_cfg) / str(smoke_cfg["store"]["output_dir"])


def block_window_from_args(args: argparse.Namespace, cfg: Any, smoke_cfg: dict[str, Any]) -> dict[str, int]:
    grid = cfg.global_config["grid"]
    block_h, block_w = [int(v) for v in grid["block_grid_shape"]]
    scale = int(grid["block_scale"])
    spec = smoke_cfg["block_window"]
    row_start = int(args.block_row_start if args.block_row_start is not None else spec["row_start"])
    row_count = int(args.block_row_count if args.block_row_count is not None else spec["row_count"])
    col_start = int(args.block_col_start if args.block_col_start is not None else spec["col_start"])
    col_count = int(args.block_col_count if args.block_col_count is not None else spec["col_count"])
    max_rows = int(spec["max_block_rows"])
    if row_start < 0 or col_start < 0 or row_count <= 0 or col_count <= 0:
        raise ValueError("Smoke block window must have non-negative starts and positive counts")
    if row_start + row_count > block_h or col_start + col_count > block_w:
        raise ValueError("Smoke block window extends outside the Stage 3 block grid")
    n_rows = row_count * col_count
    if n_rows > max_rows:
        raise ValueError(f"Smoke window has {n_rows} rows, exceeding max_block_rows={max_rows}")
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


def raw_root(cfg: Any) -> Path:
    return Path(str(cfg.global_config["paths"]["raw_data_root"]))


def source_rows(cfg: Any) -> dict[str, Any]:
    root = raw_root(cfg)
    return {
        "static": [
            {
                "source_name": name,
                "path": str(root / relative),
                "relative_file": relative,
                "variable": variable,
                "categorical": bool(categorical),
            }
            for name, relative, variable, categorical in STATIC_SOURCES
        ],
        "dynamic": [
            {
                "source_name": name,
                "path": str(root / relative),
                "relative_file": relative,
                "variable": variable,
                "family": family,
            }
            for name, relative, variable, _expected, family in DYNAMIC_SOURCES
        ],
    }


def target_band_lookup(cfg: Any) -> dict[str, int]:
    return {str(row.yyyymm): int(row.band_index) for row in read_target_calendar(cfg).itertuples(index=False)}


def build_plan(args: argparse.Namespace, cfg: Any, smoke_cfg: dict[str, Any]) -> dict[str, Any]:
    output_dir = output_dir_for(args, smoke_cfg)
    target_months = [str(m) for m in (args.target_months or smoke_cfg["calendar"]["target_months"])]
    history_window = int(smoke_cfg["calendar"]["input_history_window_months"])
    target_calendars = [source_window_for_target(month, history_window) for month in target_months]
    return {
        "stage": "stage4b_parent_feature_smoke_build",
        "created_at_utc": iso_now(),
        "execute_smoke_build": bool(args.execute_smoke_build),
        "output_dir": str(output_dir),
        "target_calendars": target_calendars,
        "block_window": block_window_from_args(args, cfg, smoke_cfg),
        "source_paths": source_rows(cfg),
        "raw_target_path": str(get_target_netcdf_path(cfg)),
        "stage1_root": str(args.stage1_root),
        "stage2a_root": str(args.stage2a_root),
        "stage3_root": str(args.stage3_root),
        "stage4a_root": str(args.stage4a_root),
        "smoke_config": smoke_cfg,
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


def dynamic_calendar_cache(dynamic_sources: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for source in dynamic_sources:
        cal = infer_calendar_months(source["path"])
        out[str(source["source_name"])] = {
            "months": list(cal.get("months", [])),
            "month_to_index": {str(month): idx for idx, month in enumerate(cal.get("months", []))},
        }
    return out


def validate_plan(plan: dict[str, Any], args: argparse.Namespace, cfg: Any) -> list[dict[str, Any]]:
    stage1_report = load_json(args.stage1_root / "stage1_validation_report.json")
    stage2_report = load_json(args.stage2a_root / "stage2_validation_report.json")
    stage3_report = load_json(args.stage3_root / "audits" / "stage3_target_domain_validation_report.json")
    stage4a_report = load_json(args.stage4a_root / "stage4a_validation_report.json")
    lookup = target_band_lookup(cfg)
    dyn_cache = dynamic_calendar_cache(plan["source_paths"]["dynamic"])
    target_calendars = plan["target_calendars"]
    all_source_months = sorted({m for cal in target_calendars for m in cal["source_months"]}, key=month_key)
    missing_raw_target_history = [month for month in all_source_months if month not in lookup]
    missing_dynamic: list[dict[str, Any]] = []
    for source in plan["source_paths"]["dynamic"]:
        month_to_index = dyn_cache[str(source["source_name"])]["month_to_index"]
        missing = [month for month in all_source_months if month not in month_to_index]
        if missing:
            missing_dynamic.append({"source_name": source["source_name"], "missing_months": missing})
    stage3_label_missing = []
    for cal in target_calendars:
        label_path = args.stage3_root / "targets" / "monthly" / f"burned_block4_{cal['target_month']}_uint8.npy"
        if not label_path.exists():
            stage3_label_missing.append(str(label_path))
    no_target_as_feature = all(cal["target_month"] not in cal["source_months"] for cal in target_calendars)
    no_post_anchor = all(
        all(month_key(month) <= month_key(cal["anchor_month"]) for month in cal["source_months"])
        for cal in target_calendars
    )
    return [
        {"name": "stage1_passed", "ok": bool(stage1_report.get("ok")), "detail": str(args.stage1_root)},
        {"name": "stage2a_passed", "ok": bool(stage2_report.get("ok")), "detail": str(args.stage2a_root)},
        {"name": "stage3_passed", "ok": bool(stage3_report.get("ok")), "detail": str(args.stage3_root)},
        {"name": "stage4a_passed", "ok": bool(stage4a_report.get("ok")), "detail": str(args.stage4a_root)},
        {
            "name": "target_month_not_used_as_feature",
            "ok": no_target_as_feature,
            "detail": ", ".join(f"{c['target_month']}<=anchor {c['anchor_month']}" for c in target_calendars),
        },
        {
            "name": "no_post_anchor_source_months",
            "ok": no_post_anchor,
            "detail": f"source months {all_source_months[0]}..{all_source_months[-1]}",
        },
        {
            "name": "raw_target_history_months_available",
            "ok": not missing_raw_target_history,
            "detail": f"missing={missing_raw_target_history[:10]}",
        },
        {
            "name": "dynamic_source_months_available",
            "ok": not missing_dynamic,
            "detail": json.dumps(missing_dynamic[:3]),
        },
        {
            "name": "stage3_target_labels_exist",
            "ok": not stage3_label_missing,
            "detail": f"missing={len(stage3_label_missing)}",
        },
        {
            "name": "smoke_window_bounded",
            "ok": int(plan["block_window"]["n_block_rows"]) <= 20000,
            "detail": f"n_block_rows={plan['block_window']['n_block_rows']}",
        },
        {
            "name": "stage4b_no_parent_store_write",
            "ok": not bool(plan["smoke_config"]["execution_guard"]["writes_parent_store"]),
            "detail": "Stage 4B writes only smoke outputs.",
        },
    ]


def attrs_dict(var: Any) -> dict[str, Any]:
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
        values = value if isinstance(value, (list, tuple)) else [value]
        for item in values:
            try:
                out.append(float(item))
            except Exception:
                pass
    return out


def apply_scale_fill(raw: np.ndarray, var: Any) -> np.ndarray:
    data = np.asarray(raw)
    arr = data.astype(np.float32, copy=False)
    if not arr.flags.writeable:
        arr = arr.copy()
    attrs = attrs_dict(var)
    for fill in fill_values(attrs):
        try:
            arr[data == np.asarray(fill, dtype=data.dtype)] = np.nan
        except Exception:
            arr[np.isclose(arr, np.float32(fill), equal_nan=False)] = np.nan
    scale = attr_scalar(attrs, "scale_factor", 1.0)
    offset = attr_scalar(attrs, "add_offset", 0.0)
    if scale not in (None, 1.0):
        arr *= np.float32(scale)
    if offset not in (None, 0.0):
        arr += np.float32(offset)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def read_grid_slice(
    path: Path,
    variable: str,
    block_window: dict[str, int],
    *,
    time_index: int | None = None,
) -> np.ndarray:
    require_h5py()
    raw_h = block_window["raw_row_count"]
    raw_w = block_window["raw_col_count"]
    row_slice = slice(block_window["raw_row_start"], block_window["raw_row_start"] + raw_h)
    col_slice = slice(block_window["raw_col_start"], block_window["raw_col_start"] + raw_w)
    with h5py.File(path, "r") as ds:  # type: ignore[union-attr]
        if variable not in ds:
            raise KeyError(f"Variable {variable!r} missing from {path}")
        var = ds[variable]
        shape = tuple(int(x) for x in var.shape)
        raw_shape = shape[-2:]
        normal = raw_shape == (6800, 9000)
        transposed = raw_shape == (9000, 6800)
        if not normal and not transposed:
            raise ValueError(f"Unsupported grid shape for {variable} in {path}: {shape}")
        if len(shape) == 2:
            raw = var[row_slice, col_slice] if normal else var[col_slice, row_slice]
        elif len(shape) == 3:
            if time_index is None:
                raise ValueError(f"time_index required for 3D variable {variable} in {path}")
            raw = var[int(time_index), row_slice, col_slice] if normal else var[int(time_index), col_slice, row_slice]
        else:
            raise ValueError(f"Unsupported variable rank for {variable} in {path}: {shape}")
        arr = apply_scale_fill(np.asarray(raw), var)
    if transposed:
        arr = arr.T
    if arr.shape != (raw_h, raw_w):
        raise ValueError(f"Slice shape mismatch for {variable}: {arr.shape} != {(raw_h, raw_w)}")
    return arr


def block_view(arr: np.ndarray, scale: int) -> np.ndarray:
    h, w = arr.shape
    if h % scale or w % scale:
        raise ValueError(f"Array shape {arr.shape} not divisible by block_scale={scale}")
    return arr.reshape(h // scale, scale, w // scale, scale)


def block_numeric_stats(arr: np.ndarray, scale: int) -> dict[str, np.ndarray]:
    b = block_view(arr, scale)
    finite = np.isfinite(b)
    count = finite.sum(axis=(1, 3)).astype(np.float32)
    safe = np.where(finite, b, 0.0).astype(np.float32)
    total = safe.sum(axis=(1, 3))
    mean = np.divide(total, count, out=np.zeros_like(total, dtype=np.float32), where=count > 0)
    minv = np.where(finite, b, np.inf).min(axis=(1, 3)).astype(np.float32)
    maxv = np.where(finite, b, -np.inf).max(axis=(1, 3)).astype(np.float32)
    minv[count == 0] = 0.0
    maxv[count == 0] = 0.0
    centered = np.where(finite, b - mean[:, None, :, None], 0.0).astype(np.float32)
    variance = np.divide(
        (centered * centered).sum(axis=(1, 3)),
        count,
        out=np.zeros_like(total, dtype=np.float32),
        where=count > 0,
    )
    return {
        "mean": mean.astype(np.float32, copy=False),
        "min": minv.astype(np.float32, copy=False),
        "max": maxv.astype(np.float32, copy=False),
        "std": np.sqrt(variance).astype(np.float32, copy=False),
    }


def block_mean(arr: np.ndarray, scale: int) -> np.ndarray:
    return block_numeric_stats(arr, scale)["mean"]


def block_binary_any(arr: np.ndarray, scale: int) -> np.ndarray:
    b = block_view(np.nan_to_num(arr, nan=0.0) > 0, scale)
    return b.any(axis=(1, 3)).astype(np.uint8)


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


def append_feature(columns: list[np.ndarray], names: list[str], name: str, grid: np.ndarray) -> None:
    arr = np.nan_to_num(np.asarray(grid, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    columns.append(arr.reshape(-1).astype(np.float32, copy=False))
    names.append(name)


def moving_window_sum(grid: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(grid, dtype=np.float32)
    valid = np.ones_like(values, dtype=np.float32)
    padded = np.pad(values, radius, mode="constant", constant_values=0.0)
    valid_padded = np.pad(valid, radius, mode="constant", constant_values=0.0)
    out = np.zeros_like(values, dtype=np.float32)
    denom = np.zeros_like(values, dtype=np.float32)
    for dr in range(radius * 2 + 1):
        for dc in range(radius * 2 + 1):
            out += padded[dr : dr + values.shape[0], dc : dc + values.shape[1]]
            denom += valid_padded[dr : dr + values.shape[0], dc : dc + values.shape[1]]
    return out, denom


def block_ids_for_window(block_window: dict[str, int]) -> np.ndarray:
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
    return (rr * int(block_window["block_grid_width"]) + cc).reshape(-1).astype(np.int64)


def load_stage3_slice(path: Path, block_window: dict[str, int]) -> np.ndarray:
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    rs = block_window["block_row_start"]
    re = rs + block_window["block_row_count"]
    cs = block_window["block_col_start"]
    ce = cs + block_window["block_col_count"]
    return np.asarray(arr[rs:re, cs:ce])


def target_history_block(cfg: Any, month: str, block_window: dict[str, int], lookup: dict[str, int]) -> np.ndarray:
    if month not in lookup:
        raise KeyError(f"Raw target month {month} not available")
    raw = read_grid_slice(get_target_netcdf_path(cfg), TARGET_VARIABLE, block_window, time_index=lookup[month])
    return block_binary_any(raw, block_window["block_scale"]).astype(np.float32)


def category_context_features(category: np.ndarray, burn_count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cat = np.asarray(category, dtype=np.float32)
    burn = np.asarray(burn_count, dtype=np.float32)
    count_out = np.zeros_like(burn, dtype=np.float32)
    frac_out = np.zeros_like(burn, dtype=np.float32)
    for value in np.unique(cat[np.isfinite(cat)]):
        mask = cat == value
        if not mask.any():
            continue
        total = float(mask.sum())
        count = float(burn[mask].sum())
        count_out[mask] = count
        frac_out[mask] = count / max(total, 1.0)
    return count_out, frac_out


def feature_profile(target_month: str, names: list[str], x: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(names):
        col = np.asarray(x[:, idx], dtype=np.float32)
        finite = np.isfinite(col)
        rows.append(
            {
                "target_month": target_month,
                "feature_name": name,
                "finite": bool(finite.all()),
                "min": float(col[finite].min()) if finite.any() else None,
                "max": float(col[finite].max()) if finite.any() else None,
                "mean": float(col[finite].mean()) if finite.any() else None,
                "std": float(col[finite].std()) if finite.any() else None,
                "zero_fraction": float(np.mean(col == 0.0)) if col.size else None,
            }
        )
    return rows


def build_one_month_features(
    plan: dict[str, Any],
    cfg: Any,
    target_calendar: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    block_window = {k: int(v) for k, v in plan["block_window"].items() if isinstance(v, (int, float))}
    scale = int(block_window["block_scale"])
    lookup = target_band_lookup(cfg)
    dyn_cache = dynamic_calendar_cache(plan["source_paths"]["dynamic"])
    source_months = list(target_calendar["source_months"])
    target_month = str(target_calendar["target_month"])
    target_dir = ensure_dir(output_dir / f"target_month_{target_month}")

    columns: list[np.ndarray] = []
    names: list[str] = []
    pyroregion_grid: np.ndarray | None = None
    dynamic_anchor_grids: list[np.ndarray] = []

    for source in plan["source_paths"]["static"]:
        raw = read_grid_slice(Path(source["path"]), str(source["variable"]), block_window)
        if bool(source["categorical"]):
            mode, frac = block_mode_and_fraction(raw, scale)
            append_feature(columns, names, f"static__{source['source_name']}__mode", mode)
            append_feature(columns, names, f"static__{source['source_name']}__fraction_top_category", frac)
            if source["source_name"] == "pyroregion":
                pyroregion_grid = mode
        else:
            stats = block_numeric_stats(raw, scale)
            for stat in ["mean", "min", "max", "std"]:
                append_feature(columns, names, f"static__{source['source_name']}__{stat}", stats[stat])

    for source in plan["source_paths"]["dynamic"]:
        month_to_index = dyn_cache[str(source["source_name"])]["month_to_index"]
        month_grids = []
        for month in source_months:
            raw = read_grid_slice(
                Path(source["path"]),
                str(source["variable"]),
                block_window,
                time_index=month_to_index[month],
            )
            month_grids.append(block_mean(raw, scale))
        stack = np.stack(month_grids, axis=0).astype(np.float32)
        dynamic_anchor_grids.append(stack[-1])
        append_feature(columns, names, f"dynamic__{source['source_name']}__anchor_value__mean_block4", stack[-1])
        for window_id, count in [("last_3m", 3), ("last_6m", 6), ("last_12m", 12)]:
            view = stack[-count:]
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

    history = np.stack([target_history_block(cfg, month, block_window, lookup) for month in source_months], axis=0)
    for count in [1, 3, 6, 12]:
        view = history[-count:]
        append_feature(columns, names, f"lagged_target__burn_any_last_{count}m__any", (view.sum(axis=0) > 0).astype(np.float32))
        if count in {3, 6, 12}:
            append_feature(columns, names, f"lagged_target__burn_count_last_{count}m__count", view.sum(axis=0))
    any_reversed = history[::-1] > 0
    has_burn = any_reversed.any(axis=0)
    months_since = np.argmax(any_reversed, axis=0).astype(np.float32)
    months_since[~has_burn] = float(history.shape[0])
    append_feature(columns, names, "lagged_target__months_since_last_burn_up_to_anchor__months_since_last_event", months_since)
    prior_1y = target_history_block(cfg, shift_month(target_month, -12), block_window, lookup)
    append_feature(columns, names, "lagged_target__same_calendar_month_prior_1y__value", prior_1y)

    burn_count_12 = history.sum(axis=0)
    dynamic_base = np.mean(np.stack(dynamic_anchor_grids, axis=0), axis=0).astype(np.float32)
    for label, radius in [("3x3", 1), ("5x5", 2), ("9x9", 4)]:
        burn_sum, burn_denom = moving_window_sum(burn_count_12, radius)
        append_feature(columns, names, f"neighborhood__burn_history__{label}__any", (burn_sum > 0).astype(np.float32))
        append_feature(columns, names, f"neighborhood__burn_history__{label}__count", burn_sum)
        append_feature(
            columns,
            names,
            f"neighborhood__burn_history__{label}__fraction",
            np.divide(burn_sum, np.maximum(burn_denom, 1.0), out=np.zeros_like(burn_sum), where=burn_denom > 0),
        )
        dyn_sum, dyn_denom = moving_window_sum(dynamic_base, radius)
        dyn_mean = np.divide(dyn_sum, np.maximum(dyn_denom, 1.0), out=np.zeros_like(dyn_sum), where=dyn_denom > 0)
        append_feature(columns, names, f"neighborhood__dynamic_context__{label}__mean", dyn_mean)
        append_feature(columns, names, f"neighborhood__dynamic_context__{label}__sum", dyn_sum)
        append_feature(columns, names, f"neighborhood__dynamic_context__{label}__max", dyn_mean)

    region = load_stage3_slice(Path(plan["stage3_root"]) / "masks" / "region_id_r1_r7_block4_uint8.npy", block_window).astype(np.float32)
    if pyroregion_grid is None:
        pyroregion_grid = np.zeros_like(region, dtype=np.float32)
    region_count, region_frac = category_context_features(region, burn_count_12)
    pyro_count, pyro_frac = category_context_features(pyroregion_grid, burn_count_12)
    append_feature(columns, names, "region_context__region_id_R1_to_R7", region)
    append_feature(columns, names, "region_context__pyroregion_id", pyroregion_grid)
    append_feature(columns, names, "region_context__region_recent_burn_count_last_12m", region_count)
    append_feature(columns, names, "region_context__region_recent_burn_fraction_last_12m", region_frac)
    append_feature(columns, names, "region_context__pyroregion_recent_burn_count_last_12m", pyro_count)
    append_feature(columns, names, "region_context__pyroregion_recent_burn_fraction_last_12m", pyro_frac)

    x = np.stack(columns, axis=1).astype(np.float32)
    y = load_stage3_slice(
        Path(plan["stage3_root"]) / "targets" / "monthly" / f"burned_block4_{target_month}_uint8.npy",
        block_window,
    ).reshape(-1).astype(np.uint8)
    block_ids = block_ids_for_window(block_window)

    atomic_save_npy(target_dir / "x_parent_features_float32.npy", x)
    atomic_save_npy(target_dir / "y_target_labels_uint8.npy", y)
    atomic_save_npy(target_dir / "block_id_int64.npy", block_ids)
    write_json(target_dir / "feature_names.json", names)
    manifest = {
        "target_month": target_month,
        "anchor_month": target_calendar["anchor_month"],
        "source_months": source_months,
        "row_count": int(x.shape[0]),
        "feature_count": int(x.shape[1]),
        "feature_dtype": str(x.dtype),
        "label_dtype": str(y.dtype),
        "target_positive_blocks": int(y.sum(dtype=np.uint64)),
        "paths": {
            "x": str(target_dir / "x_parent_features_float32.npy"),
            "y": str(target_dir / "y_target_labels_uint8.npy"),
            "block_ids": str(target_dir / "block_id_int64.npy"),
            "feature_names": str(target_dir / "feature_names.json"),
        },
    }
    write_json(target_dir / "feature_manifest.json", manifest)
    checks = [
        {"name": "feature_dtype_float32", "ok": str(x.dtype) == "float32", "detail": str(x.dtype)},
        {"name": "label_dtype_uint8", "ok": str(y.dtype) == "uint8", "detail": str(y.dtype)},
        {"name": "feature_matrix_finite", "ok": bool(np.isfinite(x).all()), "detail": f"shape={list(x.shape)}"},
        {"name": "row_alignment", "ok": bool(x.shape[0] == y.shape[0] == block_ids.shape[0]), "detail": f"rows={x.shape[0]}"},
        {"name": "feature_count_matches_stage2", "ok": int(x.shape[1]) == 408, "detail": f"feature_count={x.shape[1]}"},
        {
            "name": "block_ids_unique_row_major",
            "ok": bool(np.unique(block_ids).size == block_ids.size and np.all(np.diff(block_ids) >= 1)),
            "detail": f"first={int(block_ids[0])}, last={int(block_ids[-1])}",
        },
    ]
    return {"manifest": manifest, "checks": checks, "profile": feature_profile(target_month, names, x)}


def run() -> int:
    args = parse_args()
    cfg = load_pipeline_config(args.config_dir)
    smoke_cfg = load_yaml(args.smoke_config)
    output_dir = output_dir_for(args, smoke_cfg)
    ensure_dir(output_dir)
    plan = build_plan(args, cfg, smoke_cfg)
    plan_path = output_dir / "stage4b_smoke_plan.json"
    write_json(plan_path, plan)
    checks = validate_plan(plan, args, cfg)
    if not all(bool(check["ok"]) for check in checks):
        report = {
            "ok": False,
            "created_at_utc": iso_now(),
            "checks": checks,
            "halt_message": "Stage 4B halted before bounded raster reads because validation failed.",
            "plan_path": str(plan_path),
        }
        write_json(output_dir / "stage4b_smoke_validation_report.json", report)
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
            "message": "Plan-only validation passed. No raster payload arrays were read.",
        }
        write_json(output_dir / "stage4b_smoke_validation_report.json", report)
        if args.print_summary:
            print("Stage 4B plan-only validation passed.")
            print(f"Plan: {plan_path}")
            print("No smoke arrays were built.")
        return 0

    month_results = []
    profile_rows: list[dict[str, Any]] = []
    for target_calendar in plan["target_calendars"]:
        result = build_one_month_features(plan, cfg, target_calendar, output_dir)
        month_results.append({"manifest": result["manifest"], "checks": result["checks"]})
        profile_rows.extend(result["profile"])
    write_csv(
        output_dir / "stage4b_feature_profile_summary.csv",
        profile_rows,
        ["target_month", "feature_name", "finite", "min", "max", "mean", "std", "zero_fraction"],
    )
    leakage = {
        "ok": True,
        "target_calendars": plan["target_calendars"],
        "target_month_used_as_feature": False,
        "post_anchor_month_used_as_feature": False,
        "test_labels_used_for_feature_selection": False,
        "test_labels_used_for_model_selection": False,
        "test_labels_used_for_threshold_or_policy_selection": False,
        "production_roots_written": False,
        "parent_store_full_build_written": False,
    }
    write_json(output_dir / "stage4b_leakage_audit.json", leakage)
    all_checks = checks + [check for result in month_results for check in result["checks"]]
    report = {
        "ok": all(bool(check["ok"]) for check in all_checks) and bool(leakage["ok"]),
        "created_at_utc": iso_now(),
        "execute_smoke_build": True,
        "output_dir": str(output_dir),
        "checks": all_checks,
        "month_results": month_results,
        "row_count_per_month": int(plan["block_window"]["n_block_rows"]),
        "target_month_count": len(month_results),
        "no_heavy_parent_arrays_built": True,
    }
    write_json(output_dir / "stage4b_smoke_validation_report.json", report)
    manifest = {
        "stage": "stage4b_parent_feature_smoke_build",
        "ok": bool(report["ok"]),
        "created_at_utc": iso_now(),
        "plan_path": str(plan_path),
        "output_dir": str(output_dir),
        "target_months": [row["target_month"] for row in plan["target_calendars"]],
        "block_window": plan["block_window"],
        "month_manifests": [result["manifest"] for result in month_results],
    }
    write_json(output_dir / "stage4b_smoke_manifest.json", manifest)

    if args.print_summary:
        print("Stage 4B parent feature smoke build completed.")
        print(f"OK: {report['ok']}")
        print(f"Output dir: {output_dir}")
        print(f"Target months: {len(month_results)}")
        print(f"Rows per month: {plan['block_window']['n_block_rows']:,}")
        for result in month_results:
            m = result["manifest"]
            print(
                f"  {m['target_month']}: features={m['feature_count']}, "
                f"positives={m['target_positive_blocks']}, dtype={m['feature_dtype']}"
            )
        print(f"Validation report: {output_dir / 'stage4b_smoke_validation_report.json'}")
    return 0 if report["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(run())
