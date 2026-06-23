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
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from wildfire_pipeline.io_utils import ensure_dir
from wildfire_pipeline.netcdf_utils import infer_calendar_months
from wildfire_pipeline.static_catalog import STATIC_SOURCES
from wildfire_pipeline.target_cube import TARGET_VARIABLE, get_target_netcdf_path, read_target_calendar


RAW_SHAPE = (6800, 9000)
BLOCK_SHAPE = (1700, 2250)
BLOCK_SCALE = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 4C full canonical parent feature-store builder. Default mode is plan-only. "
            "Heavy writes require --execute-parent-feature-build and --allow-heavy-feature-rebuild."
        )
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--stage4c-config", type=Path, default=Path("configs/stage4c_parent_feature_build.yaml"))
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
        "--stage4b-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs"))
        / "canonical_monthly_feature_store_v2"
        / "stage4b_smoke_build",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs")),
    )
    parser.add_argument("--target-months", nargs="+", default=None, help="Optional YYYY-MM subset for controlled builds.")
    parser.add_argument("--execute-parent-feature-build", action="store_true")
    parser.add_argument("--allow-heavy-feature-rebuild", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Recompute requested outputs instead of skipping files that already exist.",
    )
    parser.add_argument("--source-workers", type=int, default=None)
    parser.add_argument("--month-workers", type=int, default=None)
    parser.add_argument("--profile-sample-rows", type=int, default=50000)
    parser.add_argument("--build-static", action="store_true")
    parser.add_argument("--build-dynamic-cache", action="store_true")
    parser.add_argument("--build-burn-history-cache", action="store_true")
    parser.add_argument("--build-monthly-features", action="store_true")
    parser.add_argument("--write-drift-profiles", action="store_true")
    parser.add_argument("--all-build-steps", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--require-built", action="store_true")
    parser.add_argument("--write-plan", action="store_true")
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


def require_yaml() -> None:
    if yaml is None:
        raise RuntimeError("PyYAML is required")


def require_h5py() -> None:
    if h5py is None:
        raise RuntimeError("h5py is required")


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> Path:
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def atomic_save_npy(path: Path, arr: np.ndarray) -> Path:
    ensure_dir(path.parent)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, arr, allow_pickle=False)
    os.replace(tmp, path)
    return path


def atomic_memmap(path: Path, shape: tuple[int, ...], dtype: str | np.dtype) -> tuple[np.memmap, Path]:
    ensure_dir(path.parent)
    tmp = path.with_name(f".{path.name}.building")
    if tmp.exists():
        tmp.unlink()
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=shape)
    return arr, tmp


def finalize_memmap(arr: np.memmap, tmp: Path, path: Path) -> Path:
    arr.flush()
    del arr
    os.replace(tmp, path)
    return path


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
    return [key_month(key) for key in range(month_key(start), month_key(end) + 1)]


def split_for_month(yyyymm: str, cal: dict[str, Any]) -> str:
    key = month_key(yyyymm)
    train0, train1 = cal["train_target_months"]
    cal0, cal1 = cal["calibration_target_months"]
    test0, test1 = cal["test_target_months_reporting_only"]
    if month_key(train0) <= key <= month_key(train1):
        return "train"
    if month_key(cal0) <= key <= month_key(cal1):
        return "calibration"
    if month_key(test0) <= key <= month_key(test1):
        return "test_reporting_only"
    return "outside_contract"


def source_window_for_target(target_month: str, cfg: dict[str, Any]) -> dict[str, Any]:
    cal = cfg["calendar"]
    anchor = shift_month(target_month, -3)
    start = shift_month(anchor, -int(cal["max_lookback_months_from_anchor"]))
    return {
        "target_month": target_month,
        "split": split_for_month(target_month, cal),
        "anchor_month": anchor,
        "source_window_start": start,
        "source_window_end": anchor,
        "source_months": month_range(start, anchor),
    }


def target_months_from_args(args: argparse.Namespace, cfg: dict[str, Any]) -> list[str]:
    if args.target_months:
        return [str(month) for month in args.target_months]
    start, end = cfg["calendar"]["target_months"]
    return month_range(start, end)


def root_dir(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    return args.output_root / str(cfg["store"]["root_name"])


def static_dir(root: Path) -> Path:
    return root / "parent_arrays" / "static"


def dynamic_cache_dir(root: Path, source: str) -> Path:
    return root / "parent_arrays" / "source_month_cache" / "dynamic" / source


def burn_cache_dir(root: Path) -> Path:
    return root / "parent_arrays" / "source_month_cache" / "burn_history"


def monthly_dir(root: Path, target_month: str) -> Path:
    return root / "parent_arrays" / "monthly" / f"target_month_{target_month}"


def audits_dir(root: Path) -> Path:
    return root / "stage4c_audits"


def drift_dir(root: Path) -> Path:
    return root / "drift_profiles"


def dynamic_cache_path(root: Path, source: str, month: str) -> Path:
    return dynamic_cache_dir(root, source) / f"{month}_block_mean_float32.npy"


def burn_cache_path(root: Path, month: str) -> Path:
    return burn_cache_dir(root) / f"burned_block4_{month}_uint8.npy"


def monthly_x_path(root: Path, target_month: str) -> Path:
    return monthly_dir(root, target_month) / "x_monthly_features_float32.npy"


def monthly_y_path(root: Path, target_month: str) -> Path:
    return monthly_dir(root, target_month) / "y_target_labels_uint8.npy"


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


def read_grid(path: Path, variable: str, *, time_index: int | None = None) -> np.ndarray:
    require_h5py()
    with h5py.File(path, "r") as ds:  # type: ignore[union-attr]
        if variable not in ds:
            raise KeyError(f"Variable {variable!r} missing from {path}")
        var = ds[variable]
        shape = tuple(int(v) for v in var.shape)
        raw_shape = shape[-2:]
        normal = raw_shape == RAW_SHAPE
        transposed = raw_shape == tuple(reversed(RAW_SHAPE))
        if not normal and not transposed:
            raise ValueError(f"Unsupported grid shape {shape} for {variable} in {path}")
        if len(shape) == 2:
            raw = var[:, :]
        elif len(shape) == 3:
            if time_index is None:
                raise ValueError(f"time_index required for {variable} in {path}")
            raw = var[int(time_index), :, :]
        else:
            raise ValueError(f"Unsupported rank {shape} for {variable} in {path}")
        arr = apply_scale_fill(np.asarray(raw), var)
    if transposed:
        arr = arr.T
    if arr.shape != RAW_SHAPE:
        raise ValueError(f"Grid shape mismatch after orientation normalization: {arr.shape}")
    return arr


def block_view(arr: np.ndarray) -> np.ndarray:
    return arr.reshape(BLOCK_SHAPE[0], BLOCK_SCALE, BLOCK_SHAPE[1], BLOCK_SCALE)


def block_numeric_stats(arr: np.ndarray) -> dict[str, np.ndarray]:
    b = block_view(arr)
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


def block_mean(arr: np.ndarray) -> np.ndarray:
    return block_numeric_stats(arr)["mean"]


def block_binary_any(arr: np.ndarray) -> np.ndarray:
    return block_view(np.nan_to_num(arr, nan=0.0) > 0).any(axis=(1, 3)).astype(np.uint8)


def block_mode_fraction(arr: np.ndarray, max_categories: int = 512) -> tuple[np.ndarray, np.ndarray]:
    b = block_view(arr)
    valid = np.isfinite(b)
    filled = np.where(valid, b, np.nan).astype(np.float32)
    unique = np.unique(filled[np.isfinite(filled)])
    if unique.size > max_categories:
        first = np.nan_to_num(filled[:, 0, :, 0], nan=0.0).astype(np.float32)
        fraction = valid.mean(axis=(1, 3)).astype(np.float32)
        return first, fraction
    best_count = np.zeros(BLOCK_SHAPE, dtype=np.uint8)
    mode = np.zeros(BLOCK_SHAPE, dtype=np.float32)
    for value in unique:
        count = (filled == value).sum(axis=(1, 3)).astype(np.uint8)
        take = count > best_count
        mode[take] = np.float32(value)
        best_count[take] = count[take]
    denom = valid.sum(axis=(1, 3)).astype(np.float32)
    fraction = np.divide(best_count.astype(np.float32), denom, out=np.zeros(BLOCK_SHAPE, dtype=np.float32), where=denom > 0)
    return mode, fraction


def box_sum(values: np.ndarray, radius: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    padded = np.pad(arr, ((radius, radius), (radius, radius)), mode="constant", constant_values=0.0)
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    integral = integral.cumsum(axis=0, dtype=np.float64).cumsum(axis=1, dtype=np.float64)
    size = radius * 2 + 1
    out = (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    )
    return out.astype(np.float32, copy=False)


def box_max(values: np.ndarray, radius: int) -> np.ndarray:
    try:
        from scipy.ndimage import maximum_filter  # type: ignore

        return maximum_filter(np.asarray(values, dtype=np.float32), size=radius * 2 + 1, mode="constant", cval=0.0).astype(np.float32)
    except Exception:
        arr = np.asarray(values, dtype=np.float32)
        padded = np.pad(arr, ((radius, radius), (radius, radius)), mode="constant", constant_values=0.0)
        out = np.zeros_like(arr, dtype=np.float32)
        for dr in range(radius * 2 + 1):
            for dc in range(radius * 2 + 1):
                out = np.maximum(out, padded[dr : dr + arr.shape[0], dc : dc + arr.shape[1]])
        return out


def target_lookup(cfg: Any) -> dict[str, int]:
    return {str(row.yyyymm): int(row.band_index) for row in read_target_calendar(cfg).itertuples(index=False)}


def dynamic_calendar_cache(raw_root: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, relative, variable, _expected, family in DYNAMIC_SOURCES:
        path = raw_root / relative
        cal = infer_calendar_months(path)
        out[name] = {
            "path": str(path),
            "relative_file": relative,
            "variable": variable,
            "family": family,
            "months": list(cal.get("months", [])),
            "month_to_index": {str(month): idx for idx, month in enumerate(cal.get("months", []))},
        }
    return out


def source_rows(raw_root: Path) -> dict[str, Any]:
    return {
        "static": [
            {"source_name": n, "path": str(raw_root / r), "relative_file": r, "variable": v, "categorical": bool(c)}
            for n, r, v, c in STATIC_SOURCES
        ],
        "dynamic": [
            {"source_name": n, "path": str(raw_root / r), "relative_file": r, "variable": v, "family": f}
            for n, r, v, _e, f in DYNAMIC_SOURCES
        ],
    }


def load_domain_bundle(stage3_root: Path) -> dict[str, np.ndarray]:
    domain = np.load(stage3_root / "masks" / "domain_mask_block4_uint8.npy", mmap_mode="r", allow_pickle=False)
    region = np.load(stage3_root / "masks" / "region_id_r1_r7_block4_uint8.npy", mmap_mode="r", allow_pickle=False)
    block_id = np.load(stage3_root / "metadata" / "block_id_int64.npy", mmap_mode="r", allow_pickle=False).reshape(BLOCK_SHAPE)
    block_row = np.load(stage3_root / "metadata" / "block_row_uint16.npy", mmap_mode="r", allow_pickle=False).reshape(BLOCK_SHAPE)
    block_col = np.load(stage3_root / "metadata" / "block_col_uint16.npy", mmap_mode="r", allow_pickle=False).reshape(BLOCK_SHAPE)
    mask = np.asarray(domain > 0)
    return {
        "domain": np.asarray(domain),
        "mask": mask,
        "region": np.asarray(region),
        "block_id": np.asarray(block_id),
        "block_row": np.asarray(block_row),
        "block_col": np.asarray(block_col),
    }


def profile_vector(name: str, values: np.ndarray, target_month: str | None = None) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(arr)
    return {
        "target_month": target_month or "",
        "feature_name": name,
        "finite": bool(finite.all()),
        "count": int(arr.size),
        "mean": float(arr[finite].mean()) if finite.any() else None,
        "std": float(arr[finite].std()) if finite.any() else None,
        "min": float(arr[finite].min()) if finite.any() else None,
        "p01": float(np.quantile(arr[finite], 0.01)) if finite.any() else None,
        "p50": float(np.quantile(arr[finite], 0.50)) if finite.any() else None,
        "p99": float(np.quantile(arr[finite], 0.99)) if finite.any() else None,
        "max": float(arr[finite].max()) if finite.any() else None,
        "zero_fraction": float(np.mean(arr == 0.0)) if arr.size else None,
    }


def build_static_features(root: Path, cfg: Any, stage3_root: Path, force: bool) -> dict[str, Any]:
    out_dir = ensure_dir(static_dir(root))
    x_path = out_dir / "x_static_features_float32.npy"
    if x_path.exists() and not force:
        names = json.loads((out_dir / "static_feature_names.json").read_text(encoding="utf-8"))
        return {"reused": True, "path": str(x_path), "feature_count": len(names)}

    raw = Path(str(cfg.global_config["paths"]["raw_data_root"]))
    bundle = load_domain_bundle(stage3_root)
    mask = bundle["mask"]
    domain_count = int(mask.sum(dtype=np.uint64))
    names: list[str] = []
    profile: list[dict[str, Any]] = []
    x, tmp = atomic_memmap(x_path, (domain_count, 52), np.float32)
    col = 0
    pyroregion_grid = np.zeros(BLOCK_SHAPE, dtype=np.float32)

    for source_name, relative, variable, categorical in STATIC_SOURCES:
        grid = read_grid(raw / relative, variable)
        if categorical:
            mode, fraction = block_mode_fraction(grid)
            for suffix, feature_grid in [("mode", mode), ("fraction_top_category", fraction)]:
                values = np.nan_to_num(feature_grid[mask], nan=0.0).astype(np.float32)
                x[:, col] = values
                name = f"static__{source_name}__{suffix}"
                names.append(name)
                profile.append(profile_vector(name, values))
                col += 1
            if source_name == "pyroregion":
                pyroregion_grid = mode.astype(np.float32, copy=False)
        else:
            stats = block_numeric_stats(grid)
            for suffix in ["mean", "min", "max", "std"]:
                values = np.nan_to_num(stats[suffix][mask], nan=0.0).astype(np.float32)
                x[:, col] = values
                name = f"static__{source_name}__{suffix}"
                names.append(name)
                profile.append(profile_vector(name, values))
                col += 1

    if col != 52:
        raise RuntimeError(f"Expected 52 static features, wrote {col}")
    finalize_memmap(x, tmp, x_path)
    atomic_save_npy(out_dir / "domain_block_id_int64.npy", bundle["block_id"][mask].astype(np.int64))
    atomic_save_npy(out_dir / "domain_block_row_uint16.npy", bundle["block_row"][mask].astype(np.uint16))
    atomic_save_npy(out_dir / "domain_block_col_uint16.npy", bundle["block_col"][mask].astype(np.uint16))
    atomic_save_npy(out_dir / "domain_region_id_uint8.npy", bundle["region"][mask].astype(np.uint8))
    atomic_save_npy(out_dir / "pyroregion_mode_block4_float32.npy", pyroregion_grid.astype(np.float32))
    write_json(out_dir / "static_feature_names.json", names)
    write_csv(out_dir / "static_feature_profile_summary.csv", profile, list(profile[0]))
    manifest = {
        "created_at_utc": iso_now(),
        "feature_count": len(names),
        "row_count": domain_count,
        "dtype": "float32",
        "paths": {
            "x_static": str(x_path),
            "feature_names": str(out_dir / "static_feature_names.json"),
            "domain_block_ids": str(out_dir / "domain_block_id_int64.npy"),
            "domain_region_ids": str(out_dir / "domain_region_id_uint8.npy"),
            "pyroregion_grid": str(out_dir / "pyroregion_mode_block4_float32.npy"),
        },
    }
    write_json(out_dir / "static_feature_manifest.json", manifest)
    return {"reused": False, **manifest}


def build_dynamic_cache_one(task: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    target = Path(task["target"])
    if target.exists() and not bool(task["force"]):
        return {"source_name": task["source_name"], "month": task["month"], "path": str(target), "reused": True}
    grid = read_grid(Path(task["path"]), str(task["variable"]), time_index=int(task["time_index"]))
    block = block_mean(grid).astype(np.float32, copy=False)
    atomic_save_npy(target, block)
    return {"source_name": task["source_name"], "month": task["month"], "path": str(target), "reused": False}


def build_burn_cache_one(task: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    target = Path(task["target"])
    if target.exists() and not bool(task["force"]):
        return {"month": task["month"], "path": str(target), "reused": True}
    grid = read_grid(Path(task["path"]), TARGET_VARIABLE, time_index=int(task["time_index"]))
    block = block_binary_any(grid).astype(np.uint8, copy=False)
    atomic_save_npy(target, block)
    return {"month": task["month"], "path": str(target), "reused": False}


def run_tasks(tasks: list[dict[str, Any]], fn: Any, workers: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if workers <= 1:
        for task in tasks:
            rows.append(fn(task))
        return rows
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, task) for task in tasks]
        for future in as_completed(futures):
            rows.append(future.result())
    return rows


def build_dynamic_cache(root: Path, cfg: Any, source_months: list[str], force: bool, workers: int) -> dict[str, Any]:
    raw = Path(str(cfg.global_config["paths"]["raw_data_root"]))
    dyn = dynamic_calendar_cache(raw)
    tasks: list[dict[str, Any]] = []
    for source_name, info in dyn.items():
        for month in source_months:
            idx = info["month_to_index"][month]
            tasks.append(
                {
                    "source_name": source_name,
                    "path": info["path"],
                    "variable": info["variable"],
                    "month": month,
                    "time_index": int(idx),
                    "target": str(dynamic_cache_path(root, source_name, month)),
                    "force": bool(force),
                }
            )
    rows = run_tasks(tasks, build_dynamic_cache_one, workers)
    write_csv(audits_dir(root) / "stage4c_dynamic_cache_inventory.csv", rows, ["source_name", "month", "path", "reused"])
    return {"task_count": len(tasks), "rows": len(rows), "reused": sum(1 for row in rows if row["reused"])}


def build_burn_history_cache(root: Path, cfg: Any, source_months: list[str], force: bool, workers: int) -> dict[str, Any]:
    lookup = target_lookup(cfg)
    target_path = get_target_netcdf_path(cfg)
    tasks = [
        {
            "path": str(target_path),
            "month": month,
            "time_index": int(lookup[month]),
            "target": str(burn_cache_path(root, month)),
            "force": bool(force),
        }
        for month in source_months
    ]
    rows = run_tasks(tasks, build_burn_cache_one, workers)
    write_csv(audits_dir(root) / "stage4c_burn_history_cache_inventory.csv", rows, ["month", "path", "reused"])
    return {"task_count": len(tasks), "rows": len(rows), "reused": sum(1 for row in rows if row["reused"])}


def write_feature_column(
    x: np.memmap,
    col: int,
    names: list[str],
    profiles: list[dict[str, Any]],
    name: str,
    grid: np.ndarray,
    mask: np.ndarray,
    target_month: str,
) -> int:
    values = np.nan_to_num(np.asarray(grid, dtype=np.float32)[mask], nan=0.0, posinf=0.0, neginf=0.0)
    x[:, col] = values
    names.append(name)
    profiles.append(profile_vector(name, values, target_month))
    return col + 1


def category_context(category: np.ndarray, burn_count: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cat = np.asarray(category, dtype=np.float32)
    burn = np.asarray(burn_count, dtype=np.float32)
    count_out = np.zeros_like(burn, dtype=np.float32)
    frac_out = np.zeros_like(burn, dtype=np.float32)
    for value in np.unique(cat[mask]):
        region_mask = (cat == value) & mask
        if not region_mask.any():
            continue
        total = float(region_mask.sum())
        count = float(burn[region_mask].sum())
        count_out[region_mask] = count
        frac_out[region_mask] = count / max(total, 1.0)
    return count_out, frac_out


def build_monthly_one(task: dict[str, Any]) -> dict[str, Any]:
    root = Path(task["root"])
    stage3_root = Path(task["stage3_root"])
    target_month = str(task["target_month"])
    source_months = list(task["source_months"])
    force = bool(task["force"])
    out_dir = ensure_dir(monthly_dir(root, target_month))
    x_path = monthly_x_path(root, target_month)
    y_path = monthly_y_path(root, target_month)
    if x_path.exists() and y_path.exists() and not force:
        manifest = load_json(out_dir / "feature_manifest.json")
        return {"target_month": target_month, "reused": True, "ok": bool(manifest.get("ok", True)), "manifest": str(out_dir / "feature_manifest.json")}

    bundle = load_domain_bundle(stage3_root)
    mask = bundle["mask"]
    domain = bundle["domain"].astype(np.float32)
    region = bundle["region"].astype(np.float32)
    pyro = np.load(static_dir(root) / "pyroregion_mode_block4_float32.npy", mmap_mode="r", allow_pickle=False)
    row_count = int(mask.sum(dtype=np.uint64))
    x, tmp = atomic_memmap(x_path, (row_count, 356), np.float32)
    names: list[str] = []
    profiles: list[dict[str, Any]] = []
    col = 0
    dynamic_anchor_sum = np.zeros(BLOCK_SHAPE, dtype=np.float32)
    dynamic_anchor_count = 0

    for source_name, _relative, _variable, _expected, _family in DYNAMIC_SOURCES:
        stack = np.stack(
            [np.load(dynamic_cache_path(root, source_name, month), mmap_mode="r", allow_pickle=False) for month in source_months],
            axis=0,
        ).astype(np.float32, copy=False)
        dynamic_anchor_sum += stack[-1]
        dynamic_anchor_count += 1
        col = write_feature_column(x, col, names, profiles, f"dynamic__{source_name}__anchor_value__mean_block4", stack[-1], mask, target_month)
        for window_id, count in [("last_3m", 3), ("last_6m", 6), ("last_12m", 12)]:
            view = stack[-count:]
            col = write_feature_column(x, col, names, profiles, f"dynamic__{source_name}__{window_id}__mean", np.mean(view, axis=0), mask, target_month)
            col = write_feature_column(x, col, names, profiles, f"dynamic__{source_name}__{window_id}__min", np.min(view, axis=0), mask, target_month)
            col = write_feature_column(x, col, names, profiles, f"dynamic__{source_name}__{window_id}__max", np.max(view, axis=0), mask, target_month)
            col = write_feature_column(x, col, names, profiles, f"dynamic__{source_name}__{window_id}__std", np.std(view, axis=0), mask, target_month)
            col = write_feature_column(x, col, names, profiles, f"dynamic__{source_name}__{window_id}__sum", np.sum(view, axis=0), mask, target_month)
            col = write_feature_column(x, col, names, profiles, f"dynamic__{source_name}__{window_id}__last_minus_first", view[-1] - view[0], mask, target_month)
        del stack

    hist = np.stack(
        [np.load(burn_cache_path(root, month), mmap_mode="r", allow_pickle=False) for month in source_months],
        axis=0,
    ).astype(np.float32, copy=False)
    for count in [1, 3, 6, 12]:
        view = hist[-count:]
        col = write_feature_column(x, col, names, profiles, f"lagged_target__burn_any_last_{count}m__any", (view.sum(axis=0) > 0).astype(np.float32), mask, target_month)
        if count in {3, 6, 12}:
            col = write_feature_column(x, col, names, profiles, f"lagged_target__burn_count_last_{count}m__count", view.sum(axis=0), mask, target_month)
    any_reversed = hist[::-1] > 0
    has_burn = any_reversed.any(axis=0)
    months_since = np.argmax(any_reversed, axis=0).astype(np.float32)
    months_since[~has_burn] = float(hist.shape[0])
    col = write_feature_column(x, col, names, profiles, "lagged_target__months_since_last_burn_up_to_anchor__months_since_last_event", months_since, mask, target_month)
    prior_1y = np.load(burn_cache_path(root, shift_month(target_month, -12)), mmap_mode="r", allow_pickle=False).astype(np.float32)
    col = write_feature_column(x, col, names, profiles, "lagged_target__same_calendar_month_prior_1y__value", prior_1y, mask, target_month)

    burn_count_12 = hist.sum(axis=0) * domain
    dynamic_base = (dynamic_anchor_sum / max(dynamic_anchor_count, 1)) * domain
    denom_domain_cache: dict[int, np.ndarray] = {}
    for label, radius in [("3x3", 1), ("5x5", 2), ("9x9", 4)]:
        denom = denom_domain_cache.setdefault(radius, box_sum(domain, radius))
        burn_sum = box_sum(burn_count_12, radius)
        burn_fraction = np.divide(burn_sum, np.maximum(denom, 1.0), out=np.zeros_like(burn_sum), where=denom > 0)
        col = write_feature_column(x, col, names, profiles, f"neighborhood__burn_history__{label}__any", (burn_sum > 0).astype(np.float32), mask, target_month)
        col = write_feature_column(x, col, names, profiles, f"neighborhood__burn_history__{label}__count", burn_sum, mask, target_month)
        col = write_feature_column(x, col, names, profiles, f"neighborhood__burn_history__{label}__fraction", burn_fraction, mask, target_month)
        dyn_sum = box_sum(dynamic_base, radius)
        dyn_mean = np.divide(dyn_sum, np.maximum(denom, 1.0), out=np.zeros_like(dyn_sum), where=denom > 0)
        dyn_max = box_max(dynamic_base, radius)
        col = write_feature_column(x, col, names, profiles, f"neighborhood__dynamic_context__{label}__mean", dyn_mean, mask, target_month)
        col = write_feature_column(x, col, names, profiles, f"neighborhood__dynamic_context__{label}__sum", dyn_sum, mask, target_month)
        col = write_feature_column(x, col, names, profiles, f"neighborhood__dynamic_context__{label}__max", dyn_max, mask, target_month)

    region_count, region_frac = category_context(region, burn_count_12, mask)
    pyro_count, pyro_frac = category_context(np.asarray(pyro, dtype=np.float32), burn_count_12, mask)
    for name, grid in [
        ("region_context__region_id_R1_to_R7", region),
        ("region_context__pyroregion_id", np.asarray(pyro, dtype=np.float32)),
        ("region_context__region_recent_burn_count_last_12m", region_count),
        ("region_context__region_recent_burn_fraction_last_12m", region_frac),
        ("region_context__pyroregion_recent_burn_count_last_12m", pyro_count),
        ("region_context__pyroregion_recent_burn_fraction_last_12m", pyro_frac),
    ]:
        col = write_feature_column(x, col, names, profiles, name, grid, mask, target_month)

    if col != 356:
        raise RuntimeError(f"Expected 356 monthly features for {target_month}, wrote {col}")
    finalize_memmap(x, tmp, x_path)
    y_grid = np.load(stage3_root / "targets" / "monthly" / f"burned_block4_{target_month}_uint8.npy", mmap_mode="r", allow_pickle=False)
    y = np.asarray(y_grid[mask], dtype=np.uint8)
    atomic_save_npy(y_path, y)
    write_json(out_dir / "monthly_feature_names.json", names)
    write_csv(out_dir / "feature_profile_summary.csv", profiles, list(profiles[0]))
    manifest = {
        "ok": True,
        "created_at_utc": iso_now(),
        "target_month": target_month,
        "source_months": source_months,
        "row_count": int(row_count),
        "monthly_feature_count": int(col),
        "static_feature_count": 52,
        "full_logical_feature_count": 408,
        "target_positive_blocks": int(y.sum(dtype=np.uint64)),
        "paths": {
            "x_monthly": str(x_path),
            "y": str(y_path),
            "monthly_feature_names": str(out_dir / "monthly_feature_names.json"),
            "static_features": str(static_dir(root) / "x_static_features_float32.npy"),
            "shared_block_ids": str(static_dir(root) / "domain_block_id_int64.npy"),
            "shared_region_ids": str(static_dir(root) / "domain_region_id_uint8.npy"),
        },
    }
    write_json(out_dir / "feature_manifest.json", manifest)
    return {"target_month": target_month, "reused": False, "ok": True, "manifest": str(out_dir / "feature_manifest.json")}


def build_monthly_features(root: Path, stage3_root: Path, target_calendars: list[dict[str, Any]], force: bool, workers: int) -> dict[str, Any]:
    tasks = [
        {
            "root": str(root),
            "stage3_root": str(stage3_root),
            "target_month": row["target_month"],
            "source_months": row["source_months"],
            "force": bool(force),
        }
        for row in target_calendars
    ]
    rows = run_tasks(tasks, build_monthly_one, workers)
    write_csv(audits_dir(root) / "stage4c_monthly_feature_inventory.csv", rows, ["target_month", "reused", "ok", "manifest"])
    return {"task_count": len(tasks), "rows": len(rows), "reused": sum(1 for row in rows if row["reused"])}


def write_drift_profiles(root: Path, target_months: list[str], sample_rows: int) -> dict[str, Any]:
    static_names = json.loads((static_dir(root) / "static_feature_names.json").read_text(encoding="utf-8"))
    x_static = np.load(static_dir(root) / "x_static_features_float32.npy", mmap_mode="r", allow_pickle=False)
    n_rows = int(x_static.shape[0])
    if n_rows <= sample_rows:
        idx = np.arange(n_rows, dtype=np.int64)
    else:
        idx = np.linspace(0, n_rows - 1, int(sample_rows), dtype=np.int64)
    rows: list[dict[str, Any]] = []
    for col, name in enumerate(static_names):
        rows.append(profile_vector(f"static::{name}", np.asarray(x_static[idx, col]), None))
    for target_month in target_months:
        names = json.loads((monthly_dir(root, target_month) / "monthly_feature_names.json").read_text(encoding="utf-8"))
        x = np.load(monthly_x_path(root, target_month), mmap_mode="r", allow_pickle=False)
        take = idx[idx < x.shape[0]]
        for col, name in enumerate(names):
            rows.append(profile_vector(name, np.asarray(x[take, col]), target_month))
    out = ensure_dir(drift_dir(root))
    csv_path = write_csv(
        out / "stage4c_feature_profile_sample.csv",
        rows,
        ["target_month", "feature_name", "finite", "count", "mean", "std", "min", "p01", "p50", "p99", "max", "zero_fraction"],
    )
    manifest = {
        "created_at_utc": iso_now(),
        "sample_rows": int(len(idx)),
        "profile_rows": len(rows),
        "path": str(csv_path),
        "baseline_rule": "train rows only for downstream drift reference; this file records per-month profiles without using test labels for selection.",
    }
    write_json(out / "stage4c_drift_profile_manifest.json", manifest)
    return manifest


def build_plan(args: argparse.Namespace, cfg: Any, stage4c: dict[str, Any]) -> dict[str, Any]:
    root = root_dir(args, stage4c)
    raw = Path(str(cfg.global_config["paths"]["raw_data_root"]))
    target_months = target_months_from_args(args, stage4c)
    target_calendars = [source_window_for_target(month, stage4c) for month in target_months]
    source_months = sorted({source_month for row in target_calendars for source_month in row["source_months"]})
    domain_blocks = int(load_json(args.stage3_root / "audits" / "stage3_target_domain_validation_report.json").get("domain_blocks", 0))
    monthly_features = int(stage4c["feature_counts"]["monthly_features"])
    static_features = int(stage4c["feature_counts"]["static_features"])
    dynamic_cache_gib = len(DYNAMIC_SOURCES) * len(source_months) * BLOCK_SHAPE[0] * BLOCK_SHAPE[1] * 4 / (1024**3)
    burn_cache_gib = len(source_months) * BLOCK_SHAPE[0] * BLOCK_SHAPE[1] / (1024**3)
    monthly_gib = len(target_months) * domain_blocks * monthly_features * 4 / (1024**3)
    static_gib = domain_blocks * static_features * 4 / (1024**3)
    return {
        "stage": "stage4c_full_parent_feature_store_build",
        "created_at_utc": iso_now(),
        "execute_parent_feature_build": bool(args.execute_parent_feature_build),
        "allow_heavy_feature_rebuild": bool(args.allow_heavy_feature_rebuild),
        "root": str(root),
        "raw_data_root": str(raw),
        "target_months": target_months,
        "target_month_count": len(target_months),
        "source_history_months": source_months,
        "source_history_month_count": len(source_months),
        "target_calendars": target_calendars,
        "domain_blocks": domain_blocks,
        "feature_counts": stage4c["feature_counts"],
        "estimated_storage_gib": {
            "static_features": round(static_gib, 2),
            "dynamic_source_month_cache": round(dynamic_cache_gib, 2),
            "burn_history_source_month_cache": round(burn_cache_gib, 2),
            "monthly_feature_partitions": round(monthly_gib, 2),
            "total_without_manifests": round(static_gib + dynamic_cache_gib + burn_cache_gib + monthly_gib, 2),
        },
        "workers": {
            "source_workers": int(args.source_workers or stage4c["parallelism"]["default_source_workers"]),
            "month_workers": int(args.month_workers or stage4c["parallelism"]["default_month_workers"]),
        },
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


def validate_prerequisites(args: argparse.Namespace, cfg: Any, stage4c: dict[str, Any], plan: dict[str, Any], require_built: bool = False) -> dict[str, Any]:
    stage1 = load_json(args.stage1_root / "stage1_validation_report.json")
    stage2 = load_json(args.stage2a_root / "stage2_validation_report.json")
    stage3 = load_json(args.stage3_root / "audits" / "stage3_target_domain_validation_report.json")
    stage4a = load_json(args.stage4a_root / "stage4a_validation_report.json")
    stage4b = load_json(args.stage4b_root / "stage4b_smoke_validation_report.json")
    lookup = target_lookup(cfg)
    raw = Path(str(cfg.global_config["paths"]["raw_data_root"]))
    dyn = dynamic_calendar_cache(raw)
    source_months = plan["source_history_months"]
    missing_target_history = [month for month in source_months if month not in lookup]
    missing_dynamic: list[dict[str, Any]] = []
    for source_name, info in dyn.items():
        missing = [month for month in source_months if month not in info["month_to_index"]]
        if missing:
            missing_dynamic.append({"source_name": source_name, "missing_months": missing[:10], "missing_count": len(missing)})
    missing_labels = [
        month
        for month in plan["target_months"]
        if not (args.stage3_root / "targets" / "monthly" / f"burned_block4_{month}_uint8.npy").exists()
    ]
    no_target_feature = all(row["target_month"] not in row["source_months"] for row in plan["target_calendars"])
    no_post_anchor = all(
        all(month_key(month) <= month_key(row["anchor_month"]) for month in row["source_months"])
        for row in plan["target_calendars"]
    )
    checks = [
        {"name": "stage1_passed", "ok": bool(stage1.get("ok")), "detail": str(args.stage1_root)},
        {"name": "stage2a_passed", "ok": bool(stage2.get("ok")), "detail": str(args.stage2a_root)},
        {"name": "stage3_passed", "ok": bool(stage3.get("ok")), "detail": str(args.stage3_root)},
        {"name": "stage4a_passed", "ok": bool(stage4a.get("ok")), "detail": str(args.stage4a_root)},
        {"name": "stage4b_smoke_passed", "ok": bool(stage4b.get("ok")), "detail": str(args.stage4b_root)},
        {"name": "target_month_not_used_as_feature", "ok": no_target_feature, "detail": "all target rows"},
        {"name": "no_post_anchor_source_month", "ok": no_post_anchor, "detail": "all source windows"},
        {"name": "raw_target_history_months_available", "ok": not missing_target_history, "detail": f"missing={missing_target_history[:10]}"},
        {"name": "dynamic_source_months_available", "ok": not missing_dynamic, "detail": json.dumps(missing_dynamic[:3])},
        {"name": "stage3_target_labels_exist", "ok": not missing_labels, "detail": f"missing_count={len(missing_labels)}"},
    ]
    if require_built:
        root = Path(plan["root"])
        checks.extend(
            [
                {"name": "static_features_exist", "ok": (static_dir(root) / "x_static_features_float32.npy").exists(), "detail": str(static_dir(root))},
                {
                    "name": "all_monthly_features_exist",
                    "ok": all(monthly_x_path(root, month).exists() and monthly_y_path(root, month).exists() for month in plan["target_months"]),
                    "detail": f"target_month_count={len(plan['target_months'])}",
                },
            ]
        )
    return {"ok": all(bool(check["ok"]) for check in checks), "checks": checks}


def build_steps_from_args(args: argparse.Namespace) -> dict[str, bool]:
    any_step = any(
        [
            args.build_static,
            args.build_dynamic_cache,
            args.build_burn_history_cache,
            args.build_monthly_features,
            args.write_drift_profiles,
        ]
    )
    all_steps = args.all_build_steps or not any_step
    return {
        "build_static": bool(args.build_static or all_steps),
        "build_dynamic_cache": bool(args.build_dynamic_cache or all_steps),
        "build_burn_history_cache": bool(args.build_burn_history_cache or all_steps),
        "build_monthly_features": bool(args.build_monthly_features or all_steps),
        "write_drift_profiles": bool(args.write_drift_profiles or all_steps),
    }


def run() -> int:
    args = parse_args()
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    cfg = load_pipeline_config(args.config_dir)
    stage4c = load_yaml(args.stage4c_config)
    root = root_dir(args, stage4c)
    ensure_dir(audits_dir(root))
    plan = build_plan(args, cfg, stage4c)
    plan_path = audits_dir(root) / "stage4c_parent_feature_build_plan.json"
    if args.write_plan or not args.execute_parent_feature_build:
        write_json(plan_path, plan)
    validation = validate_prerequisites(args, cfg, stage4c, plan, require_built=bool(args.require_built or args.validate_only))
    write_json(audits_dir(root) / "stage4c_preflight_validation.json", validation)

    if args.validate_only:
        if args.print_summary:
            print(json.dumps(validation, indent=2))
        return 0 if validation["ok"] else 2

    if not validation["ok"]:
        if args.print_summary:
            print(json.dumps(validation, indent=2))
        return 2

    if not args.execute_parent_feature_build:
        if args.print_summary:
            print("Stage 4C plan-only validation passed.")
            print(f"Plan: {plan_path}")
            print(f"Estimated total storage: {plan['estimated_storage_gib']['total_without_manifests']} GiB")
            print("No parent feature arrays were built.")
        return 0

    if not args.allow_heavy_feature_rebuild:
        print("REFUSING STAGE 4C HEAVY PARENT FEATURE BUILD")
        print("This would build source-month caches and monthly parent feature partitions.")
        print("Rerun only after explicit approval with --allow-heavy-feature-rebuild.")
        return 3

    steps = build_steps_from_args(args)
    force_recompute = bool(args.force or args.no_resume)
    source_workers = int(args.source_workers or stage4c["parallelism"]["default_source_workers"])
    month_workers = int(args.month_workers or stage4c["parallelism"]["default_month_workers"])
    if month_workers > int(stage4c["parallelism"]["max_month_workers_without_override"]):
        print(f"WARNING: month_workers={month_workers}; config recommends <= {stage4c['parallelism']['max_month_workers_without_override']}")

    result: dict[str, Any] = {
        "ok": True,
        "created_at_utc": iso_now(),
        "root": str(root),
        "steps": steps,
        "plan": str(plan_path),
    }
    if steps["build_static"]:
        result["static"] = build_static_features(root, cfg, args.stage3_root, force=force_recompute)
    if steps["build_dynamic_cache"]:
        result["dynamic_cache"] = build_dynamic_cache(root, cfg, plan["source_history_months"], force=force_recompute, workers=source_workers)
    if steps["build_burn_history_cache"]:
        result["burn_history_cache"] = build_burn_history_cache(root, cfg, plan["source_history_months"], force=force_recompute, workers=source_workers)
    if steps["build_monthly_features"]:
        result["monthly_features"] = build_monthly_features(root, args.stage3_root, plan["target_calendars"], force=force_recompute, workers=month_workers)
    if steps["write_drift_profiles"]:
        result["drift_profiles"] = write_drift_profiles(root, plan["target_months"], sample_rows=int(args.profile_sample_rows))

    final_validation = validate_prerequisites(args, cfg, stage4c, plan, require_built=True)
    result["validation"] = final_validation
    result["ok"] = bool(final_validation["ok"])
    write_json(audits_dir(root) / "stage4c_execute_result.json", result)
    if args.print_summary:
        print("Stage 4C execution completed.")
        print(f"OK: {result['ok']}")
        print(f"Root: {root}")
        print(f"Execute result: {audits_dir(root) / 'stage4c_execute_result.json'}")
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(run())
