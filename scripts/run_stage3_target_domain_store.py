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
from collections import deque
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
from wildfire_pipeline.io_utils import atomic_save_npy, atomic_write_json, ensure_dir
from wildfire_pipeline.static_catalog import STATIC_SOURCES
from wildfire_pipeline.target_cube import TARGET_VARIABLE, get_target_netcdf_path, read_target_calendar


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 3 canonical target/domain/block store. Default mode writes a plan only. "
            "Actual full-domain target/domain writes require --execute-target-domain-build "
            "and --allow-heavy-feature-rebuild."
        )
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--stage3-config", type=Path, default=Path("configs/stage3_target_domain.yaml"))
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
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--write-plan", action="store_true")
    parser.add_argument("--print-summary", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--require-built", action="store_true")
    parser.add_argument("--execute-target-domain-build", action="store_true")
    parser.add_argument(
        "--allow-heavy-feature-rebuild",
        action="store_true",
        help="Required approval gate for Stage 3 full-domain target/domain writes.",
    )
    return parser.parse_args()


def require_yaml() -> None:
    if yaml is None:
        raise RuntimeError("PyYAML is required")


def require_h5py() -> None:
    if h5py is None:
        raise RuntimeError("h5py is required for Stage 3 execution")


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


def month_range(start: str, end: str) -> list[str]:
    return [key_month(k) for k in range(month_key(start), month_key(end) + 1)]


def split_for_month(yyyymm: str, stage3_cfg: dict[str, Any]) -> str:
    cal = stage3_cfg["calendar"]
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
    return "other"


def target_lookup(cfg: Any) -> dict[str, int]:
    return {str(row.yyyymm): int(row.band_index) for row in read_target_calendar(cfg).itertuples(index=False)}


def output_paths(root: Path, stage3_cfg: dict[str, Any]) -> dict[str, str]:
    expected = stage3_cfg["expected_outputs"]
    return {name: str(root / relative) for name, relative in expected.items()}


def stage_root(args: argparse.Namespace, stage3_cfg: dict[str, Any]) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    return args.output_root / str(stage3_cfg["store"]["root_name"])


def build_plan(args: argparse.Namespace, cfg: Any, stage3_cfg: dict[str, Any]) -> dict[str, Any]:
    root = stage_root(args, stage3_cfg)
    start, end = stage3_cfg["calendar"]["target_months"]
    targets = month_range(start, end)
    lookup: dict[str, int] = {}
    target_path = get_target_netcdf_path(cfg)
    target_exists = target_path.exists()
    if target_exists:
        lookup = target_lookup(cfg)
    missing_targets = [m for m in targets if m not in lookup] if target_exists else targets
    stage1_report = load_json(args.stage1_root / "stage1_validation_report.json")
    stage2_report = load_json(args.stage2a_root / "stage2_validation_report.json")
    return {
        "stage": "stage3_canonical_target_domain_store",
        "created_at_utc": iso_now(),
        "execute_target_domain_build": bool(args.execute_target_domain_build),
        "allow_heavy_feature_rebuild": bool(args.allow_heavy_feature_rebuild),
        "force": bool(args.force),
        "workers": int(args.workers),
        "root": str(root),
        "target_netcdf": str(target_path),
        "target_exists": bool(target_exists),
        "target_months": targets,
        "target_month_count": len(targets),
        "missing_target_months": missing_targets,
        "raw_grid_shape": list(stage3_cfg["grid"]["raw_grid_shape"]),
        "block_grid_shape": list(stage3_cfg["grid"]["block_grid_shape"]),
        "block_scale": int(stage3_cfg["grid"]["block_scale"]),
        "domain_mask": stage3_cfg["domain_mask"],
        "region_mask": stage3_cfg["region_mask"],
        "stage1_ok": bool(stage1_report.get("ok")),
        "stage2a_ok": bool(stage2_report.get("ok")),
        "outputs": output_paths(root, stage3_cfg),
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
    checks = [
        {"name": "stage1_passed", "ok": bool(plan["stage1_ok"]), "detail": "Stage 1 validation must pass."},
        {"name": "stage2a_passed", "ok": bool(plan["stage2a_ok"]), "detail": "Stage 2A validation must pass."},
        {"name": "target_netcdf_exists", "ok": bool(plan["target_exists"]), "detail": str(plan["target_netcdf"])},
        {
            "name": "all_target_months_present",
            "ok": len(plan["missing_target_months"]) == 0,
            "detail": f"missing_count={len(plan['missing_target_months'])}",
        },
        {
            "name": "calendar_month_count",
            "ok": int(plan["target_month_count"]) == 180,
            "detail": f"target_month_count={plan['target_month_count']}",
        },
        {
            "name": "raw_block_shape_consistent",
            "ok": (
                int(plan["raw_grid_shape"][0]) == int(plan["block_grid_shape"][0]) * int(plan["block_scale"])
                and int(plan["raw_grid_shape"][1]) == int(plan["block_grid_shape"][1]) * int(plan["block_scale"])
            ),
            "detail": f"raw={plan['raw_grid_shape']} block={plan['block_grid_shape']} scale={plan['block_scale']}",
        },
    ]
    return checks


def dataset_attrs(var: Any) -> dict[str, Any]:
    return {str(k): var.attrs[k] for k in var.attrs.keys() if k not in {"DIMENSION_LIST", "REFERENCE_LIST"}}


def scalar_attr(attrs: dict[str, Any], key: str, default: float | None = None) -> float | None:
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
    attrs = dataset_attrs(var)
    data = np.asarray(raw)
    arr = data.astype(np.float32, copy=False)
    if not arr.flags.writeable:
        arr = arr.copy()
    for fill in fill_values(attrs):
        if np.isnan(fill):
            arr[~np.isfinite(arr)] = np.nan
        else:
            try:
                arr[data == np.asarray(fill, dtype=data.dtype)] = np.nan
            except Exception:
                arr[np.isclose(arr, np.float32(fill), equal_nan=False)] = np.nan
    scale = scalar_attr(attrs, "scale_factor", 1.0)
    offset = scalar_attr(attrs, "add_offset", 0.0)
    if scale not in (None, 1.0):
        arr *= np.float32(scale)
    if offset not in (None, 0.0):
        arr += np.float32(offset)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def static_source_map() -> dict[str, tuple[str, str, str, bool]]:
    return {str(row[0]): row for row in STATIC_SOURCES}


def read_static_valid_mask(cfg: Any, source_name: str, raw_shape: tuple[int, int]) -> np.ndarray:
    require_h5py()
    sources = static_source_map()
    if source_name not in sources:
        raise KeyError(f"Unknown static domain source: {source_name}")
    _name, relative, variable, categorical = sources[source_name]
    path = Path(str(cfg.global_config["paths"]["raw_data_root"])) / str(relative)
    with h5py.File(path, "r") as ds:  # type: ignore[union-attr]
        if variable not in ds:
            raise KeyError(f"{variable!r} missing in {path}")
        arr = np.squeeze(apply_scale_fill(ds[variable][:], ds[variable]))
    if arr.shape == raw_shape:
        pass
    elif arr.shape == (raw_shape[1], raw_shape[0]):
        arr = arr.T
    else:
        raise ValueError(f"Unexpected shape for {source_name}: {arr.shape}, expected {raw_shape}")
    valid = np.isfinite(arr)
    if categorical:
        valid &= arr >= 0
    return valid


def block_land_fraction(raw_land: np.ndarray, scale: int) -> np.ndarray:
    h, w = raw_land.shape
    return raw_land.reshape(h // scale, scale, w // scale, scale).mean(axis=(1, 3)).astype(np.float32, copy=False)


def fill_internal_holes(mask: np.ndarray) -> np.ndarray:
    try:
        from scipy import ndimage  # type: ignore

        return ndimage.binary_fill_holes(mask).astype(bool, copy=False)
    except Exception:
        pass

    # Fallback flood-fill: mark outside-domain cells connected to the image border.
    inv = ~np.asarray(mask, dtype=bool)
    seen = np.zeros_like(inv, dtype=bool)
    q: deque[tuple[int, int]] = deque()
    h, w = inv.shape
    for r in range(h):
        for c in (0, w - 1):
            if inv[r, c] and not seen[r, c]:
                seen[r, c] = True
                q.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if inv[r, c] and not seen[r, c]:
                seen[r, c] = True
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < h and 0 <= nc < w and inv[nr, nc] and not seen[nr, nc]:
                seen[nr, nc] = True
                q.append((nr, nc))
    holes = inv & ~seen
    return mask | holes


def build_domain_mask(cfg: Any, stage3_cfg: dict[str, Any]) -> dict[str, np.ndarray | dict[str, Any]]:
    raw_shape = tuple(int(x) for x in stage3_cfg["grid"]["raw_grid_shape"])
    scale = int(stage3_cfg["grid"]["block_scale"])
    domain_cfg = stage3_cfg["domain_mask"]
    count = np.zeros(raw_shape, dtype=np.uint8)
    source_rows: list[dict[str, Any]] = []
    for source_name in domain_cfg["static_sources"]:
        valid = read_static_valid_mask(cfg, str(source_name), raw_shape)
        count += valid.astype(np.uint8, copy=False)
        source_rows.append({"source_name": str(source_name), "valid_raw_cells": int(valid.sum(dtype=np.uint64))})
        del valid
    raw_land = count >= int(domain_cfg["raw_valid_source_count_min"])
    fraction = block_land_fraction(raw_land, scale)
    domain = fraction >= float(domain_cfg["block_land_fraction_min"])
    if bool(domain_cfg.get("fill_internal_holes", False)):
        before = int(domain.sum(dtype=np.uint64))
        domain = fill_internal_holes(domain)
        filled = int(domain.sum(dtype=np.uint64)) - before
    else:
        filled = 0
    return {
        "domain": domain.astype(np.uint8, copy=False),
        "land_fraction": fraction.astype(np.float32, copy=False),
        "audit": {
            "source_rows": source_rows,
            "raw_valid_source_count_min": int(domain_cfg["raw_valid_source_count_min"]),
            "block_land_fraction_min": float(domain_cfg["block_land_fraction_min"]),
            "filled_internal_holes_blocks": int(filled),
            "domain_blocks": int(domain.sum(dtype=np.uint64)),
        },
    }


def line_value(x: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    denom = max(float(x1) - float(x0), 1e-6)
    t = np.clip((x - float(x0)) / denom, 0.0, 1.0)
    return np.float32(y0) + t * np.float32(float(y1) - float(y0))


def build_region_mask(domain: np.ndarray, stage3_cfg: dict[str, Any]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    geom = stage3_cfg["region_mask"]["geometry_v1"]
    rows, cols = np.where(domain > 0)
    if rows.size == 0:
        raise RuntimeError("Cannot build region mask because domain is empty")
    rmin, rmax = int(rows.min()), int(rows.max())
    cmin, cmax = int(cols.min()), int(cols.max())
    rr, cc = np.indices(domain.shape, dtype=np.float32)
    y = (rr - np.float32(rmin)) / np.float32(max(rmax - rmin, 1))
    x = (cc - np.float32(cmin)) / np.float32(max(cmax - cmin, 1))
    active = domain > 0
    region = np.zeros(domain.shape, dtype=np.uint8)

    r7 = active & (y >= float(geom["tasmania_y_min"])) & (x >= float(geom["tasmania_x_min"])) & (x <= float(geom["tasmania_x_max"]))
    region[r7] = 7
    unassigned = active & (region == 0)

    r1 = unassigned & (y <= float(geom["north_y_max"]))
    region[r1] = 1
    unassigned = active & (region == 0)

    r4 = unassigned & (x <= float(geom["west_x_max"]))
    region[r4] = 4
    unassigned = active & (region == 0)

    r5_line = line_value(
        x,
        float(geom["r5_x_min"]),
        float(geom["r5_upper_line_y_at_x_min"]),
        1.0,
        float(geom["r5_upper_line_y_at_x_max"]),
    )
    r5 = unassigned & (x >= float(geom["r5_x_min"])) & (y >= float(geom["r5_y_min"])) & (y >= r5_line)
    region[r5] = 5
    unassigned = active & (region == 0)

    r6 = (
        unassigned
        & (x >= float(geom["r6_x_min"]))
        & (x <= float(geom["r6_x_max"]))
        & (y >= float(geom["r6_y_min"]))
        & (y <= float(geom["r6_y_max"]))
    )
    region[r6] = 6
    unassigned = active & (region == 0)

    r2_line = line_value(
        x,
        float(geom["r2_x_min"]),
        float(geom["r2_lower_line_y_at_x_min"]),
        1.0,
        float(geom["r2_lower_line_y_at_x_max"]),
    )
    r2 = unassigned & (x >= float(geom["r2_x_min"])) & (y <= r2_line)
    region[r2] = 2
    unassigned = active & (region == 0)

    region[unassigned] = 3
    inventory = []
    domain_count = int(active.sum(dtype=np.uint64))
    for rid in range(1, 8):
        count = int((region == rid).sum(dtype=np.uint64))
        inventory.append(
            {
                "region_id": rid,
                "region_name": str(stage3_cfg["region_mask"]["regions"][rid]),
                "block_count": count,
                "fraction_of_domain": float(count / max(domain_count, 1)),
            }
        )
    return region, inventory


def build_block_grid(stage3_cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    block_h, block_w = [int(v) for v in stage3_cfg["grid"]["block_grid_shape"]]
    rr, cc = np.indices((block_h, block_w), dtype=np.int64)
    block_id = rr * block_w + cc
    return {
        "block_id": block_id.reshape(-1).astype(np.int64, copy=False),
        "block_row": rr.reshape(-1).astype(np.uint16, copy=False),
        "block_col": cc.reshape(-1).astype(np.uint16, copy=False),
    }


def build_orientation_audit(cfg: Any, stage3_cfg: dict[str, Any]) -> dict[str, Any]:
    require_h5py()
    path = get_target_netcdf_path(cfg)
    out: dict[str, Any] = {
        "ok": True,
        "target_netcdf": str(path),
        "plot_origin": stage3_cfg["grid"]["plot_origin"],
        "no_vertical_flip_allowed": bool(stage3_cfg["grid"]["no_vertical_flip_allowed"]),
    }
    with h5py.File(path, "r") as ds:  # type: ignore[union-attr]
        for coord in ["lat", "lon"]:
            if coord in ds:
                values = np.asarray(ds[coord][:])
                out[f"{coord}_shape"] = list(values.shape)
                out[f"{coord}_first"] = float(values[0]) if values.size else None
                out[f"{coord}_last"] = float(values[-1]) if values.size else None
                out[f"{coord}_increasing"] = bool(values[-1] > values[0]) if values.size else None
        if TARGET_VARIABLE in ds:
            out["target_variable_shape"] = list(ds[TARGET_VARIABLE].shape)
            out["target_variable_dtype"] = str(ds[TARGET_VARIABLE].dtype)
    out["array_display_rule"] = "Use arrays as stored with matplotlib origin='upper'. Do not flip target/domain/region arrays."
    return out


def build_one_target_label(task: dict[str, Any]) -> dict[str, Any]:
    require_h5py()
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    path = Path(task["target_netcdf"])
    out_path = Path(task["out_path"])
    if out_path.exists() and not bool(task["force"]):
        arr = np.load(out_path, mmap_mode="r", allow_pickle=False)
        return {
            "yyyymm": task["yyyymm"],
            "path": str(out_path),
            "reused": True,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "positive_blocks_full_grid": int(arr.sum(dtype=np.uint64)),
        }
    raw_h, raw_w = [int(v) for v in task["raw_grid_shape"]]
    block_h, block_w = [int(v) for v in task["block_grid_shape"]]
    scale = int(task["block_scale"])
    with h5py.File(path, "r") as ds:  # type: ignore[union-attr]
        raw = np.asarray(ds[TARGET_VARIABLE][int(task["band_index"]), :, :])
    if raw.shape != (raw_h, raw_w):
        raise ValueError(f"Target {task['yyyymm']} shape {raw.shape} != {(raw_h, raw_w)}")
    burned = np.isfinite(raw) & (raw > 0)
    block = burned.reshape(block_h, scale, block_w, scale).any(axis=(1, 3)).astype(np.uint8, copy=False)
    atomic_save_npy(out_path, block)
    return {
        "yyyymm": task["yyyymm"],
        "path": str(out_path),
        "reused": False,
        "shape": list(block.shape),
        "dtype": str(block.dtype),
        "positive_blocks_full_grid": int(block.sum(dtype=np.uint64)),
    }


def build_target_labels(plan: dict[str, Any], cfg: Any, stage3_cfg: dict[str, Any], domain: np.ndarray) -> list[dict[str, Any]]:
    lookup = target_lookup(cfg)
    root = Path(plan["root"])
    target_dir = ensure_dir(root / "targets" / "monthly")
    raw_shape = list(stage3_cfg["grid"]["raw_grid_shape"])
    block_shape = list(stage3_cfg["grid"]["block_grid_shape"])
    scale = int(stage3_cfg["grid"]["block_scale"])
    tasks = []
    for yyyymm in plan["target_months"]:
        tasks.append(
            {
                "target_netcdf": plan["target_netcdf"],
                "yyyymm": yyyymm,
                "band_index": int(lookup[yyyymm]),
                "out_path": str(target_dir / f"burned_block4_{yyyymm}_uint8.npy"),
                "raw_grid_shape": raw_shape,
                "block_grid_shape": block_shape,
                "block_scale": scale,
                "force": bool(plan["force"]),
            }
        )
    rows: list[dict[str, Any]] = []
    workers = max(1, int(plan["workers"]))
    if workers <= 1:
        for task in tasks:
            rows.append(build_one_target_label(task))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(build_one_target_label, task) for task in tasks]
            for future in as_completed(futures):
                rows.append(future.result())
    rows = sorted(rows, key=lambda row: month_key(str(row["yyyymm"])))
    for row in rows:
        arr = np.load(row["path"], mmap_mode="r", allow_pickle=False)
        row["split"] = split_for_month(str(row["yyyymm"]), stage3_cfg)
        row["positive_blocks_in_domain"] = int((np.asarray(arr) & (domain > 0)).sum(dtype=np.uint64))
    return rows


def validate_built_store(
    root: Path,
    stage3_cfg: dict[str, Any],
    require_built: bool,
    skip_names: set[str] | None = None,
) -> dict[str, Any]:
    paths = output_paths(root, stage3_cfg)
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    skipped = set(skip_names or set())
    for name, path_text in paths.items():
        if name in skipped:
            rows.append({"name": name, "path": str(path_text), "exists": Path(path_text).exists(), "skipped": True})
            continue
        path = Path(path_text)
        exists = path.exists()
        row: dict[str, Any] = {"name": name, "path": str(path), "exists": exists}
        if exists and path.suffix == ".npy":
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            row["shape"] = list(arr.shape)
            row["dtype"] = str(arr.dtype)
        if require_built and not exists:
            errors.append(f"missing {name}: {path}")
        rows.append(row)
    return {
        "ok": not errors,
        "root": str(root),
        "require_built": bool(require_built),
        "artifacts": rows,
        "errors": errors,
        "skipped_names": sorted(skipped),
    }


def execute_build(plan: dict[str, Any], cfg: Any, stage3_cfg: dict[str, Any]) -> dict[str, Any]:
    root = ensure_dir(Path(plan["root"]))
    metadata_dir = ensure_dir(root / "metadata")
    targets_dir = ensure_dir(root / "targets")
    masks_dir = ensure_dir(root / "masks")
    audits_dir = ensure_dir(root / "audits")

    grid = build_block_grid(stage3_cfg)
    atomic_save_npy(metadata_dir / "block_id_int64.npy", grid["block_id"])
    atomic_save_npy(metadata_dir / "block_row_uint16.npy", grid["block_row"])
    atomic_save_npy(metadata_dir / "block_col_uint16.npy", grid["block_col"])

    target_rows = [
        {"target_month": yyyymm, "month_index": idx, "split": split_for_month(yyyymm, stage3_cfg)}
        for idx, yyyymm in enumerate(plan["target_months"])
    ]
    write_csv(metadata_dir / "target_month_index.csv", target_rows, ["target_month", "month_index", "split"])

    domain_payload = build_domain_mask(cfg, stage3_cfg)
    domain = np.asarray(domain_payload["domain"], dtype=np.uint8)
    land_fraction = np.asarray(domain_payload["land_fraction"], dtype=np.float32)
    atomic_save_npy(masks_dir / "domain_mask_block4_uint8.npy", domain)
    atomic_save_npy(masks_dir / "land_fraction_block4_float32.npy", land_fraction)
    write_json(audits_dir / "stage3_domain_mask_audit.json", domain_payload["audit"])

    region, region_inventory = build_region_mask(domain, stage3_cfg)
    atomic_save_npy(masks_dir / "region_id_r1_r7_block4_uint8.npy", region)
    write_csv(masks_dir / "region_mask_inventory.csv", region_inventory, ["region_id", "region_name", "block_count", "fraction_of_domain"])

    label_rows = build_target_labels(plan, cfg, stage3_cfg, domain)
    write_csv(
        targets_dir / "target_label_inventory.csv",
        label_rows,
        ["yyyymm", "split", "path", "reused", "shape", "dtype", "positive_blocks_full_grid", "positive_blocks_in_domain"],
    )

    orientation = build_orientation_audit(cfg, stage3_cfg)
    write_json(audits_dir / "stage3_orientation_audit.json", orientation)
    leakage = {
        "ok": True,
        "test_labels_built": True,
        "test_labels_use": "reporting_only",
        "test_labels_used_for_feature_selection": False,
        "test_labels_used_for_model_selection": False,
        "test_labels_used_for_threshold_or_policy_selection": False,
        "production_model_roots_written": False,
        "rd_roots_written": False,
    }
    write_json(audits_dir / "stage3_no_test_selection_audit.json", leakage)

    block_manifest = {
        "schema_version": 1,
        "created_at_utc": iso_now(),
        "block_id_order": stage3_cfg["grid"]["block_id_order"],
        "raw_grid_shape": list(stage3_cfg["grid"]["raw_grid_shape"]),
        "block_grid_shape": list(stage3_cfg["grid"]["block_grid_shape"]),
        "block_scale": int(stage3_cfg["grid"]["block_scale"]),
        "block_count": int(grid["block_id"].shape[0]),
        "paths": {
            "block_id": str(metadata_dir / "block_id_int64.npy"),
            "block_row": str(metadata_dir / "block_row_uint16.npy"),
            "block_col": str(metadata_dir / "block_col_uint16.npy"),
        },
    }
    write_json(metadata_dir / "block_grid_manifest.json", block_manifest)
    target_manifest = {
        "schema_version": 1,
        "created_at_utc": iso_now(),
        "target_month_count": len(label_rows),
        "target_months": plan["target_months"],
        "label_rule": stage3_cfg["target_labels"]["block_positive_rule"],
        "inventory": str(targets_dir / "target_label_inventory.csv"),
    }
    write_json(targets_dir / "target_label_manifest.json", target_manifest)
    write_json(
        masks_dir / "region_mask_manifest.json",
        {
            "schema_version": 1,
            "created_at_utc": iso_now(),
            "region_mask": str(masks_dir / "region_id_r1_r7_block4_uint8.npy"),
            "domain_mask": str(masks_dir / "domain_mask_block4_uint8.npy"),
            "build_method": stage3_cfg["region_mask"]["build_method"],
            "manual_review_required_before_model_training": True,
        },
    )
    validation = validate_built_store(root, stage3_cfg, require_built=True, skip_names={"stage3_validation_report"})
    report = {
        "ok": bool(validation["ok"]) and bool(orientation["ok"]) and bool(leakage["ok"]),
        "created_at_utc": iso_now(),
        "root": str(root),
        "target_month_count": len(label_rows),
        "domain_blocks": int(domain.sum(dtype=np.uint64)),
        "region_inventory": region_inventory,
        "validation": validation,
        "orientation_audit": orientation,
        "leakage_audit": leakage,
    }
    write_json(audits_dir / "stage3_target_domain_validation_report.json", report)
    return report


def run() -> int:
    args = parse_args()
    cfg = load_pipeline_config(args.config_dir)
    stage3_cfg = load_yaml(args.stage3_config)
    root = stage_root(args, stage3_cfg)
    audits_dir = ensure_dir(root / str(stage3_cfg["store"]["audits_dir"]))

    if args.validate_only:
        validation = validate_built_store(root, stage3_cfg, require_built=bool(args.require_built))
        write_json(audits_dir / "stage3_target_domain_validation_report.json", validation)
        if args.print_summary:
            print(f"Stage 3 validation OK: {validation['ok']}")
            print(f"Root: {root}")
        return 0 if validation["ok"] else 2

    plan = build_plan(args, cfg, stage3_cfg)
    checks = validate_plan(plan)
    plan_path = audits_dir / "stage3_target_domain_plan.json"
    if args.write_plan or not args.execute_target_domain_build:
        write_json(plan_path, {**plan, "plan_checks": checks})

    if not all(bool(row["ok"]) for row in checks):
        report = {
            "ok": False,
            "created_at_utc": iso_now(),
            "checks": checks,
            "halt_message": "Stage 3 halted before any full-domain raster reads because plan validation failed.",
            "plan_path": str(plan_path),
        }
        write_json(audits_dir / "stage3_target_domain_validation_report.json", report)
        if args.print_summary:
            print(json.dumps(report, indent=2))
        return 2

    if not args.execute_target_domain_build:
        if args.print_summary:
            print("Stage 3 plan-only validation passed.")
            print(f"Plan: {plan_path}")
            print("No full-domain target/domain arrays were built.")
        return 0

    if not args.allow_heavy_feature_rebuild:
        print("REFUSING STAGE 3 TARGET/DOMAIN BUILD")
        print("This is a protected full-domain build. Rerun only after approval with --allow-heavy-feature-rebuild.")
        return 3

    report = execute_build(plan, cfg, stage3_cfg)
    if args.print_summary:
        print("Stage 3 target/domain build completed.")
        print(f"OK: {report['ok']}")
        print(f"Root: {root}")
        print(f"Target months: {report['target_month_count']}")
        print(f"Domain blocks: {report['domain_blocks']:,}")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(run())
