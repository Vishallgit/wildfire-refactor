from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from wildfire_pipeline.block_grouping import shared_block4_root
from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_save_npy, atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc


DOMAIN_SOURCE_CANDIDATES = [
    {
        "relative_path": "1.Static_data/Vegetation_nc_Aus_005.nc",
        "variable": "Vegetation_Type",
        "predicate": "positive",
    },
    {
        "relative_path": "1.Static_data/pyroregions.nc",
        "variable": "pyroregion",
        "predicate": "positive",
    },
    {
        "relative_path": "1.Static_data/locations_layer.nc",
        "variable": "location",
        "predicate": "positive",
    },
    {
        "relative_path": "1.Static_data/Elevation_nc_005_Aus.nc",
        "variable": "Elevation",
        "predicate": "finite",
    },
]


def domain_mask_block4_path(config: PipelineConfig | None = None) -> Path:
    return shared_block4_root(config) / "domain_mask_block4_uint8.npy"


def domain_mask_manifest_path(config: PipelineConfig | None = None) -> Path:
    return shared_block4_root(config) / "domain_mask_manifest.json"


def _grid(config: PipelineConfig) -> dict[str, int]:
    grid = config.global_config["grid"]
    raw_h, raw_w = [int(v) for v in grid["raw_grid_shape"]]
    block_h, block_w = [int(v) for v in grid["block_grid_shape"]]
    scale = int(grid["block_scale"])
    return {"raw_h": raw_h, "raw_w": raw_w, "block_h": block_h, "block_w": block_w, "scale": scale}


def resolve_domain_mask_source(config: PipelineConfig | None = None) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    paths = cfg.global_config["paths"]
    roots = [Path(paths["raw_data_root"]), Path(paths["raw_data_symlink"])]
    checked: list[dict[str, Any]] = []
    for candidate in DOMAIN_SOURCE_CANDIDATES:
        for root in roots:
            path = root / candidate["relative_path"]
            row = {
                "path": str(path),
                "relative_path": candidate["relative_path"],
                "variable": candidate["variable"],
                "predicate": candidate["predicate"],
                "exists": path.exists(),
            }
            checked.append(row)
            if path.exists():
                return {**row, "checked": checked}
    fallback = checked[0] if checked else {}
    return {**fallback, "exists": False, "checked": checked}


def _read_netcdf_variable(path: Path, variable: str) -> np.ndarray:
    try:
        from netCDF4 import Dataset  # type: ignore

        with Dataset(path, "r") as ds:
            return np.asarray(ds.variables[variable][:])
    except ModuleNotFoundError:
        pass

    try:
        import h5py  # type: ignore

        with h5py.File(path, "r") as h5:
            return np.asarray(h5[variable][()])
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Install netCDF4 or h5py to read the domain mask source.") from exc


def _apply_predicate(arr: np.ndarray, predicate: str) -> np.ndarray:
    data = np.squeeze(np.asarray(arr))
    if predicate == "positive":
        return np.isfinite(data) & (data > 0)
    if predicate == "finite":
        return np.isfinite(data)
    raise ValueError(f"Unknown domain mask predicate: {predicate}")


def aggregate_raw_mask_to_block4(raw_mask: np.ndarray, config: PipelineConfig | None = None) -> np.ndarray:
    cfg = config or load_pipeline_config()
    grid = _grid(cfg)
    arr = np.asarray(raw_mask, dtype=np.bool_)
    if arr.ndim == 1:
        arr = arr.reshape(grid["raw_h"], grid["raw_w"])
    if arr.shape != (grid["raw_h"], grid["raw_w"]):
        raise ValueError(f"Domain mask raw shape {arr.shape} != {(grid['raw_h'], grid['raw_w'])}")
    block = arr.reshape(grid["block_h"], grid["scale"], grid["block_w"], grid["scale"]).any(axis=(1, 3))
    return block.astype(np.uint8, copy=False)


def build_domain_mask_block4(
    config: PipelineConfig | None = None,
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    source = resolve_domain_mask_source(cfg)
    out_path = domain_mask_block4_path(cfg)
    manifest_path = domain_mask_manifest_path(cfg)
    if not execute:
        return {
            "execute": False,
            "source": source,
            "would_write": str(out_path),
            "would_write_manifest": str(manifest_path),
        }
    existing = validate_domain_mask_block4(cfg, require_exists=False)
    if existing["ok"] and existing["exists"] and not force:
        return {"execute": True, "status": "reused_existing", "path": str(out_path), "validation": existing}
    if not source.get("exists"):
        raise FileNotFoundError("No static domain mask source found. Checked: " + "; ".join(row["path"] for row in source.get("checked", [])))
    raw = _read_netcdf_variable(Path(source["path"]), str(source["variable"]))
    mask = aggregate_raw_mask_to_block4(_apply_predicate(raw, str(source["predicate"])), cfg)
    ensure_dir(shared_block4_root(cfg))
    atomic_save_npy(out_path, mask)
    manifest = {
        "created_at_utc": timestamp_utc(),
        "source": source,
        "output_path": str(out_path),
        "shape": [int(v) for v in mask.shape],
        "dtype": str(mask.dtype),
        "domain_block_count": int(mask.sum(dtype=np.uint64)),
        "mask_rule": "raw static source aggregated to block4 with ANY over each 4x4 raw-cell block",
    }
    atomic_write_json(manifest_path, manifest)
    return {"execute": True, "status": "built", "manifest": manifest}


def load_domain_mask_block4(
    config: PipelineConfig | None = None,
    require_exists: bool = False,
) -> np.ndarray | None:
    path = domain_mask_block4_path(config)
    if not path.exists():
        if require_exists:
            raise FileNotFoundError(f"Missing block4 domain mask: {path}")
        return None
    return np.load(path, mmap_mode="r", allow_pickle=False)


def validate_domain_mask_block4(
    config: PipelineConfig | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    path = domain_mask_block4_path(cfg)
    grid = _grid(cfg)
    errors: list[str] = []
    warnings: list[str] = []
    count: int | None = None
    dtype: str | None = None
    shape: tuple[int, ...] | None = None
    if not path.exists():
        message = f"missing domain mask: {path}"
        if require_exists:
            errors.append(message)
        else:
            warnings.append(message)
        return {
            "exists": False,
            "ok": not errors,
            "path": str(path),
            "errors": errors,
            "warnings": warnings,
        }
    try:
        mask = np.load(path, mmap_mode="r", allow_pickle=False)
        shape = tuple(int(v) for v in mask.shape)
        dtype = str(mask.dtype)
        if shape != (grid["block_h"], grid["block_w"]):
            errors.append(f"domain mask shape {shape} != {(grid['block_h'], grid['block_w'])}")
        if mask.dtype not in {np.dtype("uint8"), np.dtype("bool")}:
            errors.append(f"domain mask dtype {mask.dtype} must be uint8 or bool")
        count = int(np.asarray(mask, dtype=np.uint8).sum(dtype=np.uint64))
        if count <= 0:
            errors.append("domain mask has zero nonzero blocks")
        final_cfg = cfg.global_config.get("final_outputs", {})
        plausible_min = int(final_cfg.get("domain_mask_plausible_min", 1_800_000))
        plausible_max = int(final_cfg.get("domain_mask_plausible_max", 2_500_000))
        if count and (count < plausible_min or count > plausible_max):
            warnings.append(f"domain block count {count} outside plausible range {plausible_min}..{plausible_max}")
    except Exception as exc:
        errors.append(f"domain mask load error: {exc!r}")
    return {
        "exists": True,
        "ok": not errors,
        "path": str(path),
        "shape": shape,
        "dtype": dtype,
        "domain_block_count": count,
        "errors": errors,
        "warnings": warnings,
    }
