from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_save_npy, atomic_save_npz, atomic_write_csv, atomic_write_json, ensure_dir
from wildfire_pipeline.logging_utils import timestamp_utc
from wildfire_pipeline.path_resolver import resolve_output_root
from wildfire_pipeline.target_cube import aso_cube_path, load_aso_cube


def shared_candidate_universe_root(config: PipelineConfig | None = None) -> Path:
    pipeline_config = config or load_pipeline_config()
    return resolve_output_root(pipeline_config) / str(pipeline_config.global_config["paths"]["shared_candidate_universe_root"])


def _raw_shape(config: PipelineConfig) -> tuple[int, int]:
    return tuple(int(x) for x in config.global_config["grid"]["raw_grid_shape"])


def season_year_dir(season_year: int, config: PipelineConfig | None = None) -> Path:
    return shared_candidate_universe_root(config) / f"season_year_{int(season_year)}"


def compute_candidate_index_from_prior_counts(prior_aso_count: np.ndarray) -> np.ndarray:
    return np.flatnonzero(prior_aso_count >= 1).astype(np.int32, copy=False)


def update_prior_counts_from_aso_cube(
    running_counts: dict[str, np.ndarray],
    aso_cube: np.ndarray,
    season_year: int,
) -> dict[str, np.ndarray]:
    year_idx = int(season_year) - 2005
    aug = np.asarray(aso_cube[year_idx, 0, :], dtype=np.uint8)
    sep = np.asarray(aso_cube[year_idx, 1, :], dtype=np.uint8)
    oct_ = np.asarray(aso_cube[year_idx, 2, :], dtype=np.uint8)
    running_counts["prior_aug_count"] = np.minimum(running_counts["prior_aug_count"] + aug, 255).astype(np.uint8)
    running_counts["prior_sep_count"] = np.minimum(running_counts["prior_sep_count"] + sep, 255).astype(np.uint8)
    running_counts["prior_oct_count"] = np.minimum(running_counts["prior_oct_count"] + oct_, 255).astype(np.uint8)
    running_counts["prior_aug_or_oct_count"] = np.minimum(
        running_counts["prior_aug_or_oct_count"] + ((aug | oct_) > 0).astype(np.uint8), 255
    ).astype(np.uint8)
    running_counts["prior_aso_count"] = np.minimum(
        running_counts["prior_aso_count"] + ((aug | sep | oct_) > 0).astype(np.uint8), 255
    ).astype(np.uint8)
    return running_counts


def write_universe_year_bundle(
    season_year: int,
    candidate_raw_index: np.ndarray,
    running_counts: dict[str, np.ndarray],
    config: PipelineConfig | None = None,
) -> dict[str, Any]:
    pipeline_config = config or load_pipeline_config()
    out_dir = ensure_dir(season_year_dir(season_year, pipeline_config))
    raw_h, raw_w = _raw_shape(pipeline_config)
    rows = (candidate_raw_index // raw_w).astype(np.uint16, copy=False)
    cols = (candidate_raw_index % raw_w).astype(np.uint16, copy=False)
    atomic_save_npy(out_dir / "candidate_raw_index_int32.npy", candidate_raw_index.astype(np.int32, copy=False))
    atomic_save_npy(out_dir / "candidate_row_uint16.npy", rows)
    atomic_save_npy(out_dir / "candidate_col_uint16.npy", cols)
    for key in [
        "prior_aso_count",
        "prior_aug_count",
        "prior_sep_count",
        "prior_oct_count",
        "prior_aug_or_oct_count",
    ]:
        atomic_save_npy(out_dir / f"{key}_uint8.npy", running_counts[key][candidate_raw_index].astype(np.uint8, copy=False))
    manifest = {
        "season_year": int(season_year),
        "created_at_utc": timestamp_utc(),
        "candidate_policy": "prior_ASO_count_ge_1",
        "candidate_count": int(candidate_raw_index.size),
        "leakage_rule": f"ASO history uses 2005..{int(season_year)-1}",
    }
    atomic_write_json(out_dir / "universe_manifest.json", manifest)
    return manifest


def validate_universe_year_bundle(
    season_year: int,
    config: PipelineConfig | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    pipeline_config = config or load_pipeline_config()
    out_dir = season_year_dir(season_year, pipeline_config)
    required = {
        "candidate_raw_index": out_dir / "candidate_raw_index_int32.npy",
        "candidate_row": out_dir / "candidate_row_uint16.npy",
        "candidate_col": out_dir / "candidate_col_uint16.npy",
        "prior_aso_count": out_dir / "prior_aso_count_uint8.npy",
    }
    missing = [name for name, path in required.items() if not path.exists()]
    if missing:
        return {"season_year": int(season_year), "exists": False, "ok": not require_exists, "missing": missing}
    raw_h, raw_w = _raw_shape(pipeline_config)
    cell_count = raw_h * raw_w
    idx = np.load(required["candidate_raw_index"], mmap_mode="r", allow_pickle=False)
    rows = np.load(required["candidate_row"], mmap_mode="r", allow_pickle=False)
    cols = np.load(required["candidate_col"], mmap_mode="r", allow_pickle=False)
    prior = np.load(required["prior_aso_count"], mmap_mode="r", allow_pickle=False)
    errors: list[str] = []
    if idx.dtype != np.int32:
        errors.append("candidate index dtype is not int32")
    if rows.dtype != np.uint16:
        errors.append("row dtype is not uint16")
    if cols.dtype != np.uint16:
        errors.append("col dtype is not uint16")
    if prior.dtype != np.uint8:
        errors.append("prior_aso_count dtype is not uint8")
    if len(idx) and int(idx[-1]) >= cell_count:
        errors.append("candidate index exceeds raw cell count")
    if np.any(np.diff(idx) <= 0):
        errors.append("candidate indices are not strictly sorted unique")
    if len(idx) and np.any(prior < 1):
        errors.append("candidate prior_aso_count contains values < 1")
    if len(idx) and (np.any(rows != (idx // raw_w)) or np.any(cols != (idx % raw_w))):
        errors.append("row/col do not match raw index")
    return {
        "season_year": int(season_year),
        "exists": True,
        "ok": not errors,
        "candidate_count": int(len(idx)),
        "errors": errors,
    }


def load_candidate_index(season_year: int, config: PipelineConfig | None = None) -> np.ndarray:
    return np.load(season_year_dir(season_year, config) / "candidate_raw_index_int32.npy", mmap_mode="r", allow_pickle=False)


def load_candidate_rows_cols(season_year: int, config: PipelineConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    year_dir = season_year_dir(season_year, config)
    return (
        np.load(year_dir / "candidate_row_uint16.npy", mmap_mode="r", allow_pickle=False),
        np.load(year_dir / "candidate_col_uint16.npy", mmap_mode="r", allow_pickle=False),
    )


def load_prior_counts(season_year: int, config: PipelineConfig | None = None) -> dict[str, np.ndarray]:
    year_dir = season_year_dir(season_year, config)
    return {
        "prior_aso_count": np.load(year_dir / "prior_aso_count_uint8.npy", mmap_mode="r", allow_pickle=False),
        "prior_aug_count": np.load(year_dir / "prior_aug_count_uint8.npy", mmap_mode="r", allow_pickle=False),
        "prior_sep_count": np.load(year_dir / "prior_sep_count_uint8.npy", mmap_mode="r", allow_pickle=False),
        "prior_oct_count": np.load(year_dir / "prior_oct_count_uint8.npy", mmap_mode="r", allow_pickle=False),
        "prior_aug_or_oct_count": np.load(year_dir / "prior_aug_or_oct_count_uint8.npy", mmap_mode="r", allow_pickle=False),
    }


def build_shared_prior_aso_candidate_universe(
    config: PipelineConfig | None = None,
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    pipeline_config = config or load_pipeline_config()
    root = shared_candidate_universe_root(pipeline_config)
    if not execute:
        return {
            "execute": False,
            "would_write_root": str(root),
            "season_years": list(range(2010, 2023)),
            "requires_aso_cube": str(aso_cube_path(pipeline_config)),
        }
    aso_path = aso_cube_path(pipeline_config)
    if not aso_path.exists():
        raise FileNotFoundError(f"ASO cube required before candidate universe build: {aso_path}")
    ensure_dir(root)
    raw_h, raw_w = _raw_shape(pipeline_config)
    cell_count = raw_h * raw_w
    running = {
        "prior_aso_count": np.zeros(cell_count, dtype=np.uint8),
        "prior_aug_count": np.zeros(cell_count, dtype=np.uint8),
        "prior_sep_count": np.zeros(cell_count, dtype=np.uint8),
        "prior_oct_count": np.zeros(cell_count, dtype=np.uint8),
        "prior_aug_or_oct_count": np.zeros(cell_count, dtype=np.uint8),
    }
    aso_cube = load_aso_cube(aso_path)
    rows = []
    for season_year in range(2005, 2023):
        if 2010 <= season_year <= 2022:
            if force or not (season_year_dir(season_year, pipeline_config) / "candidate_raw_index_int32.npy").exists():
                idx = compute_candidate_index_from_prior_counts(running["prior_aso_count"])
                manifest = write_universe_year_bundle(season_year, idx, running, pipeline_config)
            else:
                manifest = validate_universe_year_bundle(season_year, pipeline_config)
            rows.append({"season_year": season_year, "candidate_count": int(manifest.get("candidate_count", 0))})
        running = update_prior_counts_from_aso_cube(running, aso_cube, season_year)
    atomic_write_csv(pd.DataFrame(rows), root / "candidate_count_summary.csv")
    atomic_save_npz(root / "raw_grid_metadata_lat_lon.npz", raw_grid_shape=np.array([raw_h, raw_w], dtype=np.int32))
    atomic_write_json(root / "candidate_universe_manifest.json", {"created_at_utc": timestamp_utc(), "rows": rows})
    write_legacy_root_mapping(pipeline_config)
    return {"execute": True, "root": str(root), "season_years": rows}


def write_legacy_root_mapping(config: PipelineConfig | None = None) -> Path:
    pipeline_config = config or load_pipeline_config()
    root = shared_candidate_universe_root(pipeline_config)
    mapping = {}
    for pair_id, pair in pipeline_config.pairs.items():
        mapping[pair_id] = {
            "legacy_raw_universe_root": pair.roots["raw_universe_root"],
            "shared_candidate_universe_root": str(root),
            "label_sidecar_root": str(root / "labels" / f"pair_{pair_id}"),
        }
    return atomic_write_json(root / "legacy_root_mapping.json", mapping)


def validate_shared_candidate_universe(
    config: PipelineConfig | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    pipeline_config = config or load_pipeline_config()
    root = shared_candidate_universe_root(pipeline_config)
    if not root.exists():
        return {"root": str(root), "exists": False, "ok": not require_exists, "warnings": ["missing"] if not require_exists else [], "errors": ["missing"] if require_exists else []}
    year_rows = [validate_universe_year_bundle(y, pipeline_config, require_exists=require_exists) for y in range(2010, 2023)]
    errors = []
    previous = -1
    for row in year_rows:
        errors.extend(row.get("errors", []))
        count = row.get("candidate_count")
        if count is not None:
            if int(count) < previous:
                errors.append("candidate count decreased by season year")
            previous = int(count)
        elif require_exists:
            errors.append(f"missing bundle for season_year={row['season_year']}")
    return {"root": str(root), "exists": True, "ok": not errors, "year_rows": year_rows, "errors": errors}
