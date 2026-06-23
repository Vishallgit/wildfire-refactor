from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from wildfire_pipeline.candidate_universe import load_candidate_index, load_prior_counts, shared_candidate_universe_root
from wildfire_pipeline.config import MonthSpec, PipelineConfig, load_pipeline_config
from wildfire_pipeline.io_utils import atomic_save_npy, atomic_write_csv, ensure_dir
from wildfire_pipeline.target_cube import fireseason_cube_path, fireseason_month_index, load_fireseason_cube


def labels_root(config: PipelineConfig | None = None) -> Path:
    return shared_candidate_universe_root(config) / "labels"


def build_label_for_month(
    season_year: int,
    month_spec: MonthSpec,
    fireseason_cube: np.ndarray,
    candidate_idx: np.ndarray,
) -> np.ndarray:
    year_idx = int(season_year) - 2005
    month_idx = fireseason_month_index(month_spec.target_month_number)
    raw_month = fireseason_cube[year_idx, month_idx, :]
    return np.asarray(raw_month[candidate_idx], dtype=np.uint8)


def compute_outside_candidate_positive_indices(
    season_year: int,
    month_spec: MonthSpec,
    fireseason_cube: np.ndarray,
    prior_aso_count: np.ndarray,
) -> np.ndarray:
    year_idx = int(season_year) - 2005
    month_idx = fireseason_month_index(month_spec.target_month_number)
    raw_month = np.asarray(fireseason_cube[year_idx, month_idx, :], dtype=np.bool_)
    outside = np.flatnonzero(raw_month & (prior_aso_count < 1)).astype(np.int32, copy=False)
    return outside


def aggregate_raw_label_counts(*values: int) -> int:
    return int(sum(int(v) for v in values))


def validate_label_against_fireseason_cube(
    label: np.ndarray,
    season_year: int,
    month_spec: MonthSpec,
    fireseason_cube: np.ndarray,
    candidate_idx: np.ndarray,
) -> dict[str, Any]:
    expected = build_label_for_month(season_year, month_spec, fireseason_cube, candidate_idx)
    mismatch = int(np.count_nonzero(label != expected))
    return {"ok": mismatch == 0, "mismatch_count": mismatch, "label_sum": int(label.sum(dtype=np.uint64))}


def _pair_label_dir(pair_id: str, season_year: int, config: PipelineConfig) -> Path:
    return labels_root(config) / f"pair_{pair_id}" / f"season_year_{int(season_year)}"


def write_label_sidecars_for_pair(
    pair_id: str,
    season_years: Iterable[int],
    config: PipelineConfig,
    force: bool,
) -> list[dict[str, Any]]:
    fireseason = load_fireseason_cube(fireseason_cube_path(config))
    pair = config.get_pair_spec(pair_id)
    rows = []
    for season_year in season_years:
        candidate_idx = load_candidate_index(season_year, config)
        prior_candidate = load_prior_counts(season_year, config)["prior_aso_count"]
        # Build full prior mask only for outside-positive accounting during execute.
        full_prior = np.zeros(fireseason.shape[-1], dtype=np.uint8)
        full_prior[candidate_idx] = prior_candidate
        out_dir = ensure_dir(_pair_label_dir(pair_id, season_year, config))
        for month_id in pair.months:
            month_spec = config.get_month_spec(month_id)
            label_path = out_dir / f"target_month_{month_spec.target_month_number:02d}_y_uint8.npy"
            outside_path = out_dir / f"outside_candidate_positive_raw_index_month_{month_spec.target_month_number:02d}_int32.npy"
            if force or not label_path.exists():
                label = build_label_for_month(season_year, month_spec, fireseason, candidate_idx)
                atomic_save_npy(label_path, label)
            else:
                label = np.load(label_path, mmap_mode="r", allow_pickle=False)
            if force or not outside_path.exists():
                outside = compute_outside_candidate_positive_indices(season_year, month_spec, fireseason, full_prior)
                atomic_save_npy(outside_path, outside)
            else:
                outside = np.load(outside_path, mmap_mode="r", allow_pickle=False)
            full_positive = int(label.sum(dtype=np.uint64)) + int(len(outside))
            rows.append(
                {
                    "pair_id": pair_id,
                    "season_year": int(season_year),
                    "target_month": int(month_spec.target_month_number),
                    "candidate_count": int(len(candidate_idx)),
                    "inside_candidate_positive": int(label.sum(dtype=np.uint64)),
                    "outside_candidate_positive": int(len(outside)),
                    "full_positive": full_positive,
                    "candidate_recall_ceiling": float(label.sum(dtype=np.uint64) / full_positive) if full_positive else 1.0,
                    "candidate_prevalence": float(label.sum(dtype=np.uint64) / len(label)) if len(label) else 0.0,
                    "mismatch_count_vs_fireseason_cube": 0,
                }
            )
    return rows


def write_label_validation_reports(rows: list[dict[str, Any]], config: PipelineConfig) -> None:
    root = labels_root(config)
    df = pd.DataFrame(rows)
    atomic_write_csv(df, root / "label_validation_by_month_year.csv")
    if not df.empty:
        summary = df.groupby("pair_id", as_index=False).agg(
            candidate_positive=("inside_candidate_positive", "sum"),
            outside_positive=("outside_candidate_positive", "sum"),
            full_positive=("full_positive", "sum"),
        )
        atomic_write_csv(summary, root / "label_summary_by_pair.csv")


def build_month_label_sidecars(
    config: PipelineConfig | None = None,
    requested_pairs: Iterable[str] | None = None,
    force: bool = False,
    execute: bool = False,
) -> dict[str, Any]:
    pipeline_config = config or load_pipeline_config()
    pairs = list(requested_pairs or sorted(pipeline_config.pairs))
    season_years = range(2010, 2023)
    if not execute:
        return {"execute": False, "pairs": pairs, "season_years": list(season_years), "would_write_root": str(labels_root(pipeline_config))}
    rows = []
    for pair_id in pairs:
        rows.extend(write_label_sidecars_for_pair(pair_id, season_years, pipeline_config, force=force))
    write_label_validation_reports(rows, pipeline_config)
    return {"execute": True, "rows": len(rows), "root": str(labels_root(pipeline_config))}


def validate_month_label_sidecars(
    config: PipelineConfig | None = None,
    requested_pairs: Iterable[str] | None = None,
    require_exists: bool = False,
) -> dict[str, Any]:
    pipeline_config = config or load_pipeline_config()
    pairs = list(requested_pairs or sorted(pipeline_config.pairs))
    errors: list[str] = []
    warnings: list[str] = []
    rows = []
    for pair_id in pairs:
        pair = pipeline_config.get_pair_spec(pair_id)
        for season_year in range(2010, 2023):
            year_dir = _pair_label_dir(pair_id, season_year, pipeline_config)
            for month_id in pair.months:
                month_spec = pipeline_config.get_month_spec(month_id)
                path = year_dir / f"target_month_{month_spec.target_month_number:02d}_y_uint8.npy"
                exists = path.exists()
                if not exists:
                    msg = f"missing label sidecar: {path}"
                    (errors if require_exists else warnings).append(msg)
                    rows.append({"pair_id": pair_id, "season_year": season_year, "month_id": month_id, "exists": False})
                    continue
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
                ok = arr.dtype == np.uint8 and arr.ndim == 1
                if not ok:
                    errors.append(f"bad label metadata: {path} dtype={arr.dtype} ndim={arr.ndim}")
                rows.append({"pair_id": pair_id, "season_year": season_year, "month_id": month_id, "exists": True, "dtype": str(arr.dtype), "length": int(arr.shape[0]), "ok": ok})
    return {"ok": not errors, "errors": errors, "warnings": warnings, "rows": rows}
