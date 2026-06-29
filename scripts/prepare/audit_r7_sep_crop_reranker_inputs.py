#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import socket
import subprocess
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
TRAIN_SCRIPT_ROOT = SCRIPT_ROOT / "train"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT))
sys.path.insert(0, str(TRAIN_SCRIPT_ROOT))

from train_month_region_specialist import feature_paths, resolve_view  # noqa: E402
from wildfire_pipeline.dynamic_catalog import DYNAMIC_SOURCES  # noqa: E402
from train_r7_sep_strong_tabular_rankers import (  # noqa: E402
    ScoreBundle,
    calibration_table_from_bundles,
    choose_best_new_gbdt,
    load_score_file,
    make_ensemble,
    rank_percentile,
)


DEFAULT_PARENT = Path(os.environ.get("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs")) / "canonical_monthly_feature_store_v2"
MONTH_VIEW = "sep_v2"
REGION = "R7"
REGION_ID = 7
EXPECTED_R7_CELLS = 128_028
EXPECTED_FEATURES = 408
EXPECTED_STATIC_FEATURES = 52
EXPECTED_DYNAMIC_CHANNELS = 18
EXPECTED_SEQUENCE_MONTHS = 12
EXPECTED_POSITIVES = {
    2008: 72,
    2009: 544,
    2010: 56,
    2011: 932,
    2012: 836,
    2013: 286,
    2014: 141,
    2015: 260,
    2016: 153,
    2017: 272,
    2018: 132,
    2019: 739,
    2020: 149,
    2021: 198,
    2022: 35,
}
DEFAULT_TRAIN_YEARS = list(range(2008, 2019))
DEFAULT_CAL_YEARS = [2019, 2020]
DEFAULT_TEST_YEARS = [2021, 2022]
DEFAULT_CANDIDATE_MS = [2000, 5000, 7500, 10000, 15000, 20000, 30000, 40000, 60000]
DEFAULT_CROP_SIZES = [32, 48]


@dataclass(frozen=True)
class YearData:
    year: int
    split: str
    target_month: str
    row_index: np.ndarray
    labels: np.ndarray
    static_path: Path
    monthly_path: Path
    label_path: Path
    feature_count: int


@dataclass
class GridContext:
    full_shape: tuple[int, int]
    region_full: np.ndarray
    domain_rows: np.ndarray
    domain_cols: np.ndarray
    grid_to_domain: np.ndarray
    row_to_pos: dict[int, int]


class MMapCache:
    def __init__(self, max_open: int = 96) -> None:
        self.max_open = max(1, int(max_open))
        self._items: OrderedDict[Path, np.ndarray] = OrderedDict()

    def get(self, path: Path) -> np.ndarray:
        path = Path(path)
        if path in self._items:
            arr = self._items.pop(path)
            self._items[path] = arr
            return arr
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        self._items[path] = arr
        while len(self._items) > self.max_open:
            _, old = self._items.popitem(last=False)
            mmap_obj = getattr(old, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
        return arr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Sep V2 R7 crop-reranker inputs without full crop training.")
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--feature-root", type=Path, default=None)
    parser.add_argument("--existing-pred-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--previous-hardneg-run", type=Path, default=DEFAULT_PARENT / "r7_sep_tabular_hardneg")
    parser.add_argument("--strong-tabular-run", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_PARENT / "r7_sep_crop_reranker_audit")
    parser.add_argument("--train-years", nargs="+", type=int, default=DEFAULT_TRAIN_YEARS)
    parser.add_argument("--cal-years", nargs="+", type=int, default=DEFAULT_CAL_YEARS)
    parser.add_argument("--test-years", nargs="+", type=int, default=DEFAULT_TEST_YEARS)
    parser.add_argument("--candidate-ms", nargs="+", type=int, default=DEFAULT_CANDIDATE_MS)
    parser.add_argument("--crop-sizes", nargs="+", type=int, default=DEFAULT_CROP_SIZES)
    parser.add_argument("--sample-per-type", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--run-tiny-overfit", action="store_true")
    parser.add_argument("--print-max-rows", type=int, default=240)
    return parser.parse_args()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL).decode("utf-8").strip()
    except Exception:
        return None


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, tuple)):
        return list(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=json_safe)
        f.write("\n")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def print_table(title: str, df: pd.DataFrame, max_rows: int = 240) -> None:
    print(f"\n=== {title} ===", flush=True)
    if df is None or df.empty:
        print("(none)", flush=True)
        return
    out = df.head(max_rows)
    with pd.option_context("display.max_columns", 80, "display.width", 240, "display.max_colwidth", 120):
        print(out.to_string(index=False), flush=True)
    if len(df) > len(out):
        print(f"... {len(df) - len(out)} more rows", flush=True)


def write_table(df: pd.DataFrame, path: Path, warnings: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        try:
            df.to_parquet(path, index=False)
            return path
        except Exception as exc:
            csv_path = path.with_suffix(".csv")
            df.to_csv(csv_path, index=False)
            warnings.append(f"parquet_unavailable: wrote {csv_path} instead of {path}: {exc}")
            return csv_path
    df.to_csv(path, index=False)
    return path


def split_for_year(year: int) -> str:
    if 2008 <= int(year) <= 2018:
        return "train"
    if 2019 <= int(year) <= 2020:
        return "calibration"
    if 2021 <= int(year) <= 2022:
        return "test_reporting_only"
    raise ValueError(f"No known split for year {year}")


def static_feature_path(parent_root: Path) -> Path:
    return parent_root / "parent_arrays" / "static" / "x_static_features_float32.npy"


def static_feature_names_path(parent_root: Path) -> Path:
    return parent_root / "parent_arrays" / "static" / "static_feature_names.json"


def domain_row_path(parent_root: Path) -> Path:
    return parent_root / "parent_arrays" / "static" / "domain_block_row_uint16.npy"


def domain_col_path(parent_root: Path) -> Path:
    return parent_root / "parent_arrays" / "static" / "domain_block_col_uint16.npy"


def full_region_mask_path(parent_root: Path) -> Path:
    return parent_root / "models" / "sep" / "stage8h_operational_regions_v2" / "maps" / "region_id_sep_v2_operational_8_block4_uint8.npy"


def dynamic_cache_path(parent_root: Path, source_name: str, month: str) -> Path:
    return parent_root / "parent_arrays" / "source_month_cache" / "dynamic" / source_name / f"{month}_block_mean_float32.npy"


def burn_cache_path(parent_root: Path, month: str) -> Path:
    return parent_root / "parent_arrays" / "source_month_cache" / "burn_history" / f"burned_block4_{month}_uint8.npy"


def shift_yyyymm(value: str, delta_months: int) -> str:
    year_s, month_s = str(value).split("-")
    idx = int(year_s) * 12 + int(month_s) - 1 + int(delta_months)
    return f"{idx // 12:04d}-{idx % 12 + 1:02d}"


def source_months_for_sep_year(year: int) -> list[str]:
    target = f"{int(year)}-09"
    anchor = shift_yyyymm(target, -3)
    return [shift_yyyymm(anchor, -offset) for offset in range(11, -1, -1)]


def load_array_header(path: Path) -> dict[str, Any]:
    row: dict[str, Any] = {"path": str(path), "usable": False, "shape": "", "dtype": "", "notes": ""}
    if not path.exists():
        row["notes"] = "missing"
        return row
    try:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        row.update({"usable": True, "shape": "x".join(str(v) for v in arr.shape), "dtype": str(arr.dtype), "notes": f"nbytes={int(arr.nbytes)}"})
    except Exception as exc:
        row["notes"] = repr(exc)
    return row


def load_year_data(parent: Path, year: int) -> YearData:
    split = split_for_year(year)
    view = resolve_view(parent, MONTH_VIEW, REGION, split)
    target_month = f"{int(year)}-09"
    if target_month not in view.target_months:
        raise KeyError(f"{target_month} missing from {view.manifest_path}")
    static_path, monthly_path, label_path = feature_paths(view, target_month)
    row_index = np.asarray(view.row_index, dtype=np.uint32)
    labels_all = np.load(label_path, mmap_mode="r", allow_pickle=False)
    labels = np.asarray(labels_all[row_index.astype(np.int64, copy=False)], dtype=np.uint8)
    static = np.load(static_path, mmap_mode="r", allow_pickle=False)
    monthly = np.load(monthly_path, mmap_mode="r", allow_pickle=False)
    feature_count = int(static.shape[1] + monthly.shape[1])
    positives = int(labels.sum())
    problems: list[str] = []
    if row_index.shape[0] != EXPECTED_R7_CELLS:
        problems.append(f"row count {row_index.shape[0]} != {EXPECTED_R7_CELLS}")
    expected = EXPECTED_POSITIVES.get(year)
    if expected is not None and positives != expected:
        problems.append(f"positives {positives} != expected {expected}")
    if feature_count != EXPECTED_FEATURES:
        problems.append(f"feature_count {feature_count} != {EXPECTED_FEATURES}")
    if problems:
        raise ValueError(f"{year}: " + "; ".join(problems))
    return YearData(
        year=int(year),
        split=split,
        target_month=target_month,
        row_index=row_index,
        labels=labels,
        static_path=static_path,
        monthly_path=monthly_path,
        label_path=label_path,
        feature_count=feature_count,
    )


def load_all_years(parent: Path, years: list[int]) -> dict[int, YearData]:
    return {int(year): load_year_data(parent, int(year)) for year in years}


def data_sanity(year_data: dict[int, YearData]) -> pd.DataFrame:
    rows = []
    for year, yd in sorted(year_data.items()):
        expected = EXPECTED_POSITIVES.get(year)
        positives = int(yd.labels.sum())
        rows.append(
            {
                "year": year,
                "split": yd.split,
                "n_cells": int(yd.row_index.shape[0]),
                "positives": positives,
                "expected_positives": expected,
                "match_ok": bool(yd.row_index.shape[0] == EXPECTED_R7_CELLS and positives == expected and yd.feature_count == EXPECTED_FEATURES),
                "feature_count": int(yd.feature_count),
            }
        )
    return pd.DataFrame(rows)


def build_grid_context(parent: Path, reference_row_index: np.ndarray) -> GridContext:
    region_full = np.asarray(np.load(full_region_mask_path(parent), mmap_mode="r", allow_pickle=False), dtype=np.uint8)
    rows = np.asarray(np.load(domain_row_path(parent), mmap_mode="r", allow_pickle=False), dtype=np.uint16)
    cols = np.asarray(np.load(domain_col_path(parent), mmap_mode="r", allow_pickle=False), dtype=np.uint16)
    grid_to_domain = np.full(region_full.shape, -1, dtype=np.int32)
    grid_to_domain[rows.astype(np.int64), cols.astype(np.int64)] = np.arange(rows.shape[0], dtype=np.int32)
    rr = rows[reference_row_index.astype(np.int64)]
    cc = cols[reference_row_index.astype(np.int64)]
    if not np.all(region_full[rr.astype(np.int64), cc.astype(np.int64)] == REGION_ID):
        raise ValueError("Canonical R7 row index contains cells outside region_id=7.")
    row_to_pos = {int(row_id): int(pos) for pos, row_id in enumerate(np.asarray(reference_row_index, dtype=np.uint32))}
    return GridContext(tuple(int(v) for v in region_full.shape), region_full, rows, cols, grid_to_domain, row_to_pos)


def data_source_manifest(parent: Path, year_data: dict[int, YearData]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base_sources = [
        ("static_features_52", static_feature_path(parent)),
        ("static_feature_names", static_feature_names_path(parent)),
        ("domain_rows", domain_row_path(parent)),
        ("domain_cols", domain_col_path(parent)),
        ("r7_region_mask", full_region_mask_path(parent)),
        ("convgru_loader_script", PROJECT_ROOT / "models" / "sep" / "scripts" / "train_sep_v2_r7_spatiotemporal_convgru_unet.py"),
        ("convgru_config", PROJECT_ROOT / "configs" / "stage6r7_sep_v2_spatiotemporal_convgru_unet.yaml"),
    ]
    for source_type, path in base_sources:
        if path.suffix == ".npy":
            header = load_array_header(path)
            rows.append({"source_type": source_type, "path": str(path), "file_type": path.suffix, **{k: header.get(k, "") for k in ["usable", "shape", "dtype", "notes"]}})
        else:
            rows.append({"source_type": source_type, "path": str(path), "file_type": path.suffix, "usable": path.exists(), "shape": "", "dtype": "", "notes": "exists" if path.exists() else "missing"})
    for year, yd in sorted(year_data.items()):
        rows.append({"source_type": f"canonical_408_static_year_{year}", "path": str(yd.static_path), "file_type": ".npy", **{k: load_array_header(yd.static_path).get(k, "") for k in ["usable", "shape", "dtype", "notes"]}})
        rows.append({"source_type": f"canonical_408_monthly_year_{year}", "path": str(yd.monthly_path), "file_type": ".npy", **{k: load_array_header(yd.monthly_path).get(k, "") for k in ["usable", "shape", "dtype", "notes"]}})
        rows.append({"source_type": f"labels_year_{year}", "path": str(yd.label_path), "file_type": ".npy", **{k: load_array_header(yd.label_path).get(k, "") for k in ["usable", "shape", "dtype", "notes"]}})
    all_months = sorted({month for year in year_data for month in source_months_for_sep_year(year)})
    for source_name, *_ in DYNAMIC_SOURCES:
        sample_path = dynamic_cache_path(parent, source_name, all_months[-1])
        header = load_array_header(sample_path)
        months_available = sum(dynamic_cache_path(parent, source_name, month).exists() for month in all_months)
        rows.append(
            {
                "source_type": f"raw_dynamic_{source_name}",
                "path": str(sample_path.parent),
                "file_type": "npy_month_cache",
                "usable": bool(months_available == len(all_months) and header.get("usable")),
                "shape": header.get("shape", ""),
                "dtype": header.get("dtype", ""),
                "notes": f"months_available={months_available}/{len(all_months)} sample={sample_path}",
            }
        )
    sample_burn = burn_cache_path(parent, all_months[-1])
    header = load_array_header(sample_burn)
    months_available = sum(burn_cache_path(parent, month).exists() for month in all_months)
    rows.append(
        {
            "source_type": "raw_burn_history",
            "path": str(sample_burn.parent),
            "file_type": "npy_month_cache",
            "usable": bool(months_available == len(all_months) and header.get("usable")),
            "shape": header.get("shape", ""),
            "dtype": header.get("dtype", ""),
            "notes": f"months_available={months_available}/{len(all_months)} sample={sample_burn}",
        }
    )
    return pd.DataFrame(rows)


def temporal_window_validation(parent: Path, years: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for year in years:
        months = source_months_for_sep_year(year)
        missing: list[str] = []
        found_count = 0
        for month in months:
            ok = burn_cache_path(parent, month).exists() and all(dynamic_cache_path(parent, src[0], month).exists() for src in DYNAMIC_SOURCES)
            if ok:
                found_count += 1
            else:
                missing.append(month)
        forbidden = {f"{year}-07", f"{year}-08", f"{year}-09"}
        rows.append(
            {
                "target_year": int(year),
                "expected_start_month": months[0],
                "expected_end_month": months[-1],
                "n_months_found": int(found_count),
                "missing_months": ",".join(missing),
                "gap_excluded_ok": bool(not any(month in months for month in forbidden)),
                "jul_aug_sep_target_not_included": bool(not any(month in months for month in forbidden)),
            }
        )
    return pd.DataFrame(rows)


def latest_run(path: Path | None, required_file: str | None = None) -> Path | None:
    if path is None or not path.exists():
        return None
    if required_file is None or (path / required_file).exists():
        if path.name[:8].isdigit() or required_file is not None:
            return path
    children = [p for p in path.iterdir() if p.is_dir() and (required_file is None or (p / required_file).exists())]
    return sorted(children)[-1] if children else None


def load_strong_results(strong_run: Path) -> list[Any]:
    from train_r7_sep_strong_tabular_rankers import TrainResult

    summary_path = strong_run / "training_summary.csv"
    if not summary_path.exists():
        return []
    df = pd.read_csv(summary_path)
    rows = []
    for row in df.itertuples(index=False):
        rows.append(
            TrainResult(
                model=str(row.model),
                backend=str(row.backend),
                objective=str(row.objective),
                train_rows=int(row.train_rows),
                positives=int(row.positives),
                negatives=int(row.negatives),
                hard_neg_cap=int(row.hard_neg_cap),
                hard_neg_weight=float(row.hard_neg_weight),
                cf_used=bool(row.cf_used),
                best_iteration=int(row.best_iteration),
                val_auprc=float(row.val_auprc),
                val_auroc=float(row.val_auroc),
                prediction_path=str(row.prediction_path),
            )
        )
    return rows


def discover_candidate_sources(args: argparse.Namespace, run_dir: Path, years: list[int], warnings: list[str]) -> tuple[list[ScoreBundle], pd.DataFrame]:
    from train_r7_sep_strong_tabular_rankers import build_base_bundles

    strong_run = args.strong_tabular_run or latest_run(args.parent_root / "r7_sep_strong_tabular_rankers", "training_summary.csv")
    train_results = load_strong_results(strong_run) if strong_run is not None else []
    build_args = argparse.Namespace(existing_pred_root=args.existing_pred_root, eval_years=years)
    bundles, availability = build_base_bundles(build_args, run_dir, train_results)
    named = {b.name: b for b in bundles}

    extra_bundles: list[ScoreBundle] = []
    if strong_run is not None:
        for name in ["ens_best_two_calibration_single_models", "ens_baseline_listwise_gbdt", "ens_robust_existing"]:
            path = strong_run / "ensembles" / "predictions" / MONTH_VIEW / REGION / f"{name}_scores.npz"
            extra_bundles.append(load_score_file(name, [(path, "score")], years))
    else:
        warnings.append("strong_tabular_run_not_found: ensemble sources unavailable")

    usable_for_best = [b for b in bundles if b.usable]
    best_new_name = choose_best_new_gbdt(calibration_table_from_bundles(usable_for_best)) if usable_for_best else None
    if best_new_name and best_new_name in named:
        best_bundle = named[best_new_name]
        extra_bundles.append(ScoreBundle("best_new_lightgbm", best_bundle.path_notes, best_bundle.usable, f"alias_for={best_new_name}; {best_bundle.notes}", best_bundle.years))
    else:
        warnings.append("best_new_lightgbm_unavailable: no usable strong_gbdt source found")

    if "baseline_mlp" in named and "listwise_quick" in named and named["baseline_mlp"].usable and named["listwise_quick"].usable:
        extra_bundles.append(make_ensemble("baseline_listwise_rankavg", [(named["baseline_mlp"], 0.5), (named["listwise_quick"], 0.5)], years))
    else:
        warnings.append("baseline_listwise_rankavg_unavailable: baseline_mlp or listwise_quick unusable")

    all_bundles = bundles + extra_bundles
    # Keep one source per public audit name.
    dedup: dict[str, ScoreBundle] = {}
    for b in all_bundles:
        dedup[b.name] = b
    all_bundles = list(dedup.values())
    manifest_rows = []
    for b in all_bundles:
        manifest_rows.append(
            {
                "candidate_source": b.name,
                "found_path": b.path_notes,
                "usable": bool(b.usable),
                "years_available": ",".join(str(y) for y in sorted(b.years)),
                "notes": b.notes,
            }
        )
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(run_dir / "candidate_source_manifest.csv", index=False)
    return all_bundles, manifest


def deterministic_order(score: np.ndarray, row_id: np.ndarray) -> np.ndarray:
    return np.lexsort((row_id.astype(np.uint64, copy=False), -score.astype(np.float64, copy=False)))


def candidate_coverage(bundles: list[ScoreBundle], candidate_ms: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for bundle in bundles:
        if not bundle.usable:
            continue
        for year, payload in sorted(bundle.years.items()):
            row_id = np.asarray(payload["row_id"], dtype=np.uint32)
            score = np.asarray(payload["score"], dtype=np.float64)
            label = np.asarray(payload["label"], dtype=np.uint8).astype(bool)
            order = deterministic_order(score, row_id)
            positives = int(label.sum())
            prevalence = positives / float(label.shape[0]) if label.shape[0] else 0.0
            for m in candidate_ms:
                mm = min(int(m), int(label.shape[0]))
                pred = order[:mm]
                tp = int(label[pred].sum())
                precision = tp / mm if mm else 0.0
                rows.append(
                    {
                        "source": bundle.name,
                        "year": int(year),
                        "M": int(m),
                        "positives": positives,
                        "TP_in_candidate_pool": tp,
                        "recall": tp / positives if positives else 0.0,
                        "precision": precision,
                        "prevalence": prevalence,
                        "precision_lift": precision / prevalence if prevalence else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def calibration_summary(coverage: pd.DataFrame, cal_years: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if coverage.empty:
        return pd.DataFrame()
    for (source, m), group in coverage[coverage["year"].isin(cal_years)].groupby(["source", "M"]):
        by_year = {int(r.year): r for r in group.itertuples(index=False)}
        if not all(y in by_year for y in cal_years):
            continue
        y1, y2 = int(cal_years[0]), int(cal_years[1])
        rows.append(
            {
                "source": source,
                "M": int(m),
                f"TP_{y1}": int(by_year[y1].TP_in_candidate_pool),
                f"recall_{y1}": float(by_year[y1].recall),
                f"precision_{y1}": float(by_year[y1].precision),
                f"lift_{y1}": float(by_year[y1].precision_lift),
                f"TP_{y2}": int(by_year[y2].TP_in_candidate_pool),
                f"recall_{y2}": float(by_year[y2].recall),
                f"precision_{y2}": float(by_year[y2].precision),
                f"lift_{y2}": float(by_year[y2].precision_lift),
                "min_recall_cal": float(min(by_year[y1].recall, by_year[y2].recall)),
                "min_lift_cal": float(min(by_year[y1].precision_lift, by_year[y2].precision_lift)),
                "mean_recall_cal": float((by_year[y1].recall + by_year[y2].recall) / 2.0),
                "mean_lift_cal": float((by_year[y1].precision_lift + by_year[y2].precision_lift) / 2.0),
            }
        )
    return pd.DataFrame(rows).sort_values(["M", "min_recall_cal", "min_lift_cal"], ascending=[True, False, False])


def select_candidate_pools(cal_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def choose(rule: str, df: pd.DataFrame) -> None:
        if df.empty:
            rows.append({"selection_rule": rule, "candidate_source": "", "M": np.nan, "min_recall_cal": np.nan, "min_lift_cal": np.nan, "recall_2019": np.nan, "recall_2020": np.nan, "lift_2019": np.nan, "lift_2020": np.nan})
            return
        r = df.sort_values(["min_recall_cal", "min_lift_cal", "M"], ascending=[False, False, True]).iloc[0]
        rows.append(
            {
                "selection_rule": rule,
                "candidate_source": r["source"],
                "M": int(r["M"]),
                "min_recall_cal": float(r["min_recall_cal"]),
                "min_lift_cal": float(r["min_lift_cal"]),
                "recall_2019": float(r.get("recall_2019", np.nan)),
                "recall_2020": float(r.get("recall_2020", np.nan)),
                "lift_2019": float(r.get("lift_2019", np.nan)),
                "lift_2020": float(r.get("lift_2020", np.nan)),
            }
        )

    choose("mid_budget_M_le_30000_lift_ge_3", cal_summary[(cal_summary["M"] <= 30000) & (cal_summary["min_lift_cal"] >= 3.0)])
    choose("low_budget_M_le_15000_lift_ge_4", cal_summary[(cal_summary["M"] <= 15000) & (cal_summary["min_lift_cal"] >= 4.0)])
    choose("high_recall_M_le_60000", cal_summary[cal_summary["M"] <= 60000])
    return pd.DataFrame(rows)


def reporting_for_selected(coverage: pd.DataFrame, selections: pd.DataFrame, test_years: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for sel in selections.itertuples(index=False):
        if not getattr(sel, "candidate_source") or not np.isfinite(getattr(sel, "M")):
            continue
        source = str(sel.candidate_source)
        m = int(sel.M)
        sub = coverage[(coverage["source"] == source) & (coverage["M"] == m) & (coverage["year"].isin(test_years))]
        by_year = {int(r.year): r for r in sub.itertuples(index=False)}
        row = {"selected_rule": str(sel.selection_rule), "candidate_source": source, "M": m}
        for year in test_years:
            r = by_year.get(int(year))
            row[f"recall_{year}"] = float(r.recall) if r is not None else np.nan
            row[f"lift_{year}"] = float(r.precision_lift) if r is not None else np.nan
            row[f"TP_{year}"] = int(r.TP_in_candidate_pool) if r is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def label_components(year_data: dict[int, YearData], ctx: GridContext, train_and_eval_years: list[int]) -> tuple[dict[int, dict[str, Any]], pd.DataFrame]:
    from scipy import ndimage

    component_info: dict[int, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    structure = np.ones((3, 3), dtype=np.uint8)
    for year in train_and_eval_years:
        yd = year_data[int(year)]
        grid = np.zeros(ctx.full_shape, dtype=bool)
        rr = ctx.domain_rows[yd.row_index.astype(np.int64)].astype(np.int64)
        cc = ctx.domain_cols[yd.row_index.astype(np.int64)].astype(np.int64)
        pos_mask = yd.labels.astype(bool)
        grid[rr[pos_mask], cc[pos_mask]] = True
        comp_grid, ncomp = ndimage.label(grid, structure=structure)
        comp_sizes = np.bincount(comp_grid[comp_grid > 0].reshape(-1), minlength=int(ncomp) + 1)
        pos_comp = comp_grid[rr, cc].astype(np.int32)
        component_info[int(year)] = {"component_grid": comp_grid.astype(np.int32, copy=False), "n_components": int(ncomp), "component_sizes": comp_sizes, "row_component": pos_comp}
        rows.append({"year": int(year), "n_components": int(ncomp), "positive_pixels": int(pos_mask.sum()), "max_component_size": int(comp_sizes.max()) if comp_sizes.size else 0})
    return component_info, pd.DataFrame(rows)


def component_recall_audit(bundles: list[ScoreBundle], candidate_ms: list[int], component_info: dict[int, dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for bundle in bundles:
        if not bundle.usable:
            continue
        for year, payload in sorted(bundle.years.items()):
            info = component_info.get(int(year))
            if info is None:
                continue
            row_id = np.asarray(payload["row_id"], dtype=np.uint32)
            score = np.asarray(payload["score"], dtype=np.float64)
            label = np.asarray(payload["label"], dtype=np.uint8).astype(bool)
            order = deterministic_order(score, row_id)
            row_component = info["row_component"]
            n_components = int(info["n_components"])
            sizes = np.asarray(info["component_sizes"], dtype=np.int64)
            positives = int(label.sum())
            for m in candidate_ms:
                mm = min(int(m), int(label.shape[0]))
                pred = order[:mm]
                hit_comp = np.unique(row_component[pred][row_component[pred] > 0])
                tp = int(label[pred].sum())
                pixels_in_hit_components = int(sizes[hit_comp].sum()) if hit_comp.size else 0
                rows.append(
                    {
                        "source": bundle.name,
                        "M": int(m),
                        "year": int(year),
                        "n_components": n_components,
                        "components_hit": int(hit_comp.size),
                        "component_recall": float(hit_comp.size / n_components) if n_components else 0.0,
                        "positive_pixels_in_hit_components": pixels_in_hit_components,
                        "positive_pixel_component_covered_fraction": float(pixels_in_hit_components / positives) if positives else 0.0,
                        "pixel_recall": float(tp / positives) if positives else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def load_previous_index(root: Path | None, file_name: str) -> pd.DataFrame:
    prev = latest_run(root, file_name)
    if prev is None:
        return pd.DataFrame()
    path = prev / file_name
    return pd.read_csv(path)


def component_id_for_rows(year: int, row_ids: np.ndarray, year_data: dict[int, YearData], component_info: dict[int, dict[str, Any]]) -> np.ndarray:
    yd = year_data[int(year)]
    positions = np.searchsorted(yd.row_index, row_ids.astype(np.uint32))
    out = np.zeros(row_ids.shape[0], dtype=np.int32)
    valid = (positions >= 0) & (positions < yd.row_index.shape[0])
    idx = np.where(valid)[0]
    if idx.size:
        valid_idx = idx[yd.row_index[positions[idx]] == row_ids[idx]]
        out[valid_idx] = component_info[int(year)]["row_component"][positions[valid_idx]]
    return out


def make_sample_rows(
    *,
    year: int,
    row_ids: np.ndarray,
    sample_type: str,
    label: int | np.ndarray,
    year_data: dict[int, YearData],
    ctx: GridContext,
    component_info: dict[int, dict[str, Any]],
    source_score: np.ndarray | None = None,
    source_model: str = "",
    split: str = "train",
) -> list[dict[str, Any]]:
    row_ids = np.asarray(row_ids, dtype=np.uint32)
    if np.isscalar(label):
        labels = np.full(row_ids.shape[0], int(label), dtype=np.uint8)
    else:
        labels = np.asarray(label, dtype=np.uint8)
    rr = ctx.domain_rows[row_ids.astype(np.int64)].astype(np.int32)
    cc = ctx.domain_cols[row_ids.astype(np.int64)].astype(np.int32)
    comps = component_id_for_rows(int(year), row_ids, year_data, component_info) if int(year) in component_info else np.zeros(row_ids.shape[0], dtype=np.int32)
    scores = np.full(row_ids.shape[0], np.nan, dtype=np.float64) if source_score is None else np.asarray(source_score, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for i, rid in enumerate(row_ids):
        rows.append(
            {
                "split": split,
                "target_year": int(year),
                "cell_id": int(rid),
                "row": int(rr[i]),
                "col": int(cc[i]),
                "label": int(labels[i]),
                "sample_type": sample_type,
                "component_id": int(comps[i]) if int(labels[i]) == 1 else 0,
                "source_score": float(scores[i]) if np.isfinite(scores[i]) else np.nan,
                "source_model": source_model,
                "stable_key": f"{split}:{year}:{int(rid)}:{sample_type}:{source_model}",
            }
        )
    return rows


def near_positive_rows(year: int, yd: YearData, ctx: GridContext, radius: int) -> np.ndarray:
    from scipy import ndimage

    rr = ctx.domain_rows[yd.row_index.astype(np.int64)].astype(np.int64)
    cc = ctx.domain_cols[yd.row_index.astype(np.int64)].astype(np.int64)
    pos_grid = np.zeros(ctx.full_shape, dtype=bool)
    pos_grid[rr[yd.labels.astype(bool)], cc[yd.labels.astype(bool)]] = True
    structure = np.ones((2 * int(radius) + 1, 2 * int(radius) + 1), dtype=bool)
    dilated = ndimage.binary_dilation(pos_grid, structure=structure)
    r7_grid = np.zeros(ctx.full_shape, dtype=bool)
    r7_grid[rr, cc] = True
    near = dilated & r7_grid & ~pos_grid
    grid_idx = ctx.grid_to_domain[near]
    return np.asarray(grid_idx[grid_idx >= 0], dtype=np.uint32)


def build_sample_indices(
    args: argparse.Namespace,
    run_dir: Path,
    year_data: dict[int, YearData],
    ctx: GridContext,
    component_info: dict[int, dict[str, Any]],
    bundles: list[ScoreBundle],
    selections: pd.DataFrame,
    warnings: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(args.seed))
    train_rows: list[dict[str, Any]] = []
    random_floor = 2000 if args.smoke_test else 20000
    train_years = [int(y) for y in args.train_years]

    for year in train_years:
        yd = year_data[year]
        pos_rows = yd.row_index[yd.labels.astype(bool)]
        neg_rows = yd.row_index[~yd.labels.astype(bool)]
        train_rows.extend(make_sample_rows(year=year, row_ids=pos_rows, sample_type="positive", label=1, year_data=year_data, ctx=ctx, component_info=component_info))
        count = min(int(neg_rows.shape[0]), random_floor)
        chosen = rng.choice(neg_rows, size=count, replace=False)
        train_rows.extend(make_sample_rows(year=year, row_ids=chosen, sample_type="random_negative", label=0, year_data=year_data, ctx=ctx, component_info=component_info))

    hard_df = load_previous_index(args.previous_hardneg_run, "hard_negative_index.csv")
    if hard_df.empty:
        warnings.append("hard_negative_index_missing: hard-negative samples skipped")
    else:
        hard_df = hard_df[hard_df["year"].isin(train_years)].copy()
        if "selected_for_training" in hard_df.columns:
            hard_df = hard_df[hard_df["selected_for_training"].astype(bool)]
        for year, group in hard_df.groupby("year"):
            train_rows.extend(
                make_sample_rows(
                    year=int(year),
                    row_ids=group["row_id"].to_numpy(dtype=np.uint32),
                    sample_type="hard_negative",
                    label=0,
                    year_data=year_data,
                    ctx=ctx,
                    component_info=component_info,
                    source_score=group["score"].to_numpy(dtype=np.float64) if "score" in group.columns else None,
                    source_model="oof_hardneg",
                )
            )

    cf_df = load_previous_index(args.previous_hardneg_run, "counterfactual_index.csv")
    if cf_df.empty:
        warnings.append("counterfactual_index_missing: temporal counterfactual samples skipped")
    else:
        cf_df = cf_df[cf_df["year"].isin(train_years)].copy()
        for year, group in cf_df.groupby("year"):
            train_rows.extend(
                make_sample_rows(
                    year=int(year),
                    row_ids=group["row_id"].to_numpy(dtype=np.uint32),
                    sample_type="temporal_counterfactual",
                    label=0,
                    year_data=year_data,
                    ctx=ctx,
                    component_info=component_info,
                    source_model="prior_counterfactual_index",
                )
            )

    for radius in [3, 5]:
        for year in train_years:
            row_ids = near_positive_rows(year, year_data[year], ctx, radius)
            if args.smoke_test and row_ids.shape[0] > 2000:
                row_ids = rng.choice(row_ids, size=2000, replace=False)
            train_rows.extend(make_sample_rows(year=year, row_ids=row_ids, sample_type=f"near_positive_buffer_r{radius}", label=0, year_data=year_data, ctx=ctx, component_info=component_info))

    train_index = pd.DataFrame(train_rows).drop_duplicates("stable_key").reset_index(drop=True)

    usable = {b.name: b for b in bundles if b.usable}
    candidate_rows: list[dict[str, Any]] = []
    for sel in selections.itertuples(index=False):
        if not getattr(sel, "candidate_source") or not np.isfinite(getattr(sel, "M")):
            continue
        source = str(sel.candidate_source)
        m = int(sel.M)
        bundle = usable.get(source)
        if bundle is None:
            warnings.append(f"selected_candidate_source_unusable: {source}")
            continue
        for year in [*args.cal_years, *args.test_years]:
            payload = bundle.years[int(year)]
            row_id = np.asarray(payload["row_id"], dtype=np.uint32)
            score = np.asarray(payload["score"], dtype=np.float64)
            label = np.asarray(payload["label"], dtype=np.uint8)
            order = deterministic_order(score, row_id)[:m]
            candidate_rows.extend(
                make_sample_rows(
                    year=int(year),
                    row_ids=row_id[order],
                    sample_type=f"candidate_{str(sel.selection_rule)}_M{m}",
                    label=label[order],
                    year_data=year_data,
                    ctx=ctx,
                    component_info=component_info,
                    source_score=rank_percentile(score, row_id)[order],
                    source_model=source,
                    split=split_for_year(int(year)),
                )
            )

    candidate_index = pd.DataFrame(candidate_rows).drop_duplicates("stable_key").reset_index(drop=True)
    cal_index = candidate_index[candidate_index["split"] == "calibration"].reset_index(drop=True)
    test_index = candidate_index[candidate_index["split"] == "test_reporting_only"].reset_index(drop=True)
    summary = summarize_sample_indices(train_index, cal_index, test_index)
    sample_dir = run_dir / "sample_indices"
    write_table(train_index, sample_dir / "train_sample_index.parquet", warnings)
    write_table(cal_index, sample_dir / "calibration_candidate_index.parquet", warnings)
    write_table(test_index, sample_dir / "test_reporting_candidate_index.parquet", warnings)
    summary.to_csv(sample_dir / "sample_index_summary.csv", index=False)
    return train_index, cal_index, test_index, summary


def summarize_sample_indices(*indices: pd.DataFrame) -> pd.DataFrame:
    parts = [df for df in indices if df is not None and not df.empty]
    if not parts:
        return pd.DataFrame(columns=["split", "year", "sample_type", "n_rows", "positives", "negatives"])
    df = pd.concat(parts, ignore_index=True)
    rows = []
    for (split, year, sample_type), group in df.groupby(["split", "target_year", "sample_type"]):
        pos = int(group["label"].sum())
        rows.append({"split": split, "year": int(year), "sample_type": sample_type, "n_rows": int(group.shape[0]), "positives": pos, "negatives": int(group.shape[0] - pos)})
    return pd.DataFrame(rows).sort_values(["split", "year", "sample_type"])


def crop_bounds(center: int, size: int, limit: int) -> tuple[slice, slice, int, int]:
    half = int(size) // 2
    start = int(center) - half
    end = start + int(size)
    src0 = max(0, start)
    src1 = min(int(limit), end)
    dst0 = src0 - start
    dst1 = dst0 + (src1 - src0)
    return slice(src0, src1), slice(dst0, dst1), int(start < 0 or end > limit), int(size - (src1 - src0))


class R7CropExtractor:
    def __init__(self, parent: Path, year_data: dict[int, YearData], ctx: GridContext) -> None:
        self.parent = Path(parent)
        self.year_data = year_data
        self.ctx = ctx
        self.cache = MMapCache()
        self.static = np.load(static_feature_path(parent), mmap_mode="r", allow_pickle=False)
        self.static_count = int(self.static.shape[1])
        self._monthly: dict[int, np.ndarray] = {}

    def monthly(self, year: int) -> np.ndarray:
        if int(year) not in self._monthly:
            self._monthly[int(year)] = np.load(self.year_data[int(year)].monthly_path, mmap_mode="r", allow_pickle=False)
        return self._monthly[int(year)]

    def extract(self, row: pd.Series | dict[str, Any], crop_size: int) -> dict[str, Any]:
        year = int(row["target_year"])
        row_id = int(row["cell_id"])
        gr = int(self.ctx.domain_rows[row_id])
        gc = int(self.ctx.domain_cols[row_id])
        p = int(crop_size)
        rs, drs, row_edge, row_pad = crop_bounds(gr, p, self.ctx.full_shape[0])
        cs, dcs, col_edge, col_pad = crop_bounds(gc, p, self.ctx.full_shape[1])
        dyn = np.zeros((EXPECTED_SEQUENCE_MONTHS, EXPECTED_DYNAMIC_CHANNELS, p, p), dtype=np.float32)
        months = source_months_for_sep_year(year)
        for t, month in enumerate(months):
            channel = 0
            for source_name, *_ in DYNAMIC_SOURCES:
                arr = self.cache.get(dynamic_cache_path(self.parent, source_name, month))
                dyn[t, channel, drs, dcs] = np.asarray(arr[rs, cs], dtype=np.float32)
                channel += 1
            burn = self.cache.get(burn_cache_path(self.parent, month))
            dyn[t, channel, drs, dcs] = np.asarray(burn[rs, cs], dtype=np.float32)
        static_crop = np.zeros((self.static_count, p, p), dtype=np.float32)
        grid_idx = self.ctx.grid_to_domain[rs, cs]
        valid = grid_idx >= 0
        if np.any(valid):
            vals = np.asarray(self.static[grid_idx[valid].astype(np.int64)], dtype=np.float32)
            flat = static_crop.reshape(self.static_count, -1)
            dst_valid = np.zeros((p, p), dtype=bool)
            dst_valid[drs, dcs] = valid
            flat[:, dst_valid.reshape(-1)] = vals.T
        yd = self.year_data[year]
        canonical = np.concatenate(
            [
                np.asarray(self.static[row_id], dtype=np.float32),
                np.asarray(self.monthly(year)[row_id], dtype=np.float32),
            ],
            axis=0,
        )
        return {
            "dynamic": dyn,
            "static": static_crop,
            "canonical": canonical.astype(np.float32, copy=False),
            "metadata": {
                "target_year": year,
                "source_months": months,
                "cell_id": row_id,
                "row": gr,
                "col": gc,
                "label": int(row["label"]),
                "sample_type": str(row["sample_type"]),
                "edge_padding_cells": int(row_pad + col_pad),
                "touches_edge": bool(row_edge or col_edge),
            },
        }


class ChannelStats:
    def __init__(self, n_channels: int, seed: int, reservoir_per_channel: int = 250_000) -> None:
        self.n_channels = int(n_channels)
        self.count = np.zeros(self.n_channels, dtype=np.int64)
        self.nan_count = np.zeros(self.n_channels, dtype=np.int64)
        self.sum = np.zeros(self.n_channels, dtype=np.float64)
        self.sum_sq = np.zeros(self.n_channels, dtype=np.float64)
        self.min = np.full(self.n_channels, np.inf, dtype=np.float64)
        self.max = np.full(self.n_channels, -np.inf, dtype=np.float64)
        self.values: list[list[np.ndarray]] = [[] for _ in range(self.n_channels)]
        self.reservoir_per_channel = int(reservoir_per_channel)
        self.rng = np.random.default_rng(int(seed))

    def update(self, arr: np.ndarray, channel_axis: int) -> None:
        moved = np.moveaxis(np.asarray(arr), channel_axis, 0)
        for ch in range(self.n_channels):
            vals = moved[ch].reshape(-1).astype(np.float64, copy=False)
            finite = np.isfinite(vals)
            self.nan_count[ch] += int(vals.size - np.count_nonzero(finite))
            vals = vals[finite]
            if vals.size == 0:
                continue
            self.count[ch] += int(vals.size)
            self.sum[ch] += float(vals.sum())
            self.sum_sq[ch] += float(np.square(vals).sum())
            self.min[ch] = min(self.min[ch], float(vals.min()))
            self.max[ch] = max(self.max[ch], float(vals.max()))
            keep = min(vals.size, 4096)
            if vals.size > keep:
                vals = vals[self.rng.choice(vals.size, size=keep, replace=False)]
            self.values[ch].append(vals.astype(np.float32, copy=False))

    def frame(self, prefix: str, channel_names: list[str]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for ch in range(self.n_channels):
            vals = np.concatenate(self.values[ch]) if self.values[ch] else np.zeros((0,), dtype=np.float32)
            if vals.size > self.reservoir_per_channel:
                vals = vals[self.rng.choice(vals.size, size=self.reservoir_per_channel, replace=False)]
            total = int(self.count[ch] + self.nan_count[ch])
            mean = float(self.sum[ch] / self.count[ch]) if self.count[ch] else np.nan
            var = float(max(self.sum_sq[ch] / self.count[ch] - mean * mean, 0.0)) if self.count[ch] else np.nan
            pct = np.percentile(vals, [1, 50, 99]) if vals.size else [np.nan, np.nan, np.nan]
            rows.append(
                {
                    "channel_family": prefix,
                    "channel_index": ch,
                    "channel_name": channel_names[ch] if ch < len(channel_names) else f"{prefix}_{ch}",
                    "mean": mean,
                    "std": math.sqrt(var) if np.isfinite(var) else np.nan,
                    "min": float(self.min[ch]) if np.isfinite(self.min[ch]) else np.nan,
                    "p01": float(pct[0]),
                    "p50": float(pct[1]),
                    "p99": float(pct[2]),
                    "max": float(self.max[ch]) if np.isfinite(self.max[ch]) else np.nan,
                    "nan_fraction": float(self.nan_count[ch] / total) if total else np.nan,
                    "finite_fraction": float(self.count[ch] / total) if total else np.nan,
                    "finite_count": int(self.count[ch]),
                }
            )
        return pd.DataFrame(rows)


def select_crop_smoke_rows(train_index: pd.DataFrame, sample_per_type: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(int(seed))
    parts = []
    desired = [
        ("positive", int(sample_per_type)),
        ("hard_negative", int(sample_per_type)),
        ("random_negative", int(sample_per_type)),
        ("temporal_counterfactual", int(sample_per_type)),
        ("near_positive_buffer_r3", max(32, int(sample_per_type) // 2)),
    ]
    for sample_type, count in desired:
        sub = train_index[train_index["sample_type"] == sample_type]
        if sub.empty:
            continue
        if sub.shape[0] > count:
            idx = rng.choice(sub.index.to_numpy(), size=count, replace=False)
            sub = sub.loc[idx]
        parts.append(sub)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def crop_extraction_audit(
    args: argparse.Namespace,
    run_dir: Path,
    extractor: R7CropExtractor,
    train_index: pd.DataFrame,
    warnings: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sample = select_crop_smoke_rows(train_index, int(args.sample_per_type), int(args.seed))
    sample.to_csv(run_dir / "sample_indices" / "crop_extraction_debug_sample.csv", index=False)
    dyn_names = [row[0] for row in DYNAMIC_SOURCES] + ["burn_history"]
    static_names = [f"static_{i}" for i in range(EXPECTED_STATIC_FEATURES)]
    if static_feature_names_path(args.parent_root).exists():
        try:
            static_names = [str(v) for v in read_json(static_feature_names_path(args.parent_root))]
        except Exception as exc:
            warnings.append(f"static_feature_names_unreadable: {exc}")

    crop_rows: list[dict[str, Any]] = []
    stats_frames: list[pd.DataFrame] = []
    debug_saved = False
    for crop_size in [int(v) for v in args.crop_sizes]:
        dyn_stats = ChannelStats(EXPECTED_DYNAMIC_CHANNELS, int(args.seed) + crop_size)
        static_stats = ChannelStats(EXPECTED_STATIC_FEATURES, int(args.seed) + crop_size + 1000)
        for sample_type, group in sample.groupby("sample_type"):
            checked = 0
            bad_dyn = bad_static = bad_canon = 0
            nan_total = finite_total = total_values = 0
            edge_count = 0
            for _, row in group.iterrows():
                crop = extractor.extract(row, crop_size)
                dyn = crop["dynamic"]
                st = crop["static"]
                can = crop["canonical"]
                checked += 1
                bad_dyn += int(dyn.shape != (EXPECTED_SEQUENCE_MONTHS, EXPECTED_DYNAMIC_CHANNELS, crop_size, crop_size))
                bad_static += int(st.shape != (EXPECTED_STATIC_FEATURES, crop_size, crop_size))
                bad_canon += int(can.shape != (EXPECTED_FEATURES,))
                finite_total += int(np.isfinite(dyn).sum() + np.isfinite(st).sum() + np.isfinite(can).sum())
                total_values += int(dyn.size + st.size + can.size)
                nan_total += int(np.isnan(dyn).sum() + np.isnan(st).sum() + np.isnan(can).sum())
                edge_count += int(crop["metadata"]["touches_edge"])
                dyn_stats.update(dyn, channel_axis=1)
                static_stats.update(st, channel_axis=0)
                if not debug_saved:
                    np.savez_compressed(
                        run_dir / "sample_indices" / "debug_first_crop.npz",
                        dynamic=dyn.astype(np.float32),
                        static=st.astype(np.float32),
                        canonical=can.astype(np.float32),
                        label=np.asarray([int(row["label"])], dtype=np.uint8),
                    )
                    debug_saved = True
            crop_rows.append(
                {
                    "crop_size": crop_size,
                    "sample_type": sample_type,
                    "n_checked": int(checked),
                    "dyn_shape_ok": bool(bad_dyn == 0),
                    "static_shape_ok": bool(bad_static == 0),
                    "canonical_shape_ok": bool(bad_canon == 0),
                    "nan_fraction": float(nan_total / total_values) if total_values else np.nan,
                    "finite_fraction": float(finite_total / total_values) if total_values else np.nan,
                    "edge_crop_fraction": float(edge_count / checked) if checked else np.nan,
                    "notes": "",
                }
            )
        stats_frames.append(dyn_stats.frame("dynamic", dyn_names))
        stats_frames.append(static_stats.frame("static", static_names))
    crop_summary = pd.DataFrame(crop_rows)
    stats = pd.concat(stats_frames, ignore_index=True) if stats_frames else pd.DataFrame()
    crop_summary.to_csv(run_dir / "crop_extraction_smoke_summary.csv", index=False)
    stats.to_csv(run_dir / "crop_channel_stats_train_sample.csv", index=False)
    crop_source = {
        "dynamic_shape": [EXPECTED_SEQUENCE_MONTHS, EXPECTED_DYNAMIC_CHANNELS, "P", "P"],
        "static_shape": [EXPECTED_STATIC_FEATURES, "P", "P"],
        "canonical_shape": [EXPECTED_FEATURES],
        "dynamic_sources": dyn_names,
        "source_month_rule": "July previous year through June target year; target July/August/September excluded",
        "normalization": "none; raw audit only",
    }
    write_json(run_dir / "crop_source_manifest.json", crop_source)
    return crop_summary, stats, sample


class R7SepCropRerankerDataset:
    def __init__(self, index_df: pd.DataFrame, extractor: R7CropExtractor, crop_size: int) -> None:
        self.index_df = index_df.reset_index(drop=True)
        self.extractor = extractor
        self.crop_size = int(crop_size)

    def __len__(self) -> int:
        return int(self.index_df.shape[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import torch

        row = self.index_df.iloc[int(idx)]
        crop = self.extractor.extract(row, self.crop_size)
        return {
            "dynamic": torch.from_numpy(np.ascontiguousarray(crop["dynamic"])),
            "static": torch.from_numpy(np.ascontiguousarray(crop["static"])),
            "canonical": torch.from_numpy(np.ascontiguousarray(crop["canonical"])),
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "sample_type": str(row["sample_type"]),
            "cell_id": int(row["cell_id"]),
            "target_year": int(row["target_year"]),
        }


def dataloader_smoke(
    args: argparse.Namespace,
    run_dir: Path,
    extractor: R7CropExtractor,
    sample_df: pd.DataFrame,
    warnings: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    try:
        import torch
        from torch.utils.data import DataLoader
    except Exception as exc:
        warnings.append(f"torch_unavailable_for_dataloader: {exc}")
        summary = {"ok": False, "reason": repr(exc)}
        write_json(run_dir / "dataloader_smoke_summary.json", summary)
        return pd.DataFrame(), summary

    if sample_df.empty:
        summary = {"ok": False, "reason": "empty crop sample"}
        write_json(run_dir / "dataloader_smoke_summary.json", summary)
        return pd.DataFrame(), summary

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for crop_size in [int(v) for v in args.crop_sizes]:
        for workers in sorted(set([0, int(args.num_workers)])):
            ds = R7SepCropRerankerDataset(sample_df, extractor, crop_size)
            loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=workers, pin_memory=torch.cuda.is_available())
            batch_times: list[float] = []
            ok = True
            last_batch: dict[str, Any] | None = None
            try:
                iterator = iter(loader)
                for i in range(5):
                    t0 = time.perf_counter()
                    batch = next(iterator)
                    batch_times.append(time.perf_counter() - t0)
                    if torch.cuda.is_available():
                        _ = batch["dynamic"].to(device, non_blocking=True)
                    last_batch = batch
            except StopIteration:
                pass
            except Exception as exc:
                ok = False
                warnings.append(f"dataloader_failed crop={crop_size} workers={workers}: {exc}")
            if last_batch is not None:
                labels = last_batch["label"].detach().cpu().numpy()
                sample_types = last_batch.get("sample_type", [])
                if not isinstance(sample_types, list):
                    sample_types = list(sample_types)
                rows.append(
                    {
                        "crop_size": crop_size,
                        "batch_size": 8,
                        "num_workers": workers,
                        "mean_batch_load_seconds": float(np.mean(batch_times)) if batch_times else np.nan,
                        "batch_dyn_shape": list(last_batch["dynamic"].shape),
                        "batch_static_shape": list(last_batch["static"].shape),
                        "batch_canonical_shape": list(last_batch["canonical"].shape),
                        "labels_in_last_batch": labels.tolist(),
                        "sample_types_in_last_batch": list(sample_types),
                        "pin_memory": bool(torch.cuda.is_available()),
                        "cuda_available": bool(torch.cuda.is_available()),
                        "gpu_transfer_ok": bool(torch.cuda.is_available() and ok) if torch.cuda.is_available() else False,
                        "ok": bool(ok),
                    }
                )
            else:
                rows.append({"crop_size": crop_size, "batch_size": 8, "num_workers": workers, "mean_batch_load_seconds": np.nan, "batch_dyn_shape": "", "batch_static_shape": "", "batch_canonical_shape": "", "ok": False})
    df = pd.DataFrame(rows)
    details = {"ok": bool(df["ok"].all()) if not df.empty else False, "rows": df.to_dict("records")}
    df.to_csv(run_dir / "dataloader_smoke_summary.csv", index=False)
    write_json(run_dir / "dataloader_smoke_summary.json", details)
    return df, details


def tiny_overfit(
    args: argparse.Namespace,
    run_dir: Path,
    extractor: R7CropExtractor,
    train_index: pd.DataFrame,
    warnings: list[str],
) -> dict[str, Any]:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import DataLoader
        from sklearn.metrics import average_precision_score, roc_auc_score
    except Exception as exc:
        summary = {"ok": False, "reason": repr(exc)}
        write_json(run_dir / "tiny_overfit_summary.json", summary)
        warnings.append(f"tiny_overfit_unavailable: {exc}")
        return summary
    pos = train_index[train_index["sample_type"] == "positive"].head(64)
    neg = train_index[train_index["sample_type"] == "hard_negative"].head(64)
    if neg.shape[0] < 64:
        neg = train_index[train_index["sample_type"] == "random_negative"].head(64)
    tiny = pd.concat([pos, neg], ignore_index=True)
    if tiny["label"].nunique() < 2 or tiny.shape[0] < 32:
        summary = {"ok": False, "reason": "insufficient balanced tiny samples"}
        write_json(run_dir / "tiny_overfit_summary.json", summary)
        return summary

    class TinyCropModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dyn = nn.Sequential(nn.Conv2d(216, 24, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
            self.st = nn.Sequential(nn.Conv2d(52, 12, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
            self.can = nn.Sequential(nn.Linear(408, 48), nn.ReLU())
            self.out = nn.Linear(24 + 12 + 48, 1)

        def forward(self, dyn: Any, static: Any, canonical: Any) -> Any:
            b = dyn.shape[0]
            dyn = torch.nan_to_num(dyn).reshape(b, 216, dyn.shape[-2], dyn.shape[-1])
            static = torch.nan_to_num(static)
            canonical = torch.nan_to_num(canonical)
            dyn = (dyn - dyn.mean(dim=(2, 3), keepdim=True)) / (dyn.std(dim=(2, 3), keepdim=True) + 1e-4)
            static = (static - static.mean(dim=(2, 3), keepdim=True)) / (static.std(dim=(2, 3), keepdim=True) + 1e-4)
            canonical = (canonical - canonical.mean(dim=0, keepdim=True)) / (canonical.std(dim=0, keepdim=True) + 1e-4)
            x = torch.cat([self.dyn(dyn).flatten(1), self.st(static).flatten(1), self.can(canonical)], dim=1)
            return self.out(x).squeeze(1)

    torch.manual_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = R7SepCropRerankerDataset(tiny.sample(frac=1.0, random_state=int(args.seed)).reset_index(drop=True), extractor, 32)
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)
    model = TinyCropModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    losses: list[float] = []
    for step in range(100):
        for batch in loader:
            dyn = batch["dynamic"].to(device)
            st = batch["static"].to(device)
            can = batch["canonical"].to(device)
            label = batch["label"].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(dyn, st, can)
            loss = F.binary_cross_entropy_with_logits(logits, label)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
            break
    preds: list[float] = []
    labels: list[int] = []
    model.eval()
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=16, shuffle=False, num_workers=0):
            logits = model(batch["dynamic"].to(device), batch["static"].to(device), batch["canonical"].to(device))
            preds.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
            labels.extend(batch["label"].detach().cpu().numpy().astype(int).tolist())
    try:
        auc = float(roc_auc_score(labels, preds))
        ap = float(average_precision_score(labels, preds))
    except Exception:
        auc = ap = float("nan")
    summary = {
        "ok": bool(losses and losses[-1] < losses[0]),
        "initial_loss": float(losses[0]) if losses else np.nan,
        "final_loss": float(losses[-1]) if losses else np.nan,
        "train_auc": auc,
        "train_ap": ap,
        "steps": int(len(losses)),
        "device": str(device),
    }
    write_json(run_dir / "tiny_overfit_summary.json", summary)
    return summary


def save_candidate_pool_indices(run_dir: Path, bundles: list[ScoreBundle], selections: pd.DataFrame, test_years: list[int], cal_years: list[int], warnings: list[str]) -> None:
    usable = {b.name: b for b in bundles if b.usable}
    out = run_dir / "candidate_pools"
    out.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for sel in selections.itertuples(index=False):
        if not getattr(sel, "candidate_source") or not np.isfinite(getattr(sel, "M")):
            continue
        source = str(sel.candidate_source)
        m = int(sel.M)
        bundle = usable.get(source)
        if bundle is None:
            continue
        rows: list[dict[str, Any]] = []
        for year in [*cal_years, *test_years]:
            payload = bundle.years[int(year)]
            row_id = np.asarray(payload["row_id"], dtype=np.uint32)
            score = np.asarray(payload["score"], dtype=np.float64)
            label = np.asarray(payload["label"], dtype=np.uint8)
            ranks = rank_percentile(score, row_id)
            order = deterministic_order(score, row_id)[:m]
            for rank, pos in enumerate(order, start=1):
                rows.append({"selection_rule": str(sel.selection_rule), "source": source, "M": m, "year": int(year), "rank": rank, "row_id": int(row_id[pos]), "label": int(label[pos]), "rank_score": float(ranks[pos]), "score": float(score[pos])})
        df = pd.DataFrame(rows)
        path = out / f"{str(sel.selection_rule)}__{source}__M{m}.csv"
        df.to_csv(path, index=False)
        manifest.append({"selection_rule": str(sel.selection_rule), "source": source, "M": m, "path": str(path), "rows": int(df.shape[0])})
    write_json(run_dir / "selected_candidate_pool_manifest.json", manifest)


def main() -> int:
    args = parse_args()
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    if args.feature_root is None:
        args.feature_root = args.parent_root
    all_years = [*args.train_years, *args.cal_years, *args.test_years]
    run_dir = args.out_root / timestamp_slug()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "sample_indices").mkdir(parents=True, exist_ok=True)
    (run_dir / "candidate_pools").mkdir(parents=True, exist_ok=True)
    (run_dir / "ensembles").mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    write_json(
        run_dir / "run_manifest.json",
        {
            "created_at_utc": iso_now(),
            "script": str(Path(__file__).resolve()),
            "run_dir": str(run_dir),
            "parent_root": str(args.parent_root),
            "feature_root": str(args.feature_root),
            "existing_pred_root": str(args.existing_pred_root),
            "previous_hardneg_run": str(args.previous_hardneg_run),
            "strong_tabular_run": str(args.strong_tabular_run),
            "git_commit": git_commit(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
            "seed": int(args.seed),
            "mode": "audit_only_no_full_crop_training",
        },
    )

    print(f"Run directory: {run_dir}", flush=True)
    print("Loading canonical R7 Sep V2 years...", flush=True)
    year_data = load_all_years(args.parent_root, all_years)
    sanity = data_sanity(year_data)
    sanity.to_csv(run_dir / "data_sanity.csv", index=False)
    if not bool(sanity["match_ok"].all()):
        raise RuntimeError("Data sanity failed; see data_sanity.csv")
    ctx = build_grid_context(args.parent_root, year_data[int(args.train_years[0])].row_index)

    source_manifest = data_source_manifest(args.parent_root, year_data)
    source_manifest.to_csv(run_dir / "data_source_manifest.csv", index=False)
    temporal = temporal_window_validation(args.parent_root, all_years)
    temporal.to_csv(run_dir / "temporal_window_validation.csv", index=False)
    if not bool(temporal["gap_excluded_ok"].all()):
        raise RuntimeError("Temporal window validation failed: gap months included.")

    print("Discovering candidate prediction sources...", flush=True)
    bundles, candidate_manifest = discover_candidate_sources(args, run_dir, [*args.cal_years, *args.test_years], warnings)
    coverage = candidate_coverage(bundles, [int(v) for v in args.candidate_ms])
    coverage.to_csv(run_dir / "candidate_coverage_by_model_year_budget.csv", index=False)
    cal_summary = calibration_summary(coverage, [int(v) for v in args.cal_years])
    cal_summary.to_csv(run_dir / "candidate_coverage_calibration_summary.csv", index=False)
    selections = select_candidate_pools(cal_summary)
    selections.to_csv(run_dir / "selected_candidate_pool_table.csv", index=False)
    reporting = reporting_for_selected(coverage, selections, [int(v) for v in args.test_years])
    reporting.to_csv(run_dir / "reporting_only_candidate_pool_coverage.csv", index=False)
    save_candidate_pool_indices(run_dir, bundles, selections, [int(v) for v in args.test_years], [int(v) for v in args.cal_years], warnings)

    print("Computing connected-component recall...", flush=True)
    component_info, comp_inventory = label_components(year_data, ctx, all_years)
    comp_inventory.to_csv(run_dir / "component_inventory_by_year.csv", index=False)
    comp_recall = component_recall_audit(bundles, [int(v) for v in args.candidate_ms], component_info)
    comp_recall.to_csv(run_dir / "component_recall_by_model_year_budget.csv", index=False)

    print("Building lightweight sample indices...", flush=True)
    train_index, cal_index, test_index, sample_summary = build_sample_indices(args, run_dir, year_data, ctx, component_info, bundles, selections, warnings)

    print("Auditing raw crop extraction...", flush=True)
    extractor = R7CropExtractor(args.parent_root, year_data, ctx)
    crop_summary, crop_stats, crop_sample = crop_extraction_audit(args, run_dir, extractor, train_index, warnings)

    print("Running PyTorch dataloader smoke...", flush=True)
    dataloader_df, dataloader_summary = dataloader_smoke(args, run_dir, extractor, crop_sample, warnings)
    tiny_summary: dict[str, Any] = {"ok": False, "reason": "not requested"}
    if args.run_tiny_overfit:
        print("Running tiny overfit sanity test only...", flush=True)
        tiny_summary = tiny_overfit(args, run_dir, extractor, train_index, warnings)
    else:
        write_json(run_dir / "tiny_overfit_summary.json", tiny_summary)

    (run_dir / "warnings.txt").write_text("\n".join(warnings) + ("\n" if warnings else ""), encoding="utf-8")

    print_table("Data source manifest", source_manifest[["source_type", "path", "usable", "shape", "dtype", "notes"]], args.print_max_rows)
    print_table("Temporal window validation", temporal[["target_year", "expected_start_month", "expected_end_month", "n_months_found", "missing_months", "gap_excluded_ok"]], args.print_max_rows)
    print_table("Candidate source availability", candidate_manifest[["candidate_source", "found_path", "usable", "years_available", "notes"]], args.print_max_rows)
    print_table(
        "Candidate-pool calibration coverage",
        cal_summary[["source", "M", "recall_2019", "recall_2020", "min_recall_cal", "lift_2019", "lift_2020", "min_lift_cal"]],
        args.print_max_rows,
    )
    print_table("Selected candidate pools using calibration only", selections, args.print_max_rows)
    print_table("REPORTING ONLY candidate-pool coverage", reporting, args.print_max_rows)
    comp_print = comp_recall[comp_recall["year"].isin([*args.cal_years, *args.test_years])]
    print_table("Component/event recall", comp_print[["source", "M", "year", "n_components", "components_hit", "component_recall", "pixel_recall"]], args.print_max_rows)
    print_table("Sample index summary", sample_summary, args.print_max_rows)
    print_table("Crop extraction summary", crop_summary, args.print_max_rows)
    print_table("Dataloader smoke summary", dataloader_df, args.print_max_rows)
    if args.run_tiny_overfit:
        print("\n=== Tiny overfit summary ===", flush=True)
        print(json.dumps(tiny_summary, indent=2, default=json_safe), flush=True)
    print("\n=== Short diagnosis ===", flush=True)
    if not selections.empty:
        mid = selections[selections["selection_rule"] == "mid_budget_M_le_30000_lift_ge_3"].head(1)
        low = selections[selections["selection_rule"] == "low_budget_M_le_15000_lift_ge_4"].head(1)
        high = selections[selections["selection_rule"] == "high_recall_M_le_60000"].head(1)
        if not mid.empty:
            print(f"- First mid-budget reranker pool: {mid.iloc[0]['candidate_source']} M={int(mid.iloc[0]['M'])} min_recall={mid.iloc[0]['min_recall_cal']:.3f} min_lift={mid.iloc[0]['min_lift_cal']:.3f}", flush=True)
        if not low.empty:
            print(f"- First low-budget reranker pool: {low.iloc[0]['candidate_source']} M={int(low.iloc[0]['M'])} min_recall={low.iloc[0]['min_recall_cal']:.3f} min_lift={low.iloc[0]['min_lift_cal']:.3f}", flush=True)
        if not high.empty:
            print(f"- High-recall pool: {high.iloc[0]['candidate_source']} M={int(high.iloc[0]['M'])} min_recall={high.iloc[0]['min_recall_cal']:.3f} min_lift={high.iloc[0]['min_lift_cal']:.3f}", flush=True)
    if not comp_recall.empty:
        print("- Component recall was computed with 8-connected components on the R7 fire raster; compare component_recall with pixel_recall before training a crop reranker.", flush=True)
    print(f"- Crop tensors checked for P={list(args.crop_sizes)} with raw dynamic [12,18,P,P], static [52,P,P], canonical [408].", flush=True)
    if warnings:
        print(f"- Warnings were written to {run_dir / 'warnings.txt'}; main recurring warning may be parquet fallback if pyarrow/fastparquet is unavailable.", flush=True)
    print(f"\nRun directory: {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
