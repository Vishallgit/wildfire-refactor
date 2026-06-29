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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
TRAIN_ROOT = SCRIPT_ROOT / "train"
PREPARE_ROOT = SCRIPT_ROOT / "prepare"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT))
sys.path.insert(0, str(TRAIN_ROOT))
sys.path.insert(0, str(PREPARE_ROOT))

from audit_r7_sep_crop_reranker_inputs import (  # noqa: E402
    DEFAULT_PARENT,
    EXPECTED_DYNAMIC_CHANNELS,
    EXPECTED_FEATURES,
    EXPECTED_SEQUENCE_MONTHS,
    EXPECTED_STATIC_FEATURES,
    GridContext,
    R7CropExtractor,
    domain_col_path,
    domain_row_path,
    full_region_mask_path,
    source_months_for_sep_year,
)
from train_month_region_specialist import feature_paths, resolve_view  # noqa: E402
from train_r7_sep_crop_reranker import (  # noqa: E402
    ALL_EVAL_K,
    FUSION_WEIGHTS,
    FastBatchCropper,
    VariantSpec,
    compute_norm_stats_fast,
    dataframe_batches,
    import_torch,
    normalization_summary,
    numpy_batch_to_device,
    print_table,
    timestamp_slug,
    train_one_model_fast,
    write_json,
)


MONTH_VIEW = "sep_v2"
CAL_YEARS_DEFAULT = [2019, 2020]
TEST_YEARS_DEFAULT = [2021, 2022]
TRAIN_YEARS_DEFAULT = list(range(2008, 2019))
DEFAULT_REGIONS = [f"R{i}" for i in range(1, 9)]
EVAL_YEARS_DEFAULT = CAL_YEARS_DEFAULT + TEST_YEARS_DEFAULT
POLICY_K = [2000, 5000, 7500, 10000, 15000, 20000]
REGION_NAME_BY_ID = {
    1: "Tasmania island specialist",
    2: "east/northeast",
    3: "central/south",
    4: "west/southwest",
    5: "lower southeast mainland",
    6: "upper southeast transition",
    7: "rare/intermittent coastal-interior belt",
    8: "low-fire/background conservative belt",
}


@dataclass(frozen=True)
class RegionYearData:
    region: str
    region_id: int
    year: int
    split: str
    target_month: str
    row_index: np.ndarray
    labels: np.ndarray
    static_path: Path
    monthly_path: Path
    label_path: Path
    feature_count: int
    expected_positives: int


@dataclass(frozen=True)
class RegionPrior:
    region: str
    source_name: str
    dataframe: pd.DataFrame
    notes: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train Sep V2 region-specialist centre-cell crop rerankers. "
            "This generalizes the successful R7 crop48 BCE+pairwise architecture, "
            "training each region only on rows inside that region."
        )
    )
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--feature-root", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_PARENT / "sep_region_crop_reranker_specialists")
    parser.add_argument("--regions", nargs="+", default=DEFAULT_REGIONS)
    parser.add_argument("--train-years", nargs="+", type=int, default=TRAIN_YEARS_DEFAULT)
    parser.add_argument("--cal-years", nargs="+", type=int, default=CAL_YEARS_DEFAULT)
    parser.add_argument("--test-years", nargs="+", type=int, default=TEST_YEARS_DEFAULT)
    parser.add_argument("--candidate-m", type=int, default=20000)
    parser.add_argument("--candidate-ms", nargs="+", type=int, default=[5000, 7500, 10000, 15000, 20000])
    parser.add_argument("--crop-size", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--score-batch-size", type=int, default=384)
    parser.add_argument("--max-epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--steps-per-epoch", type=int, default=160)
    parser.add_argument("--max-val-rows", type=int, default=16000)
    parser.add_argument("--norm-sample-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--random-negatives-per-year", type=int, default=20000)
    parser.add_argument("--near-buffer-radius", type=int, default=5)
    parser.add_argument("--near-buffer-per-year", type=int, default=10000)
    parser.add_argument("--counterfactuals-per-positive", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--log-every-batches", type=int, default=20)
    parser.add_argument("--year-grouped-batches", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--print-max-rows", type=int, default=300)
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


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


def split_for_year(year: int) -> str:
    year = int(year)
    if 2008 <= year <= 2018:
        return "train"
    if 2019 <= year <= 2020:
        return "calibration"
    if 2021 <= year <= 2022:
        return "test_reporting_only"
    raise ValueError(f"Unsupported target year: {year}")


def region_id(region: str) -> int:
    text = str(region).upper().strip()
    if not text.startswith("R"):
        raise ValueError(region)
    rid = int(text[1:])
    if rid < 1 or rid > 8:
        raise ValueError(region)
    return rid


def load_region_year(parent: Path, region: str, year: int) -> RegionYearData:
    region = str(region).upper()
    rid = region_id(region)
    split = split_for_year(year)
    view = resolve_view(parent, MONTH_VIEW, region, split)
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
    expected_by_month = {
        int(str(item["target_month"])[:4]): int(item["positive_count"])
        for item in view.manifest.get("target_positive_counts", [])
    }
    expected = int(expected_by_month.get(int(year), int(labels.sum())))
    if int(row_index.shape[0]) != int(view.manifest["row_count"]):
        raise ValueError(f"{region} {year}: row count mismatch view={view.manifest['row_count']} index={row_index.shape[0]}")
    if feature_count != EXPECTED_FEATURES:
        raise ValueError(f"{region} {year}: feature count {feature_count} != {EXPECTED_FEATURES}")
    if int(labels.sum()) != expected:
        raise ValueError(f"{region} {year}: positives {int(labels.sum())} != expected {expected}")
    return RegionYearData(
        region=region,
        region_id=rid,
        year=int(year),
        split=split,
        target_month=target_month,
        row_index=row_index,
        labels=labels,
        static_path=static_path,
        monthly_path=monthly_path,
        label_path=label_path,
        feature_count=feature_count,
        expected_positives=expected,
    )


def load_region_years(parent: Path, region: str, years: list[int]) -> dict[int, RegionYearData]:
    return {int(year): load_region_year(parent, region, int(year)) for year in years}


def data_sanity(year_data: dict[int, RegionYearData]) -> pd.DataFrame:
    rows = []
    for year, yd in sorted(year_data.items()):
        positives = int(yd.labels.sum())
        rows.append(
            {
                "region": yd.region,
                "year": year,
                "split": yd.split,
                "n_cells": int(yd.row_index.shape[0]),
                "positives": positives,
                "expected_positives": int(yd.expected_positives),
                "feature_count": int(yd.feature_count),
                "match_ok": bool(positives == int(yd.expected_positives) and yd.feature_count == EXPECTED_FEATURES),
            }
        )
    return pd.DataFrame(rows)


def build_region_grid_context(parent: Path, region: str, reference_row_index: np.ndarray) -> GridContext:
    rid = region_id(region)
    region_full = np.asarray(np.load(full_region_mask_path(parent), mmap_mode="r", allow_pickle=False), dtype=np.uint8)
    rows = np.asarray(np.load(domain_row_path(parent), mmap_mode="r", allow_pickle=False), dtype=np.uint16)
    cols = np.asarray(np.load(domain_col_path(parent), mmap_mode="r", allow_pickle=False), dtype=np.uint16)
    grid_to_domain = np.full(region_full.shape, -1, dtype=np.int32)
    grid_to_domain[rows.astype(np.int64), cols.astype(np.int64)] = np.arange(rows.shape[0], dtype=np.int32)
    rr = rows[reference_row_index.astype(np.int64)]
    cc = cols[reference_row_index.astype(np.int64)]
    if not np.all(region_full[rr.astype(np.int64), cc.astype(np.int64)] == rid):
        bad = int(np.count_nonzero(region_full[rr.astype(np.int64), cc.astype(np.int64)] != rid))
        raise ValueError(f"{region}: row index contains {bad} cells outside region id {rid}")
    row_to_pos = {int(row_id): int(pos) for pos, row_id in enumerate(np.asarray(reference_row_index, dtype=np.uint32))}
    return GridContext(tuple(int(v) for v in region_full.shape), region_full, rows, cols, grid_to_domain, row_to_pos)


def make_base_index_rows(year: int, row_ids: np.ndarray, labels: np.ndarray, sample_type: str, positions: np.ndarray) -> pd.DataFrame:
    picked = np.asarray(positions, dtype=np.int64)
    out = pd.DataFrame(
        {
            "split": split_for_year(int(year)),
            "target_year": int(year),
            "cell_id": row_ids[picked].astype(np.uint32),
            "label": labels[picked].astype(np.uint8),
            "sample_type": sample_type,
        }
    )
    out["sample_group"] = sample_type
    out["stable_key"] = out["target_year"].astype(str) + ":" + out["cell_id"].astype(str) + ":" + out["sample_type"]
    return out


def build_region_sample_index(
    *,
    region: str,
    year_data: dict[int, RegionYearData],
    ctx: GridContext,
    args: argparse.Namespace,
    run_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(args.seed) + region_id(region) * 1000)
    frames: list[pd.DataFrame] = []
    row_ids = year_data[int(args.train_years[0])].row_index
    if not all(np.array_equal(row_ids, year_data[int(year)].row_index) for year in args.train_years):
        raise ValueError(f"{region}: train row_index differs across years")
    label_by_year = {int(year): year_data[int(year)].labels.astype(np.uint8, copy=False) for year in args.train_years}
    positive_positions_by_year = {
        int(year): np.flatnonzero(label_by_year[int(year)] == 1).astype(np.int64)
        for year in args.train_years
    }

    for year in args.train_years:
        labels = label_by_year[int(year)]
        pos = positive_positions_by_year[int(year)]
        neg = np.flatnonzero(labels == 0).astype(np.int64)
        frames.append(make_base_index_rows(int(year), row_ids, labels, "positive", pos))
        n_rand = min(int(args.random_negatives_per_year), int(neg.size))
        if args.smoke_test:
            n_rand = min(n_rand, 512)
        if n_rand > 0:
            rand_pos = rng.choice(neg, size=n_rand, replace=False)
            frames.append(make_base_index_rows(int(year), row_ids, labels, "random_negative", rand_pos))

    cf_rows: list[dict[str, Any]] = []
    for fire_year in args.train_years:
        for pos_idx in positive_positions_by_year[int(fire_year)]:
            valid_years = [int(y) for y in args.train_years if int(y) != int(fire_year) and label_by_year[int(y)][int(pos_idx)] == 0]
            if not valid_years:
                continue
            take = rng.choice(valid_years, size=min(int(args.counterfactuals_per_positive), len(valid_years)), replace=False)
            for neg_year in take:
                cf_rows.append(
                    {
                        "split": "train",
                        "target_year": int(neg_year),
                        "cell_id": int(row_ids[int(pos_idx)]),
                        "label": 0,
                        "sample_type": "temporal_counterfactual",
                        "sample_group": "temporal_counterfactual",
                        "source_fire_year": int(fire_year),
                    }
                )
    if cf_rows:
        cf = pd.DataFrame(cf_rows).drop_duplicates(["target_year", "cell_id", "sample_type"])
        cf["stable_key"] = cf["target_year"].astype(str) + ":" + cf["cell_id"].astype(str) + ":" + cf["sample_type"]
        frames.append(cf)

    near_frames: list[pd.DataFrame] = []
    radius = int(args.near_buffer_radius)
    offsets = [(dr, dc) for dr in range(-radius, radius + 1) for dc in range(-radius, radius + 1) if dr or dc]
    for year in args.train_years:
        labels = label_by_year[int(year)]
        candidates: set[int] = set()
        for pos_idx in positive_positions_by_year[int(year)]:
            row_id = int(row_ids[int(pos_idx)])
            gr = int(ctx.domain_rows[row_id])
            gc = int(ctx.domain_cols[row_id])
            for dr, dc in offsets:
                rr = gr + dr
                cc = gc + dc
                if rr < 0 or rr >= ctx.full_shape[0] or cc < 0 or cc >= ctx.full_shape[1]:
                    continue
                neighbor_row = int(ctx.grid_to_domain[rr, cc])
                pos_in_region = ctx.row_to_pos.get(neighbor_row)
                if pos_in_region is not None and int(labels[pos_in_region]) == 0:
                    candidates.add(int(pos_in_region))
        if candidates:
            arr = np.asarray(sorted(candidates), dtype=np.int64)
            n = min(int(args.near_buffer_per_year), int(arr.size))
            if args.smoke_test:
                n = min(n, 256)
            take = rng.choice(arr, size=n, replace=False) if arr.size > n else arr
            near_frames.append(make_base_index_rows(int(year), row_ids, labels, "near_positive_buffer", take))
    frames.extend(near_frames)

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out = out.drop_duplicates(["target_year", "cell_id", "sample_type"]).reset_index(drop=True)
    out["sample_weight"] = out["sample_type"].map(
        {
            "positive": 1.0,
            "random_negative": 0.75,
            "temporal_counterfactual": 0.75,
            "near_positive_buffer": 0.25,
        }
    ).fillna(0.75)
    sample_dir = run_dir / "sample_indices"
    sample_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(sample_dir / f"{region}_train_sample_index.csv", index=False)
    summary = (
        out.assign(positive=out["label"].astype(int), negative=(1 - out["label"].astype(int)))
        .groupby(["split", "target_year", "sample_type"], as_index=False)
        .agg(n_rows=("label", "size"), positives=("positive", "sum"), negatives=("negative", "sum"))
        .sort_values(["target_year", "sample_type"])
    )
    summary.to_csv(sample_dir / f"{region}_sample_index_summary.csv", index=False)
    return out, summary


def stage7_score_path(parent: Path, region: str, split: str) -> tuple[Path, Path] | None:
    region = region.upper()
    if split == "calibration":
        score = parent / "models" / "sep" / "stage7v2_calibration_scores" / "scores" / MONTH_VIEW / region / "calibration_scores.npz"
    elif split == "test_reporting_only":
        score = parent / "models" / "sep" / "stage7v2_test_scores" / "scores" / MONTH_VIEW / region / "test_scores.npz"
    else:
        raise ValueError(split)
    target_map = score.parent / "target_month_map.json"
    if score.exists() and target_map.exists():
        return score, target_map
    return None


def load_region_prior(parent: Path, region: str, year_data: dict[int, RegionYearData], eval_years: list[int]) -> RegionPrior | None:
    frames: list[pd.DataFrame] = []
    notes: list[str] = []
    for split in ["calibration", "test_reporting_only"]:
        found = stage7_score_path(parent, region, split)
        if found is None:
            notes.append(f"missing stage7v2 {split} score file")
            continue
        score_path, map_path = found
        target_map = {int(k): int(str(v)[:4]) for k, v in json.loads(map_path.read_text(encoding="utf-8")).items()}
        z = np.load(score_path, allow_pickle=False)
        df = pd.DataFrame(
            {
                "row_id": z["row_id"].astype(np.uint32),
                "target_month_index": z["target_month_index"].astype(np.uint16),
                "prior_score": z["score"].astype(np.float32),
                "label": z["label"].astype(np.uint8),
            }
        )
        df["year"] = df["target_month_index"].map(target_map).astype(int)
        df = df[df["year"].isin(eval_years)].copy()
        frames.append(df[["year", "row_id", "prior_score", "label"]])
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    for year in eval_years:
        yd = year_data[int(year)]
        sub = out[out["year"] == int(year)]
        if sub.shape[0] != yd.row_index.shape[0]:
            raise ValueError(f"{region} prior year {year}: rows {sub.shape[0]} != {yd.row_index.shape[0]}")
        if int(sub["label"].sum()) != int(yd.labels.sum()):
            raise ValueError(f"{region} prior year {year}: positives {int(sub['label'].sum())} != {int(yd.labels.sum())}")
    return RegionPrior(region=region.upper(), source_name="stage7v2_region_prior", dataframe=out, notes="; ".join(notes))


def add_prior_rank(df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for year, sub in df.groupby("year", sort=True):
        ordered = sub.sort_values(["prior_score", "row_id"], ascending=[False, True]).reset_index(drop=True)
        ordered["rank"] = np.arange(1, ordered.shape[0] + 1, dtype=np.int32)
        denom = max(ordered.shape[0] - 1, 1)
        ordered["rank_score"] = 1.0 - ((ordered["rank"].to_numpy(np.float64) - 1.0) / float(denom))
        frames.append(ordered)
    return pd.concat(frames, ignore_index=True)


def build_candidate_pool(prior: RegionPrior, m: int) -> pd.DataFrame:
    ranked = add_prior_rank(prior.dataframe)
    frames = []
    for year, sub in ranked.groupby("year", sort=True):
        frames.append(sub[sub["rank"] <= int(m)].copy())
    out = pd.concat(frames, ignore_index=True)
    out = out.rename(columns={"row_id": "cell_id"})
    out["target_year"] = out["year"].astype(int)
    out["sample_type"] = "candidate"
    out["sample_group"] = "candidate"
    return out[["year", "target_year", "cell_id", "label", "rank", "rank_score", "prior_score", "sample_type", "sample_group"]]


def score_candidates_fast(
    *,
    model: Any,
    region: str,
    model_name: str,
    candidate_df: pd.DataFrame,
    cropper: FastBatchCropper,
    crop_size: int,
    stats: dict[str, np.ndarray],
    args: argparse.Namespace,
    region_run: Path,
) -> pd.DataFrame:
    torch, _, _, _ = import_torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[dict[str, Any]] = []
    model.eval()
    t0 = time.time()
    batches = dataframe_batches(candidate_df, int(args.score_batch_size), int(args.seed) + region_id(region), year_grouped=True)
    with torch.no_grad():
        for batch_idx, batch_df in enumerate(batches, start=1):
            batch_np = cropper.extract_frame(batch_df, int(crop_size), stats=stats)
            batch = numpy_batch_to_device(batch_np, torch, device)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits = model(batch["dynamic"], batch["static"], batch["canonical"])
            scores = logits.detach().cpu().numpy().astype(np.float64)
            tmp = batch_df[["year", "cell_id", "label", "rank", "rank_score", "prior_score"]].copy().reset_index(drop=True)
            tmp["crop_score"] = scores
            rows.extend(tmp.to_dict("records"))
            if batch_idx == 1 or batch_idx % max(1, int(args.log_every_batches)) == 0 or batch_idx == len(batches):
                rate = batch_idx * int(args.score_batch_size) / max(time.time() - t0, 1e-6)
                print(f"{region} {model_name}: score batch {batch_idx}/{len(batches)} ({rate:.1f} samples/s)", flush=True)
    scored = pd.DataFrame(rows)
    out_path = region_run / "candidate_scores" / f"{region}_{model_name}_candidate_scores.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_path, index=False)
    return scored


def compute_region_metrics(
    *,
    region: str,
    scored: pd.DataFrame,
    prior: RegionPrior,
    year_data: dict[int, RegionYearData],
    args: argparse.Namespace,
    region_run: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_prior = add_prior_rank(prior.dataframe).rename(columns={"row_id": "cell_id"})
    pred_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    max_candidate_m = int(args.candidate_m)
    for fusion_name, weight in FUSION_WEIGHTS.items():
        model_name = f"{region.lower()}_crop{int(args.crop_size)}_bce_pairrank__stage7v2_m{max_candidate_m}__{fusion_name}"
        for year in [*args.cal_years, *args.test_years]:
            yd = year_data[int(year)]
            base = pd.DataFrame({"cell_id": yd.row_index.astype(np.uint32), "label": yd.labels.astype(np.uint8)})
            base["year"] = int(year)
            y_prior = all_prior[all_prior["year"] == int(year)][["cell_id", "prior_score", "rank_score"]].rename(columns={"rank_score": "prior_rank"})
            base = base.merge(y_prior, on="cell_id", how="left")
            cand = scored[scored["year"] == int(year)].copy()
            cand = cand.sort_values(["crop_score", "cell_id"], ascending=[False, True]).reset_index(drop=True)
            denom = max(cand.shape[0] - 1, 1)
            cand["crop_rank"] = 1.0 - (np.arange(cand.shape[0], dtype=np.float64) / float(denom))
            cand_score = cand[["cell_id", "crop_score", "crop_rank", "rank_score"]].rename(columns={"rank_score": "candidate_prior_rank"})
            pred = base.merge(cand_score, on="cell_id", how="left")
            pred["is_candidate"] = pred["crop_rank"].notna()
            pred["crop_rank"] = pred["crop_rank"].fillna(-1.0)
            pred["candidate_prior_rank"] = pred["candidate_prior_rank"].fillna(pred["prior_rank"]).fillna(-1.0)
            fused = (float(weight) * pred["crop_rank"].to_numpy(np.float64)) + ((1.0 - float(weight)) * pred["candidate_prior_rank"].to_numpy(np.float64))
            tie = pred["cell_id"].to_numpy(np.float64) / max(float(pred["cell_id"].max()) + 1.0, 1.0)
            pred["score"] = np.where(pred["is_candidate"].to_numpy(bool), fused, -1e6 - tie)
            pred["model_name"] = model_name
            pred_rows.append(pred[["model_name", "year", "cell_id", "score", "label", "is_candidate"]])
            order = np.lexsort((pred["cell_id"].to_numpy(np.uint64), -pred["score"].to_numpy(np.float64)))
            labels = pred["label"].to_numpy(np.uint8).astype(bool)
            positives = int(labels.sum())
            prevalence = positives / max(labels.shape[0], 1)
            for k in sorted(set([*POLICY_K, *[int(v) for v in args.candidate_ms], *ALL_EVAL_K])):
                if int(k) <= 0:
                    continue
                kk = min(int(k), labels.shape[0])
                tp = int(labels[order[:kk]].sum())
                precision = tp / kk if kk else 0.0
                recall = tp / positives if positives else 0.0
                metric_rows.append(
                    {
                        "region": region,
                        "model_name": model_name,
                        "fusion_name": fusion_name,
                        "fusion_weight": float(weight),
                        "candidate_source": prior.source_name,
                        "M": max_candidate_m,
                        "year": int(year),
                        "K": int(k),
                        "n_cells": int(labels.shape[0]),
                        "positives": positives,
                        "TP": tp,
                        "FN": positives - tp,
                        "alerts": kk,
                        "precision": precision,
                        "recall": recall,
                        "prevalence": prevalence,
                        "lift": precision / prevalence if prevalence else 0.0,
                    }
                )
    pred_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    pred_path = region_run / "predictions" / f"{region}_predictions.csv"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_path, index=False)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(region_run / "metrics_by_model_year_budget.csv", index=False)

    cal = metrics[metrics["year"].isin(args.cal_years)].copy()
    piv = []
    for (model, k), sub in cal.groupby(["model_name", "K"], sort=False):
        row: dict[str, Any] = {"region": region, "model_name": model, "K": int(k)}
        first = sub.iloc[0]
        row.update(
            {
                "fusion_name": first["fusion_name"],
                "fusion_weight": float(first["fusion_weight"]),
                "candidate_source": first["candidate_source"],
                "M": int(first["M"]),
            }
        )
        recalls = []
        precisions = []
        lifts = []
        for year in args.cal_years:
            y = sub[sub["year"] == int(year)]
            if y.empty:
                continue
            yy = y.iloc[0]
            row[f"TP_{year}"] = int(yy["TP"])
            row[f"recall_{year}"] = float(yy["recall"])
            row[f"precision_{year}"] = float(yy["precision"])
            row[f"lift_{year}"] = float(yy["lift"])
            recalls.append(float(yy["recall"]))
            precisions.append(float(yy["precision"]))
            lifts.append(float(yy["lift"]))
        row["min_recall_cal"] = min(recalls) if recalls else np.nan
        row["mean_recall_cal"] = float(np.mean(recalls)) if recalls else np.nan
        row["min_precision_cal"] = min(precisions) if precisions else np.nan
        row["mean_precision_cal"] = float(np.mean(precisions)) if precisions else np.nan
        row["min_lift_cal"] = min(lifts) if lifts else np.nan
        row["mean_lift_cal"] = float(np.mean(lifts)) if lifts else np.nan
        denom = row["min_recall_cal"] + row["min_precision_cal"]
        row["robust_f1_cal"] = 2.0 * row["min_recall_cal"] * row["min_precision_cal"] / denom if denom > 0 else 0.0
        piv.append(row)
    cal_table = pd.DataFrame(piv)
    cal_table.to_csv(region_run / "calibration_policy_table.csv", index=False)
    return metrics, cal_table, pred_df


def select_best_rows(cal_table: pd.DataFrame) -> pd.DataFrame:
    if cal_table.empty:
        return pd.DataFrame()
    eligible = cal_table[cal_table["K"].astype(int) <= cal_table["M"].astype(int)].copy()
    if eligible.empty:
        eligible = cal_table.copy()
    rows = []
    rules = {
        "best_balanced_robust_f1": ("robust_f1_cal", False),
        "best_min_recall": ("min_recall_cal", False),
        "best_min_precision": ("min_precision_cal", False),
        "best_lift_protected_recall": ("min_recall_cal", False),
    }
    for rule, (col, asc) in rules.items():
        df = eligible.copy()
        if rule == "best_lift_protected_recall":
            df = df[df["min_lift_cal"] >= 3.0]
            if df.empty:
                df = eligible.copy()
        df = df.sort_values([col, "min_lift_cal", "min_recall_cal", "K"], ascending=[asc, False, False, True])
        row = df.iloc[0].to_dict()
        row["selection_rule"] = rule
        rows.append(row)
    return pd.DataFrame(rows)


def reporting_for_selected(metrics: pd.DataFrame, selected: pd.DataFrame, test_years: list[int]) -> pd.DataFrame:
    rows = []
    if metrics.empty or selected.empty:
        return pd.DataFrame()
    for sel in selected.itertuples(index=False):
        sub = metrics[(metrics["model_name"] == sel.model_name) & (metrics["K"] == int(sel.K)) & (metrics["year"].isin(test_years))]
        for row in sub.itertuples(index=False):
            item = row._asdict()
            item["selection_rule"] = sel.selection_rule
            rows.append(item)
    return pd.DataFrame(rows)


def train_region(args: argparse.Namespace, run_dir: Path, region: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    region = region.upper()
    region_run = run_dir / region
    done_marker = region_run / "DONE.json"
    if args.skip_existing and done_marker.exists():
        print(f"{region}: skipping existing completed run {region_run}", flush=True)
        cal = pd.read_csv(region_run / "calibration_policy_table.csv")
        sel = pd.read_csv(region_run / "selected_policies.csv")
        rep = pd.read_csv(region_run / "reporting_only_selected_policies.csv")
        return cal, sel, rep
    for child in ["checkpoints", "candidate_scores", "predictions", "sample_indices"]:
        (region_run / child).mkdir(parents=True, exist_ok=True)
    region_seed = int(args.seed) + region_id(region) * 10_000
    random.seed(region_seed)
    np.random.seed(region_seed)
    all_years = [*args.train_years, *args.cal_years, *args.test_years]
    print(f"\n=== {region}: loading region-only data ===", flush=True)
    year_data = load_region_years(args.parent_root, region, all_years)
    sanity = data_sanity(year_data)
    sanity.to_csv(region_run / "data_sanity.csv", index=False)
    if not bool(sanity["match_ok"].all()):
        raise RuntimeError(f"{region}: data sanity failed")

    prior = load_region_prior(args.parent_root, region, year_data, [*args.cal_years, *args.test_years])
    if prior is None:
        warning = f"{region}: skipped crop reranker scoring because no usable stage7v2 candidate prior exists."
        print("WARNING:", warning, flush=True)
        (region_run / "warnings.txt").write_text(warning + "\n", encoding="utf-8")
        empty = pd.DataFrame(
            [
                {
                    "region": region,
                    "warning": warning,
                    "n_train_cells_per_year": int(year_data[int(args.train_years[0])].row_index.shape[0]),
                    "train_positives": int(sum(int(year_data[int(y)].labels.sum()) for y in args.train_years)),
                }
            ]
        )
        empty.to_csv(region_run / "skipped_no_prior.csv", index=False)
        write_json(done_marker, {"region": region, "skipped": True, "reason": warning, "completed_at_utc": iso_now()})
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    ctx = build_region_grid_context(args.parent_root, region, year_data[int(args.train_years[0])].row_index)
    print(f"{region}: building leakage-safe train sample index", flush=True)
    train_index, sample_summary = build_region_sample_index(region=region, year_data=year_data, ctx=ctx, args=args, run_dir=region_run)
    if args.smoke_test:
        train_index = train_index.groupby(["target_year", "sample_group"], group_keys=False).head(128).reset_index(drop=True)
    extractor = R7CropExtractor(args.parent_root, year_data, ctx)
    cropper = FastBatchCropper(extractor)
    stats_path = region_run / "normalization_stats.npz"
    print(f"{region}: computing train-only normalization stats", flush=True)
    stats = compute_norm_stats_fast(
        train_index[train_index["target_year"].isin(args.train_years)].reset_index(drop=True),
        cropper,
        int(args.crop_size),
        128 if args.smoke_test else int(args.norm_sample_size),
        int(args.batch_size),
        region_seed,
        stats_path,
    )
    normalization_summary(stats).to_csv(region_run / "normalization_summary.csv", index=False)
    spec = VariantSpec(f"{region.lower()}_crop{int(args.crop_size)}_bce_pairrank_v1", int(args.crop_size), True, 1)
    model_args = argparse.Namespace(**vars(args))
    model_args.seed = region_seed
    model_args.crop_sizes = [int(args.crop_size)]
    print(f"{region}: training {spec.model_name}", flush=True)
    result, history, model = train_one_model_fast(
        args=model_args,
        spec=spec,
        train_index=train_index,
        cropper=cropper,
        stats=stats,
        run_dir=region_run,
        final_refit=True,
    )
    history.to_csv(region_run / "training_history.csv", index=False)
    pd.DataFrame([result.__dict__]).to_csv(region_run / "checkpoint_manifest.csv", index=False)

    candidate = build_candidate_pool(prior, int(args.candidate_m))
    candidate.to_csv(region_run / "candidate_pool.csv", index=False)
    print(
        f"{region}: scoring candidate pool M={int(args.candidate_m)} "
        f"rows={candidate.shape[0]} positives={int(candidate['label'].sum())}",
        flush=True,
    )
    scored = score_candidates_fast(
        model=model,
        region=region,
        model_name=spec.model_name,
        candidate_df=candidate,
        cropper=cropper,
        crop_size=int(args.crop_size),
        stats=stats,
        args=args,
        region_run=region_run,
    )
    metrics, cal_table, _ = compute_region_metrics(
        region=region,
        scored=scored,
        prior=prior,
        year_data=year_data,
        args=args,
        region_run=region_run,
    )
    selected = select_best_rows(cal_table)
    selected.to_csv(region_run / "selected_policies.csv", index=False)
    reporting = reporting_for_selected(metrics, selected, list(args.test_years))
    reporting.to_csv(region_run / "reporting_only_selected_policies.csv", index=False)
    write_json(
        done_marker,
        {
            "region": region,
            "skipped": False,
            "completed_at_utc": iso_now(),
            "selected_epoch": int(result.selected_epoch),
            "candidate_m": int(args.candidate_m),
            "crop_size": int(args.crop_size),
        },
    )
    print_table(f"{region} data sanity", sanity, int(args.print_max_rows))
    print_table(f"{region} sample summary", sample_summary, int(args.print_max_rows))
    print_table(f"{region} calibration table", cal_table.sort_values(["robust_f1_cal", "min_recall_cal"], ascending=False).head(40), int(args.print_max_rows))
    print_table(f"{region} selected policies", selected, int(args.print_max_rows))
    print_table(f"{region} REPORTING ONLY selected policies", reporting, int(args.print_max_rows))
    return cal_table, selected, reporting


def main() -> int:
    args = parse_args()
    if args.feature_root is None:
        args.feature_root = args.parent_root
    run_dir = args.out_root / timestamp_slug()
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        run_dir / "run_manifest.json",
        {
            "created_at_utc": iso_now(),
            "script": str(Path(__file__).resolve()),
            "run_dir": str(run_dir),
            "parent_root": str(args.parent_root),
            "regions": [str(r).upper() for r in args.regions],
            "git_commit": git_commit(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
            "seed": int(args.seed),
            "leakage_contract": "per-region fit/norm/checkpoint use 2008-2018 only; calibration summaries use 2019-2020 only; 2021-2022 reporting only",
        },
    )
    write_json(run_dir / "train_config.json", vars(args))
    print(f"Run directory: {run_dir}", flush=True)
    print(f"Regions: {' '.join(str(r).upper() for r in args.regions)}", flush=True)
    torch, _, _, _ = import_torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    all_cal: list[pd.DataFrame] = []
    all_sel: list[pd.DataFrame] = []
    all_reporting: list[pd.DataFrame] = []
    failures: list[dict[str, Any]] = []
    for region in [str(r).upper() for r in args.regions]:
        try:
            cal, sel, reporting = train_region(args, run_dir, region)
            if not cal.empty:
                all_cal.append(cal)
            if not sel.empty:
                all_sel.append(sel)
            if not reporting.empty:
                all_reporting.append(reporting)
        except Exception as exc:
            print(f"ERROR in {region}: {exc!r}", flush=True)
            failures.append({"region": region, "error": repr(exc)})
            (run_dir / region / "FAILED.txt").parent.mkdir(parents=True, exist_ok=True)
            (run_dir / region / "FAILED.txt").write_text(repr(exc) + "\n", encoding="utf-8")
            if args.smoke_test:
                raise
    cal_df = pd.concat(all_cal, ignore_index=True) if all_cal else pd.DataFrame()
    sel_df = pd.concat(all_sel, ignore_index=True) if all_sel else pd.DataFrame()
    rep_df = pd.concat(all_reporting, ignore_index=True) if all_reporting else pd.DataFrame()
    cal_df.to_csv(run_dir / "all_region_calibration_policy_table.csv", index=False)
    sel_df.to_csv(run_dir / "all_region_selected_policies.csv", index=False)
    rep_df.to_csv(run_dir / "all_region_reporting_only_selected_policies.csv", index=False)
    pd.DataFrame(failures).to_csv(run_dir / "failures.csv", index=False)
    if not sel_df.empty:
        best_balanced = sel_df[sel_df["selection_rule"] == "best_balanced_robust_f1"].copy()
        best_balanced.to_csv(run_dir / "best_recall_precision_by_region.csv", index=False)
        print_table(
            "Best recall/precision model by region (calibration-selected)",
            best_balanced[
                [
                    "region",
                    "selection_rule",
                    "model_name",
                    "K",
                    "fusion_name",
                    "fusion_weight",
                    "min_recall_cal",
                    "min_precision_cal",
                    "min_lift_cal",
                    "robust_f1_cal",
                ]
            ].sort_values("region"),
            int(args.print_max_rows),
        )
    print_table("All selected policies", sel_df, int(args.print_max_rows))
    if not rep_df.empty:
        print_table("REPORTING ONLY test metrics for selected policies", rep_df, int(args.print_max_rows))
    if failures:
        print_table("Failures", pd.DataFrame(failures), int(args.print_max_rows))
    print(f"\nRun directory: {run_dir}", flush=True)
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
