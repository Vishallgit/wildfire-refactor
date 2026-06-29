#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import socket
import sys
import time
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

from audit_r7_sep_crop_reranker_inputs import DEFAULT_PARENT, R7CropExtractor  # noqa: E402
from train_r7_sep_crop_reranker import (  # noqa: E402
    FUSION_WEIGHTS,
    FastBatchCropper,
    build_model_class,
    dataframe_batches,
    import_torch,
    numpy_batch_to_device,
    timestamp_slug,
)
from train_sep_region_crop_reranker_specialists import (  # noqa: E402
    build_candidate_pool,
    build_region_grid_context,
    data_sanity,
    load_region_prior,
    load_region_years,
)


CAL_YEARS_DEFAULT = [2019, 2020]
TEST_YEARS_DEFAULT = [2021, 2022]
DEFAULT_REGIONS = ["R1", "R2", "R3", "R4", "R5", "R6"]
DEFAULT_K = [2000, 5000, 7500, 10000, 15000, 20000, 30000, 60000]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reuse trained Sep region crop rerankers on wider candidate pools.")
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument(
        "--source-run",
        type=Path,
        default=DEFAULT_PARENT / "sep_region_crop_reranker_specialists" / "20260628_025153",
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_PARENT / "sep_region_wider_crop_policy_audit")
    parser.add_argument("--regions", nargs="+", default=DEFAULT_REGIONS)
    parser.add_argument("--cal-years", nargs="+", type=int, default=CAL_YEARS_DEFAULT)
    parser.add_argument("--test-years", nargs="+", type=int, default=TEST_YEARS_DEFAULT)
    parser.add_argument("--candidate-ms", nargs="+", type=int, default=[60000])
    parser.add_argument("--policy-ks", nargs="+", type=int, default=DEFAULT_K)
    parser.add_argument("--crop-size", type=int, default=48)
    parser.add_argument("--score-batch-size", type=int, default=384)
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--log-every-batches", type=int, default=100)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def load_stats(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return {name: np.asarray(z[name], dtype=np.float32) for name in z.files}


def load_model(checkpoint_path: Path) -> Any:
    torch, nn, F, _ = import_torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cls = build_model_class(torch, nn, F)
    model = model_cls().to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def score_candidates(
    *,
    region: str,
    model: Any,
    candidate_df: pd.DataFrame,
    cropper: FastBatchCropper,
    crop_size: int,
    stats: dict[str, np.ndarray],
    batch_size: int,
    seed: int,
    log_every: int,
) -> pd.DataFrame:
    torch, _, _, _ = import_torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: list[pd.DataFrame] = []
    batches = dataframe_batches(candidate_df, int(batch_size), int(seed), year_grouped=True)
    t0 = time.time()
    with torch.no_grad():
        for batch_idx, batch_df in enumerate(batches, start=1):
            batch_np = cropper.extract_frame(batch_df, int(crop_size), stats=stats)
            batch = numpy_batch_to_device(batch_np, torch, device)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits = model(batch["dynamic"], batch["static"], batch["canonical"])
            tmp = batch_df[["year", "cell_id", "label", "rank", "rank_score", "prior_score"]].copy().reset_index(drop=True)
            tmp["crop_score"] = logits.detach().cpu().numpy().astype(np.float64)
            rows.append(tmp)
            if batch_idx == 1 or batch_idx % max(1, int(log_every)) == 0 or batch_idx == len(batches):
                done = sum(len(frame) for frame in rows)
                rate = done / max(time.time() - t0, 1e-6)
                print(f"{region}: score batch {batch_idx}/{len(batches)} rows={done} ({rate:.1f} rows/s)", flush=True)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def compute_metrics(
    *,
    region: str,
    scored: pd.DataFrame,
    year_data: dict[int, Any],
    candidate_m: int,
    policy_ks: list[int],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    scored_by_year = {int(year): sub.copy() for year, sub in scored.groupby("year", sort=True)}
    for fusion_name, weight in FUSION_WEIGHTS.items():
        model_name = f"{region.lower()}_crop48_bce_pairrank__stage7v2_m{candidate_m}__{fusion_name}"
        for year, yd in sorted(year_data.items()):
            if year not in scored_by_year:
                continue
            labels_full = yd.labels.astype(np.uint8, copy=False)
            row_ids = yd.row_index.astype(np.uint32, copy=False)
            base = pd.DataFrame({"cell_id": row_ids, "label": labels_full})
            cand = scored_by_year[year].copy()
            cand = cand.sort_values(["crop_score", "cell_id"], ascending=[False, True]).reset_index(drop=True)
            denom = max(cand.shape[0] - 1, 1)
            cand["crop_rank"] = 1.0 - (np.arange(cand.shape[0], dtype=np.float64) / float(denom))
            cand["fused_score"] = float(weight) * cand["crop_rank"].to_numpy(np.float64) + (1.0 - float(weight)) * cand[
                "rank_score"
            ].to_numpy(np.float64)
            pred = base.merge(cand[["cell_id", "fused_score"]], on="cell_id", how="left")
            tie = pred["cell_id"].to_numpy(np.float64) / max(float(pred["cell_id"].max()) + 1.0, 1.0)
            fused_values = pred["fused_score"].to_numpy(np.float64)
            pred["score"] = np.where(np.isfinite(fused_values), fused_values, -1e6 - tie)
            order = np.lexsort((pred["cell_id"].to_numpy(np.uint64), -pred["score"].to_numpy(np.float64)))
            labels = pred["label"].to_numpy(np.uint8).astype(bool)
            positives = int(labels.sum())
            prevalence = positives / max(labels.shape[0], 1)
            for k in sorted({int(v) for v in policy_ks if int(v) > 0}):
                kk = min(int(k), int(labels.shape[0]))
                tp = int(labels[order[:kk]].sum())
                precision = tp / kk if kk else 0.0
                recall = tp / positives if positives else 0.0
                rows.append(
                    {
                        "region": region,
                        "model_name": model_name,
                        "fusion_name": fusion_name,
                        "fusion_weight": float(weight),
                        "M": int(candidate_m),
                        "year": int(year),
                        "K": int(k),
                        "n_cells": int(labels.shape[0]),
                        "positives": positives,
                        "TP": tp,
                        "precision": precision,
                        "recall": recall,
                        "prevalence": prevalence,
                        "lift": precision / prevalence if prevalence else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def calibration_table(metrics: pd.DataFrame, cal_years: list[int]) -> pd.DataFrame:
    rows = []
    cal = metrics[metrics["year"].isin(cal_years)].copy()
    for (region, model, k), sub in cal.groupby(["region", "model_name", "K"], sort=False):
        item: dict[str, Any] = {"region": region, "model_name": model, "K": int(k)}
        first = sub.iloc[0]
        item.update({"fusion_name": first["fusion_name"], "fusion_weight": float(first["fusion_weight"]), "M": int(first["M"])})
        recalls: list[float] = []
        precisions: list[float] = []
        lifts: list[float] = []
        for year in cal_years:
            y = sub[sub["year"] == int(year)]
            if y.empty:
                continue
            row = y.iloc[0]
            item[f"TP_{year}"] = int(row["TP"])
            item[f"recall_{year}"] = float(row["recall"])
            item[f"precision_{year}"] = float(row["precision"])
            item[f"lift_{year}"] = float(row["lift"])
            recalls.append(float(row["recall"]))
            precisions.append(float(row["precision"]))
            lifts.append(float(row["lift"]))
        item["min_recall_cal"] = min(recalls) if recalls else np.nan
        item["min_precision_cal"] = min(precisions) if precisions else np.nan
        item["min_lift_cal"] = min(lifts) if lifts else np.nan
        item["mean_recall_cal"] = float(np.mean(recalls)) if recalls else np.nan
        item["mean_precision_cal"] = float(np.mean(precisions)) if precisions else np.nan
        rows.append(item)
    return pd.DataFrame(rows)


def target_recall_rows(cal: pd.DataFrame, targets: list[float] = [0.4, 0.5, 0.6, 0.7]) -> pd.DataFrame:
    out = []
    for region, sub in cal.groupby("region", sort=True):
        for target in targets:
            eligible = sub[sub["min_recall_cal"] >= float(target)].copy()
            if eligible.empty:
                best = sub.sort_values(["min_recall_cal", "min_precision_cal", "min_lift_cal"], ascending=False).head(1)
                if best.empty:
                    continue
                row = best.iloc[0].to_dict()
                row["target_recall"] = float(target)
                row["available"] = "no"
            else:
                best = eligible.sort_values(["min_precision_cal", "min_lift_cal", "K"], ascending=[False, False, True]).head(1)
                row = best.iloc[0].to_dict()
                row["target_recall"] = float(target)
                row["available"] = "yes"
            out.append(row)
    return pd.DataFrame(out)


def main() -> int:
    args = parse_args()
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    run_dir = args.out_root / timestamp_slug()
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        run_dir / "run_manifest.json",
        {
            "created_at_utc": iso_now(),
            "host": socket.gethostname(),
            "script": str(Path(__file__).resolve()),
            "parent_root": str(args.parent_root),
            "source_run": str(args.source_run),
            "regions": [str(r).upper() for r in args.regions],
            "candidate_ms": [int(v) for v in args.candidate_ms],
            "policy_ks": [int(v) for v in args.policy_ks],
            "notes": "Reuses already trained per-region P48 crop checkpoints; no model fitting.",
        },
    )
    write_json(run_dir / "config.json", vars(args))
    print(f"Run directory: {run_dir}", flush=True)
    all_metrics: list[pd.DataFrame] = []
    all_cal: list[pd.DataFrame] = []
    skipped: list[dict[str, Any]] = []
    for region_text in [str(r).upper() for r in args.regions]:
        region_dir = args.source_run / region_text
        manifest_path = region_dir / "checkpoint_manifest.csv"
        stats_path = region_dir / "normalization_stats.npz"
        if not manifest_path.exists() or not stats_path.exists():
            skipped.append({"region": region_text, "reason": "missing source checkpoint manifest or normalization stats"})
            continue
        manifest = pd.read_csv(manifest_path).iloc[0].to_dict()
        checkpoint_path = Path(str(manifest["final_checkpoint_path"]))
        all_years = [*args.cal_years, *args.test_years]
        try:
            (run_dir / region_text).mkdir(parents=True, exist_ok=True)
            year_data = load_region_years(args.parent_root, region_text, all_years)
            sanity = data_sanity(year_data)
            sanity.to_csv(run_dir / region_text / "data_sanity.csv", index=False)
            if not bool(sanity["match_ok"].all()):
                raise RuntimeError("data sanity failed")
            prior = load_region_prior(args.parent_root, region_text, year_data, all_years)
            if prior is None:
                skipped.append({"region": region_text, "reason": "missing stage7v2 calibration/test prior"})
                continue
            ctx = build_region_grid_context(args.parent_root, region_text, year_data[int(args.cal_years[0])].row_index)
            cropper = FastBatchCropper(R7CropExtractor(args.parent_root, year_data, ctx))
            stats = load_stats(stats_path)
            model = load_model(checkpoint_path)
            for candidate_m in [int(v) for v in args.candidate_ms]:
                region_m_dir = run_dir / region_text / f"M{candidate_m}"
                region_m_dir.mkdir(parents=True, exist_ok=True)
                candidate = build_candidate_pool(prior, candidate_m)
                if args.smoke_test:
                    candidate = candidate.groupby("year", group_keys=False).head(512).reset_index(drop=True)
                candidate.to_csv(region_m_dir / "candidate_pool.csv", index=False)
                print(
                    f"{region_text}: scoring M={candidate_m} candidates rows={candidate.shape[0]} positives={int(candidate['label'].sum())}",
                    flush=True,
                )
                scored = score_candidates(
                    region=region_text,
                    model=model,
                    candidate_df=candidate,
                    cropper=cropper,
                    crop_size=int(args.crop_size),
                    stats=stats,
                    batch_size=int(args.score_batch_size),
                    seed=int(args.seed) + candidate_m,
                    log_every=int(args.log_every_batches),
                )
                scored.to_csv(region_m_dir / "candidate_scores.csv", index=False)
                metrics = compute_metrics(
                    region=region_text,
                    scored=scored,
                    year_data=year_data,
                    candidate_m=candidate_m,
                    policy_ks=[int(v) for v in args.policy_ks],
                )
                metrics.to_csv(region_m_dir / "metrics_by_model_year_budget.csv", index=False)
                cal = calibration_table(metrics, [int(v) for v in args.cal_years])
                cal.to_csv(region_m_dir / "calibration_policy_table.csv", index=False)
                all_metrics.append(metrics)
                all_cal.append(cal)
        except Exception as exc:
            skipped.append({"region": region_text, "reason": repr(exc)})
            (run_dir / region_text / "FAILED.txt").parent.mkdir(parents=True, exist_ok=True)
            (run_dir / region_text / "FAILED.txt").write_text(repr(exc) + "\n", encoding="utf-8")
    metrics_df = pd.concat(all_metrics, ignore_index=True) if all_metrics else pd.DataFrame()
    cal_df = pd.concat(all_cal, ignore_index=True) if all_cal else pd.DataFrame()
    metrics_df.to_csv(run_dir / "all_region_metrics_by_model_year_budget.csv", index=False)
    cal_df.to_csv(run_dir / "all_region_calibration_policy_table.csv", index=False)
    target_df = target_recall_rows(cal_df) if not cal_df.empty else pd.DataFrame()
    target_df.to_csv(run_dir / "target_recall_precision_by_region.csv", index=False)
    skipped_df = pd.DataFrame(skipped)
    skipped_df.to_csv(run_dir / "skipped_or_failed_regions.csv", index=False)
    if not target_df.empty:
        cols = [
            "region",
            "target_recall",
            "available",
            "model_name",
            "K",
            "M",
            "fusion_name",
            "min_recall_cal",
            "min_precision_cal",
            "min_lift_cal",
        ]
        print("\n=== Target recall / precision by region ===", flush=True)
        print(target_df[cols].sort_values(["region", "target_recall"]).to_string(index=False), flush=True)
    if not skipped_df.empty:
        print("\n=== Skipped/failed regions ===", flush=True)
        print(skipped_df.to_string(index=False), flush=True)
    print(f"\nRun directory: {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
