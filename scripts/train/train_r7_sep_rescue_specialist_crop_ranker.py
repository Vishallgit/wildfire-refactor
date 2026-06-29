#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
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

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
TRAIN_ROOT = SCRIPT_ROOT / "train"
PREP_ROOT = SCRIPT_ROOT / "prepare"
EVAL_ROOT = SCRIPT_ROOT / "eval"
for p in [PROJECT_ROOT, SCRIPT_ROOT, TRAIN_ROOT, PREP_ROOT, EVAL_ROOT]:
    sys.path.insert(0, str(p))

import eval_r7_sep_locked as locked  # noqa: E402
from audit_r7_sep_crop_reranker_inputs import build_grid_context, label_components  # noqa: E402
from eval_r7_sep_rescue_sources_and_policies import metric_at_k, selected_component_recall  # noqa: E402
from train_r7_sep_crop_reranker import (  # noqa: E402
    FastBatchCropper,
    build_model_class,
    dataframe_batches,
    import_torch,
    numpy_batch_to_device,
)
from train_r7_sep_strong_tabular_rankers import rank_percentile  # noqa: E402
from train_r7_sep_tabular_hardneg import (  # noqa: E402
    EXPECTED_POSITIVES,
    EXPECTED_R7_CELLS,
    MONTH_VIEW,
    REGION,
    load_years,
    score_full_year,
)
from audit_r7_sep_crop_reranker_inputs import R7CropExtractor  # noqa: E402


DEFAULT_PARENT = Path("/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2")
DEFAULT_CROP_AUDIT = DEFAULT_PARENT / "r7_sep_crop_reranker_audit" / "20260627_104344"
DEFAULT_STRONG_RUN = DEFAULT_PARENT / "r7_sep_strong_tabular_rankers" / "20260627_101722"
DEFAULT_CROP_RUN = DEFAULT_PARENT / "r7_sep_crop_reranker_fast_full" / "20260627_235515"
DEFAULT_RESCUE_RUN = DEFAULT_PARENT / "r7_sep_rescue_policy_audit" / "20260628_085753"
MODEL_NAME = "r7_sep_p48_rescue_specialist_v1"
TRAIN_CORE_PROXY = DEFAULT_PARENT / "models/sep/stage7r7_training_year_cascade_filter_quick_topk25000_v1/scores/train/sep_v2/R7/train_first_stage_scores.npz"
HIGH_MODEL_REL = "models/r7_sep_strong_gbdt_binary_hardmix_v2_cap5000_hw0p5.joblib"
YEARS_EVAL = [2019, 2020, 2021, 2022]
POLICY_SPECS = {
    10_000: [0, 500, 1_000],
    15_000: [0, 1_000, 1_500, 2_000],
    20_000: [0, 1_000, 2_000, 3_000, 4_000],
    30_000: [5_000, 10_000],
}
RESCUE_FUSIONS = {
    "specialist_only": 1.0,
    "rescue70_prior30": 0.7,
    "rescue50_prior50": 0.5,
    "rescue30_prior70": 0.3,
}


@dataclass
class TrainResult:
    selected_epoch: int
    best_checkpoint: str
    final_checkpoint: str
    final_refit_used: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train targeted R7 Sep rescue-specialist P48 crop ranker.")
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--feature-root", type=Path, default=None)
    parser.add_argument("--crop-audit-run", type=Path, default=DEFAULT_CROP_AUDIT)
    parser.add_argument("--strong-tabular-run", type=Path, default=DEFAULT_STRONG_RUN)
    parser.add_argument("--crop-run", type=Path, default=DEFAULT_CROP_RUN)
    parser.add_argument("--rescue-run", type=Path, default=DEFAULT_RESCUE_RUN)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_PARENT / "r7_sep_rescue_specialist")
    parser.add_argument("--train-years", nargs="+", type=int, default=list(range(2008, 2019)))
    parser.add_argument("--cal-years", nargs="+", type=int, default=[2019, 2020])
    parser.add_argument("--test-years", nargs="+", type=int, default=[2021, 2022])
    parser.add_argument("--crop-size", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--score-batch-size", type=int, default=128)
    parser.add_argument("--steps-per-epoch", type=int, default=180)
    parser.add_argument("--max-epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260914)
    parser.add_argument("--locked-eval-script", type=Path, default=Path("scripts/eval/eval_r7_sep_locked.py"))
    parser.add_argument("--run-locked-eval", action="store_true")
    parser.add_argument("--run-component-eval", action="store_true")
    parser.add_argument("--allow-mismatch", action="store_true")
    parser.add_argument("--freeze-encoder-epoch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--final-refit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-hard-neg-per-year", type=int, default=12_000)
    parser.add_argument("--max-random-neg-per-year", type=int, default=4_000)
    parser.add_argument("--print-max-rows", type=int, default=260)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def json_safe(v: Any) -> Any:
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (set, tuple)):
        return list(v)
    return v


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=json_safe) + "\n", encoding="utf-8")


def print_table(title: str, df: pd.DataFrame, max_rows: int = 260) -> None:
    print(f"\n=== {title} ===", flush=True)
    if df is None or df.empty:
        print("(empty)", flush=True)
        return
    with pd.option_context("display.max_rows", max_rows, "display.max_columns", 90, "display.width", 240):
        print(df.head(max_rows).to_string(index=False), flush=True)


def set_seed(seed: int, torch: Any | None = None) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    if torch is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))


def deterministic_order(score: np.ndarray, row_id: np.ndarray) -> np.ndarray:
    return np.lexsort((row_id.astype(np.uint64, copy=False), -score.astype(np.float64, copy=False)))


def load_npz_year_scores(path: Path, score_key: str, years: list[int]) -> dict[int, dict[str, np.ndarray]]:
    z = np.load(path, allow_pickle=False)
    try:
        month = np.asarray(z["target_month_index"], dtype=np.int16)
        row_id = np.asarray(z["row_id"], dtype=np.uint32)
        label = np.asarray(z["label"], dtype=np.uint8)
        score = np.asarray(z[score_key], dtype=np.float64)
        month_map = json.loads((path.parent / "target_month_map.json").read_text(encoding="utf-8"))
        out: dict[int, dict[str, np.ndarray]] = {}
        for mi_raw, target in month_map.items():
            year = int(str(target)[:4])
            if year not in set(years):
                continue
            mi = int(mi_raw)
            mask = month == mi
            out[year] = {"row_id": row_id[mask], "label": label[mask], "score": score[mask]}
        return out
    finally:
        z.close()


def load_stats(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    try:
        return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
    finally:
        z.close()


def build_train_high_scores(args: argparse.Namespace, year_data: dict[int, Any], run_dir: Path, warnings: list[str]) -> dict[int, np.ndarray]:
    model_path = args.strong_tabular_run / HIGH_MODEL_REL
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    model = joblib.load(model_path)
    out: dict[int, np.ndarray] = {}
    cache_dir = run_dir / "train_source_scores"
    cache_dir.mkdir(exist_ok=True)
    for year in args.train_years:
        p = cache_dir / f"high_lgbm_train_{year}.npy"
        if p.exists():
            out[int(year)] = np.load(p, allow_pickle=False)
            continue
        t0 = time.time()
        out[int(year)] = score_full_year(model, year_data[int(year)], batch_size=65_536)
        np.save(p, out[int(year)].astype(np.float32))
        print(f"Scored train high-LGBM {year}: {time.time()-t0:.1f}s", flush=True)
    warnings.append("train-year high-LGBM rescue candidate construction uses in-sample final LightGBM source scores; final policy selection remains calibration-only.")
    return out


def build_train_core_scores(args: argparse.Namespace, year_data: dict[int, Any], warnings: list[str]) -> dict[int, np.ndarray]:
    train_scores = load_npz_year_scores(TRAIN_CORE_PROXY, "first_stage_score", args.train_years)
    out: dict[int, np.ndarray] = {}
    for year in args.train_years:
        payload = train_scores.get(int(year))
        if payload is None:
            raise KeyError(f"Missing train core proxy score year {year} in {TRAIN_CORE_PROXY}")
        yd = year_data[int(year)]
        if not np.array_equal(payload["row_id"], yd.row_index):
            # Align defensively.
            pos = np.searchsorted(payload["row_id"], yd.row_index)
            if not np.all(payload["row_id"][pos] == yd.row_index):
                raise ValueError(f"Cannot align train core proxy rows for {year}")
            out[int(year)] = payload["score"][pos]
        else:
            out[int(year)] = payload["score"]
    warnings.append(f"train-year core set uses first_stage_score proxy from {TRAIN_CORE_PROXY}, not the final calibration-only baseline_listwise_rankavg ensemble.")
    return out


def build_rescue_train_index(
    args: argparse.Namespace,
    year_data: dict[int, Any],
    core_scores: dict[int, np.ndarray],
    high_scores: dict[int, np.ndarray],
    run_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(args.seed))
    rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    low_years = {2008, 2010, 2014, 2016, 2018}
    for year in args.train_years:
        yd = year_data[int(year)]
        row_id = yd.row_index
        label = yd.labels.astype(np.uint8)
        core_top = deterministic_order(core_scores[int(year)], row_id)[:20_000]
        high_top = deterministic_order(high_scores[int(year)], row_id)[:60_000]
        core_mask = np.zeros(row_id.shape[0], dtype=bool)
        high_mask = np.zeros(row_id.shape[0], dtype=bool)
        core_mask[core_top] = True
        high_mask[high_top] = True
        rescue_mask = high_mask & ~core_mask
        rescue_idx = np.flatnonzero(rescue_mask)
        rescue_pos = rescue_idx[label[rescue_idx] > 0]
        rescue_neg = rescue_idx[label[rescue_idx] == 0]
        high_rank_full = rank_percentile(high_scores[int(year)], row_id)
        hard_order = rescue_neg[np.argsort(-high_scores[int(year)][rescue_neg], kind="mergesort")]
        hard_take_n = min(int(args.max_hard_neg_per_year), int(hard_order.shape[0]))
        hard_take = hard_order[:hard_take_n]
        remaining_neg = np.setdiff1d(rescue_neg, hard_take, assume_unique=False)
        rand_take_n = min(int(args.max_random_neg_per_year), int(remaining_neg.shape[0]))
        rand_take = rng.choice(remaining_neg, size=rand_take_n, replace=False) if rand_take_n else np.array([], dtype=np.int64)
        for idx in rescue_pos:
            rows.append(
                {
                    "target_year": int(year),
                    "year": int(year),
                    "cell_id": int(row_id[idx]),
                    "row_id": int(row_id[idx]),
                    "label": 1,
                    "sample_type": "positive",
                    "sample_group": "positive",
                    "rank_score": float(high_rank_full[idx]),
                    "source_score": float(high_scores[int(year)][idx]),
                    "sample_weight": 1.0,
                }
            )
        for idx in hard_take:
            rows.append(
                {
                    "target_year": int(year),
                    "year": int(year),
                    "cell_id": int(row_id[idx]),
                    "row_id": int(row_id[idx]),
                    "label": 0,
                    "sample_type": "hard_rescue_negative",
                    "sample_group": "hard_rescue_negative",
                    "rank_score": float(high_rank_full[idx]),
                    "source_score": float(high_scores[int(year)][idx]),
                    "sample_weight": 1.0,
                }
            )
        for idx in rand_take:
            rows.append(
                {
                    "target_year": int(year),
                    "year": int(year),
                    "cell_id": int(row_id[idx]),
                    "row_id": int(row_id[idx]),
                    "label": 0,
                    "sample_type": "random_rescue_negative",
                    "sample_group": "random_rescue_negative",
                    "rank_score": float(high_rank_full[idx]),
                    "source_score": float(high_scores[int(year)][idx]),
                    "sample_weight": 0.5,
                }
            )
        summary.append(
            {
                "year": int(year),
                "rescue_pool_size": int(rescue_idx.shape[0]),
                "positives_in_rescue": int(rescue_pos.shape[0]),
                "negatives_in_rescue": int(rescue_neg.shape[0]),
                "hard_negatives_sampled": int(hard_take.shape[0]),
                "random_negatives_sampled": int(rand_take.shape[0]),
                "low_year_oversample": bool(int(year) in low_years),
            }
        )
    df = pd.DataFrame(rows)
    summary_df = pd.DataFrame(summary)
    df.to_csv(run_dir / "train_rescue_sample_index.csv", index=False)
    summary_df.to_csv(run_dir / "rescue_only_training_pool_summary.csv", index=False)
    return df, summary_df


def make_epoch_frame(index_df: pd.DataFrame, years: list[int], steps: int, batch_size: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(int(seed))
    targets = {
        "positive": 0.35,
        "hard_rescue_negative": 0.45,
        "random_rescue_negative": 0.15,
        "near_positive_buffer": 0.05,
    }
    available = set(index_df["sample_group"].unique())
    targets = {k: v for k, v in targets.items() if k in available}
    total = sum(targets.values())
    targets = {k: v / total for k, v in targets.items()}
    total_n = int(steps) * int(batch_size)
    frames: list[pd.DataFrame] = []
    low_years = {2008, 2010, 2014, 2016, 2018}
    year_weights = np.asarray([1.5 if int(y) in low_years else 1.0 for y in years], dtype=np.float64)
    year_weights /= year_weights.sum()
    for group, frac in targets.items():
        count = max(1, int(round(total_n * frac)))
        chosen_years = rng.choice(np.asarray(years, dtype=np.int16), size=count, replace=True, p=year_weights)
        for year in sorted(set(int(v) for v in chosen_years)):
            n = int(np.count_nonzero(chosen_years == year))
            sub = index_df[(index_df["target_year"] == year) & (index_df["sample_group"] == group)]
            if sub.empty:
                continue
            take = sub.iloc[rng.choice(sub.shape[0], size=n, replace=sub.shape[0] < n)]
            frames.append(take)
    out = pd.concat(frames, ignore_index=True) if frames else index_df.head(0).copy()
    if out.shape[0] < total_n and not out.empty:
        extra = out.iloc[rng.choice(out.shape[0], size=total_n - out.shape[0], replace=True)]
        out = pd.concat([out, extra], ignore_index=True)
    elif out.shape[0] > total_n:
        out = out.iloc[rng.choice(out.shape[0], size=total_n, replace=False)]
    return out.sample(frac=1.0, random_state=int(seed)).reset_index(drop=True)


def score_frame(
    model: Any,
    frame: pd.DataFrame,
    cropper: FastBatchCropper,
    stats: dict[str, np.ndarray],
    crop_size: int,
    batch_size: int,
    device: Any,
    torch: Any,
    seed: int,
    log_prefix: str = "score",
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    model.eval()
    batches = dataframe_batches(frame, int(batch_size), int(seed), year_grouped=True)
    t0 = time.time()
    with torch.no_grad():
        for i, batch_df in enumerate(batches, start=1):
            batch_np = cropper.extract_frame(batch_df, int(crop_size), stats=stats)
            batch = numpy_batch_to_device(batch_np, torch, device)
            logits = model(batch["dynamic"], batch["static"], batch["canonical"])
            scores = logits.detach().cpu().numpy().astype(np.float64)
            for j, score in enumerate(scores):
                rows.append(
                    {
                        "year": int(batch_np["year"][j]),
                        "row_id": int(batch_np["cell_id"][j]),
                        "label": int(batch_np["label"][j]),
                        "rank_score": float(batch_np["prior_rank"][j]) if np.isfinite(batch_np["prior_rank"][j]) else np.nan,
                        "specialist_score": float(score),
                    }
                )
            if i == 1 or i % 100 == 0 or i == len(batches):
                rate = (i * int(batch_size)) / max(time.time() - t0, 1e-6)
                print(f"{log_prefix}: batch {i}/{len(batches)} ({rate:.1f} samples/s)", flush=True)
    return pd.DataFrame(rows)


def rescue_validation_metrics(scored: pd.DataFrame) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    if scored.empty:
        return {}
    y = scored["label"].to_numpy(np.uint8).astype(bool)
    s = scored["specialist_score"].to_numpy(np.float64)
    row_id = scored["row_id"].to_numpy(np.uint32)
    order = deterministic_order(s, row_id)
    positives = int(y.sum())
    prevalence = positives / y.shape[0] if y.shape[0] else 0.0
    out: dict[str, float] = {
        "rescue_auprc": float(average_precision_score(y.astype(np.uint8), s)) if np.unique(y).size > 1 else math.nan,
        "rescue_auroc": float(roc_auc_score(y.astype(np.uint8), s)) if np.unique(y).size > 1 else math.nan,
    }
    for k in [500, 1000, 2000]:
        kk = min(int(k), y.shape[0])
        tp = int(y[order[:kk]].sum())
        precision = tp / kk if kk else 0.0
        out[f"recall_at_{k}"] = tp / positives if positives else 0.0
        out[f"lift_at_{k}"] = precision / prevalence if prevalence else 0.0
        out[f"tp_at_{k}"] = float(tp)
    return out


def set_encoder_frozen(model: Any, frozen: bool) -> None:
    prefixes = ("month_encoder", "temporal_gru", "static_encoder")
    for name, param in model.named_parameters():
        if name.startswith(prefixes):
            param.requires_grad = not frozen


def train_loop(
    args: argparse.Namespace,
    run_dir: Path,
    train_index: pd.DataFrame,
    cropper: FastBatchCropper,
    stats: dict[str, np.ndarray],
    init_checkpoint: Path,
    final_refit: bool,
) -> tuple[TrainResult, pd.DataFrame, pd.DataFrame, Any]:
    torch, nn, F, _ = import_torch()
    set_seed(args.seed, torch)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Model = build_model_class(torch, nn, F)

    def init_model() -> Any:
        model = Model().to(device)
        state = torch.load(init_checkpoint, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        return model

    def run_fit(model: Any, fit_df: pd.DataFrame, fit_years: list[int], epochs: int, validate: bool) -> tuple[Any, list[dict[str, Any]], pd.DataFrame, int, str]:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
        scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
        bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(1.0, device=device))
        val_df = train_index[train_index["target_year"] == 2018].reset_index(drop=True)
        hist: list[dict[str, Any]] = []
        best_score = -1.0
        best_epoch = 0
        best_path = run_dir / "checkpoints" / f"{MODEL_NAME}_best_internal.pt"
        stale = 0
        best_val = pd.DataFrame()
        for epoch in range(1, int(epochs) + 1):
            if args.freeze_encoder_epoch and epoch == 1:
                set_encoder_frozen(model, True)
            elif args.freeze_encoder_epoch and epoch == 2:
                set_encoder_frozen(model, False)
                optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
            epoch_df = make_epoch_frame(fit_df, fit_years, steps=12 if args.smoke_test else int(args.steps_per_epoch), batch_size=int(args.batch_size), seed=int(args.seed) + epoch)
            batches = dataframe_batches(epoch_df, int(args.batch_size), int(args.seed) + 7000 + epoch, year_grouped=True)
            model.train()
            bce_losses: list[float] = []
            pair_losses: list[float] = []
            total_losses: list[float] = []
            pair_counts = 0
            t0 = time.time()
            for bi, batch_df in enumerate(batches, start=1):
                batch_np = cropper.extract_frame(batch_df, int(args.crop_size), stats=stats)
                batch = numpy_batch_to_device(batch_np, torch, device)
                label = batch["label"].float()
                weight_np = batch_df["sample_weight"].to_numpy(np.float32)
                weight = torch.from_numpy(weight_np).to(device)
                years_t = batch["year"]
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    logits = model(batch["dynamic"], batch["static"], batch["canonical"])
                    loss_bce = (bce(logits, label) * weight).mean()
                    # Inline same-year pairwise loss, slightly stronger than the base crop run.
                    losses = []
                    pairs = 0
                    for yv in torch.unique(years_t):
                        mask = years_t == yv
                        pos = logits[mask & (label > 0.5)]
                        neg = logits[mask & (label <= 0.5)]
                        if pos.numel() == 0 or neg.numel() == 0:
                            continue
                        pos = pos[:16]
                        neg = neg[:48]
                        losses.append(torch.nn.functional.softplus(neg[:, None] - pos[None, :]).mean())
                        pairs += int(pos.numel() * neg.numel())
                    loss_pair = torch.stack(losses).mean() if losses else logits.new_tensor(0.0)
                    loss = loss_bce + 0.5 * loss_pair
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                bce_losses.append(float(loss_bce.detach().cpu()))
                pair_losses.append(float(loss_pair.detach().cpu()))
                total_losses.append(float(loss.detach().cpu()))
                pair_counts += pairs
                if bi == 1 or bi % 50 == 0 or bi == len(batches):
                    rate = bi * int(args.batch_size) / max(time.time() - t0, 1e-6)
                    print(f"{MODEL_NAME}: epoch {epoch}/{epochs} batch {bi}/{len(batches)} ({rate:.1f} samples/s)", flush=True)
            row = {
                "epoch": int(epoch),
                "train_bce": float(np.mean(bce_losses)),
                "train_pairwise": float(np.mean(pair_losses)),
                "train_total": float(np.mean(total_losses)),
                "valid_pair_count": int(pair_counts),
            }
            if validate:
                print(f"{MODEL_NAME}: validating epoch {epoch} on 2018 rescue-only pool ({val_df.shape[0]} rows)", flush=True)
                scored_val = score_frame(model, val_df, cropper, stats, int(args.crop_size), int(args.score_batch_size), device, torch, int(args.seed) + 9000 + epoch, log_prefix=f"val2018_epoch{epoch}")
                metrics = rescue_validation_metrics(scored_val)
                row.update(metrics)
                score = (float(metrics.get("recall_at_2000", 0.0)), float(metrics.get("lift_at_2000", 0.0)), float(metrics.get("rescue_auprc", 0.0)))
                numeric = score[0] * 10_000.0 + score[1] + score[2] / 100.0
                if numeric > best_score:
                    best_score = numeric
                    best_epoch = epoch
                    best_val = scored_val
                    torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "init_checkpoint": str(init_checkpoint)}, best_path)
                    stale = 0
                else:
                    stale += 1
                    if stale >= int(args.patience):
                        hist.append(row)
                        print(f"{MODEL_NAME}: early stopping after epoch {epoch}", flush=True)
                        break
            hist.append(row)
        return model, hist, best_val, best_epoch if best_epoch else int(epochs), str(best_path)

    fit_years = [int(y) for y in args.train_years if int(y) < 2018]
    fit_df = train_index[train_index["target_year"].isin(fit_years)].reset_index(drop=True)
    if args.smoke_test:
        fit_df = fit_df.groupby(["target_year", "sample_group"], group_keys=False).head(80).reset_index(drop=True)
    model = init_model()
    run_dir.joinpath("checkpoints").mkdir(exist_ok=True)
    model, hist, best_val, selected_epoch, best_path = run_fit(model, fit_df, fit_years, int(args.max_epochs), validate=True)

    final_refit_used = bool(final_refit)
    if final_refit_used:
        final_model = init_model()
        final_df = train_index[train_index["target_year"].isin(args.train_years)].reset_index(drop=True)
        _, refit_hist, _, _, _ = run_fit(final_model, final_df, [int(y) for y in args.train_years], selected_epoch, validate=False)
        for row in refit_hist:
            row["phase"] = "final_refit"
        hist.extend(refit_hist)
    else:
        final_model = init_model()
        state = torch.load(best_path, map_location=device)
        final_model.load_state_dict(state["model_state_dict"])
    final_path = run_dir / "checkpoints" / f"{MODEL_NAME}_final.pt"
    torch.save({"model_state_dict": final_model.state_dict(), "selected_epoch": selected_epoch, "final_refit_used": final_refit_used, "init_checkpoint": str(init_checkpoint)}, final_path)
    hist_df = pd.DataFrame(hist)
    return TrainResult(selected_epoch, best_path, str(final_path), final_refit_used), hist_df, best_val, final_model


def load_eval_frames(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    core = pd.read_csv(args.rescue_run / "candidate_scores/r7_crop48_bce_pairrank_v1__baseline_listwise_rankavg__M20000.csv")
    high = pd.read_csv(args.rescue_run / "candidate_pools/rescue_r7_sep_strong_gbdt_binary_hardmix_v2_cap5000_hw0p5_m60000.csv")
    high_crop_path = args.rescue_run / "candidate_scores/r7_crop48_bce_pairrank_v1__r7_sep_strong_gbdt_binary_hardmix_v2_cap5000_hw0p5__M60000.csv"
    high_crop = pd.read_csv(high_crop_path) if high_crop_path.exists() else pd.DataFrame()
    if not high_crop.empty:
        high = high.merge(high_crop[["year", "row_id", "crop_score"]].rename(columns={"crop_score": "base_crop_score"}), on=["year", "row_id"], how="left")
    else:
        high["base_crop_score"] = high["rank_score"]
    high["base_crop_score"] = high["base_crop_score"].fillna(high["rank_score"])
    rescue_rows = []
    for year in YEARS_EVAL:
        c = set(core[core["year"] == year]["row_id"].astype(int))
        h = high[high["year"] == year].copy()
        rescue_rows.append(h[~h["row_id"].astype(int).isin(c)])
    rescue = pd.concat(rescue_rows, ignore_index=True)
    return core, high, rescue


def full_policy_scores(
    *,
    year_data: dict[int, Any],
    core: pd.DataFrame,
    rescue_scored: pd.DataFrame,
    total_k: int,
    rescue_k: int,
    rescue_fusion: str,
) -> tuple[dict[int, np.ndarray], list[dict[str, Any]]]:
    w = RESCUE_FUSIONS[rescue_fusion]
    rows = []
    scores_by_year: dict[int, np.ndarray] = {}
    for year in YEARS_EVAL:
        yd = year_data[int(year)]
        full = -1_000_000.0 + np.arange(yd.row_index.shape[0], dtype=np.float64) * -1e-9
        core_y = core[core["year"] == year].copy()
        rescue_y = rescue_scored[rescue_scored["year"] == year].copy()
        core_rank = 0.3 * rank_percentile(core_y["crop_score"].to_numpy(np.float64), core_y["row_id"].to_numpy(np.uint32)) + 0.7 * core_y["rank_score"].to_numpy(np.float64)
        rescue_rank = w * rank_percentile(rescue_y["specialist_score"].to_numpy(np.float64), rescue_y["row_id"].to_numpy(np.uint32)) + (1.0 - w) * rescue_y["rank_score"].to_numpy(np.float64)
        k_core = min(max(0, int(total_k) - int(rescue_k)), core_y.shape[0])
        k_rescue = min(int(rescue_k), rescue_y.shape[0])
        if not core_y.empty:
            pos = np.searchsorted(yd.row_index, core_y["row_id"].to_numpy(np.uint32))
            full[pos] = 1.0 + 1e-6 * core_y["rank_score"].to_numpy(np.float64)
        if not rescue_y.empty:
            pos = np.searchsorted(yd.row_index, rescue_y["row_id"].to_numpy(np.uint32))
            full[pos] = 1.0 + 5e-7 * rescue_y["rank_score"].to_numpy(np.float64)
        if k_core:
            order = deterministic_order(core_rank, core_y["row_id"].to_numpy(np.uint32))[:k_core]
            chosen = core_y.iloc[order]
            pos = np.searchsorted(yd.row_index, chosen["row_id"].to_numpy(np.uint32))
            full[pos] = 3.0 + np.linspace(1.0, 0.0, pos.shape[0], endpoint=False)
        if k_rescue:
            order = deterministic_order(rescue_rank, rescue_y["row_id"].to_numpy(np.uint32))[:k_rescue]
            chosen = rescue_y.iloc[order]
            pos = np.searchsorted(yd.row_index, chosen["row_id"].to_numpy(np.uint32))
            full[pos] = 2.0 + np.linspace(1.0, 0.0, pos.shape[0], endpoint=False)
        scores_by_year[int(year)] = full
        selected = full >= 2.0
        label = yd.labels.astype(bool)
        positives = int(label.sum())
        tp = int(label[selected].sum())
        precision = tp / max(1, int(selected.sum()))
        prevalence = positives / label.shape[0]
        rows.append(
            {
                "policy_name": f"{MODEL_NAME}__K{total_k}__rescue{rescue_k}__{rescue_fusion}",
                "year": int(year),
                "K": int(total_k),
                "K_core": int(k_core),
                "K_rescue": int(k_rescue),
                "actual_alerts": int(selected.sum()),
                "rescue_fusion": rescue_fusion,
                "TP": tp,
                "recall": tp / positives if positives else 0.0,
                "precision": precision,
                "lift": precision / prevalence if prevalence else 0.0,
            }
        )
    return scores_by_year, rows


def save_npz_predictions(run_dir: Path, model_name: str, scores_by_year: dict[int, np.ndarray], year_data: dict[int, Any]) -> Path:
    pred_dir = run_dir / "predictions" / MONTH_VIEW / REGION
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows: list[np.ndarray] = []
    months: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    month_map = {}
    for mi, year in enumerate(YEARS_EVAL):
        yd = year_data[int(year)]
        rows.append(yd.row_index.astype(np.uint32))
        months.append(np.full(yd.row_index.shape[0], mi, dtype=np.uint16))
        labels.append(yd.labels.astype(np.uint8))
        scores.append(scores_by_year[int(year)].astype(np.float32))
        month_map[str(mi)] = f"{year}-09"
    path = pred_dir / f"{model_name}_scores.npz"
    np.savez_compressed(path, row_id=np.concatenate(rows), target_month_index=np.concatenate(months), label=np.concatenate(labels), score=np.concatenate(scores))
    write_json(pred_dir / "target_month_map.json", month_map)
    return path


def calibration_table(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cal = metrics[metrics["year"].isin([2019, 2020])]
    for keys, group in cal.groupby(["policy_name", "K", "K_core", "K_rescue", "rescue_fusion"]):
        by = {int(r.year): r for r in group.itertuples(index=False)}
        if 2019 not in by or 2020 not in by:
            continue
        row = dict(zip(["policy_name", "K", "K_core", "K_rescue", "rescue_fusion"], keys))
        for year in [2019, 2020]:
            r = by[year]
            row[f"TP_{year}"] = int(r.TP)
            row[f"recall_{year}"] = float(r.recall)
            row[f"precision_{year}"] = float(r.precision)
            row[f"lift_{year}"] = float(r.lift)
            if hasattr(r, "component_recall"):
                row[f"component_recall_{year}"] = float(r.component_recall)
        row["min_recall_cal"] = min(row["recall_2019"], row["recall_2020"])
        row["min_lift_cal"] = min(row["lift_2019"], row["lift_2020"])
        if "component_recall_2019" in row:
            row["min_component_recall_cal"] = min(row["component_recall_2019"], row["component_recall_2020"])
        rows.append(row)
    return pd.DataFrame(rows)


def select_rules(cal: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def choose(rule: str, sub: pd.DataFrame, sort_cols: list[str], ascending: list[bool]) -> None:
        if sub.empty:
            rows.append({"rule": rule, "selected_policy": "", "K": np.nan, "K_core": np.nan, "K_rescue": np.nan, "rescue_fusion": "", "min_recall_cal": np.nan, "min_lift_cal": np.nan, "min_component_recall_cal": np.nan})
            return
        r = sub.sort_values(sort_cols, ascending=ascending).iloc[0]
        rows.append(
            {
                "rule": rule,
                "selected_policy": r.policy_name,
                "K": int(r.K),
                "K_core": int(r.K_core),
                "K_rescue": int(r.K_rescue),
                "rescue_fusion": r.rescue_fusion,
                "min_recall_cal": float(r.min_recall_cal),
                "min_lift_cal": float(r.min_lift_cal),
                "min_component_recall_cal": float(getattr(r, "min_component_recall_cal", np.nan)),
            }
        )

    choose("rule1_K_le_10000_lift_ge_4p5", cal[(cal["K"] <= 10_000) & (cal["min_lift_cal"] >= 4.5)], ["min_recall_cal", "min_lift_cal", "K"], [False, False, True])
    choose("rule2_K_le_20000_lift_ge_3", cal[(cal["K"] <= 20_000) & (cal["min_lift_cal"] >= 3.0)], ["min_recall_cal", "min_lift_cal", "K"], [False, False, True])
    choose("rule3_K_le_30000_lift_ge_2p5", cal[(cal["K"] <= 30_000) & (cal["min_lift_cal"] >= 2.5)], ["min_recall_cal", "min_lift_cal", "K"], [False, False, True])
    choose("rule4_component_aware", cal[(cal["K"] <= 20_000) & (cal["min_lift_cal"] >= 3.0)], ["min_component_recall_cal", "min_recall_cal"], [False, False])
    return pd.DataFrame(rows)


def reporting_table(metrics: pd.DataFrame, selections: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sel in selections.itertuples(index=False):
        if not str(sel.selected_policy):
            continue
        sub = metrics[(metrics["policy_name"] == str(sel.selected_policy)) & (metrics["K"] == int(sel.K)) & (metrics["year"].isin([2021, 2022]))]
        by = {int(r.year): r for r in sub.itertuples(index=False)}
        row = {"selected_rule": sel.rule, "selected_policy": sel.selected_policy, "K": int(sel.K)}
        for year in [2021, 2022]:
            r = by.get(year)
            row[f"recall_{year}"] = float(r.recall) if r is not None else np.nan
            row[f"lift_{year}"] = float(r.lift) if r is not None else np.nan
            row[f"TP_{year}"] = int(r.TP) if r is not None else np.nan
            row[f"component_recall_{year}"] = float(getattr(r, "component_recall", np.nan)) if r is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def run_locked_eval(args: argparse.Namespace, run_dir: Path) -> str:
    cmd = [
        sys.executable,
        str((PROJECT_ROOT / args.locked_eval_script).resolve() if not args.locked_eval_script.is_absolute() else args.locked_eval_script),
        "--parent-root",
        str(args.parent_root),
        "--pred-root",
        str(run_dir),
        "--auto-discover",
        "--years",
        "2019",
        "2020",
        "2021",
        "2022",
        "--out-dir",
        str(run_dir / "eval"),
        "--max-print-rows",
        str(args.print_max_rows),
    ]
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    return " ".join(cmd)


def main() -> int:
    args = parse_args()
    if args.feature_root is None:
        args.feature_root = args.parent_root
    run_dir = args.out_root / timestamp_slug()
    for child in ["checkpoints", "predictions", "eval", "component_eval", "candidate_scores", "train_source_scores"]:
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    write_json(
        run_dir / "run_manifest.json",
        {
            "created_at_utc": iso_now(),
            "script": str(Path(__file__).resolve()),
            "run_dir": str(run_dir),
            "parent_root": str(args.parent_root),
            "crop_run": str(args.crop_run),
            "rescue_run": str(args.rescue_run),
            "git_commit": git_commit(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "leakage_contract": "model fitting/checkpoint selection 2008-2018 only; calibration selection 2019-2020 only; 2021-2022 reporting only",
        },
    )
    write_json(run_dir / "train_config.json", vars(args))
    print(f"Run directory: {run_dir}", flush=True)

    torch, nn, F, _ = import_torch()
    set_seed(args.seed, torch)
    all_years = sorted(set([*args.train_years, *args.cal_years, *args.test_years]))
    year_data = load_years(args.parent_root, all_years, allow_mismatch=args.allow_mismatch)
    sanity_rows = []
    for year in all_years:
        yd = year_data[int(year)]
        pos = int(yd.labels.sum())
        sanity_rows.append({"year": int(year), "n_cells": int(yd.row_index.shape[0]), "positives": pos, "expected_positives": EXPECTED_POSITIVES.get(int(year)), "match_ok": bool(yd.row_index.shape[0] == EXPECTED_R7_CELLS and pos == EXPECTED_POSITIVES.get(int(year)))})
    sanity = pd.DataFrame(sanity_rows)
    sanity.to_csv(run_dir / "data_sanity.csv", index=False)
    if not bool(sanity["match_ok"].all()):
        raise RuntimeError("Data sanity failed")

    ctx = build_grid_context(args.parent_root, year_data[2019].row_index)
    component_info = None
    if args.run_component_eval:
        component_info, component_summary = label_components(year_data, ctx, all_years)
        component_summary.to_csv(run_dir / "component_eval" / "component_summary.csv", index=False)
    extractor = R7CropExtractor(args.parent_root, year_data, ctx)
    cropper = FastBatchCropper(extractor)
    stats_path = args.crop_run / "normalization_stats.npz"
    stats = load_stats(stats_path)
    init_checkpoint = args.crop_run / "checkpoints" / "r7_crop48_bce_pairrank_v1_final.pt"
    if not init_checkpoint.exists():
        raise FileNotFoundError(init_checkpoint)

    core_train_scores = build_train_core_scores(args, year_data, warnings)
    high_train_scores = build_train_high_scores(args, year_data, run_dir, warnings)
    train_index, pool_summary = build_rescue_train_index(args, year_data, core_train_scores, high_train_scores, run_dir)
    if args.smoke_test:
        train_index = train_index.groupby(["target_year", "sample_group"], group_keys=False).head(64).reset_index(drop=True)

    result, history, val_scored, final_model = train_loop(args, run_dir, train_index, cropper, stats, init_checkpoint, final_refit=bool(args.final_refit))
    history.to_csv(run_dir / "training_history.csv", index=False)
    val_metrics = pd.DataFrame([rescue_validation_metrics(val_scored)])
    val_metrics.insert(0, "epoch", int(result.selected_epoch))
    val_metrics.to_csv(run_dir / "validation_2018_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "model_name": MODEL_NAME,
                "init_checkpoint": str(init_checkpoint),
                "selected_epoch": int(result.selected_epoch),
                "best_checkpoint": result.best_checkpoint,
                "final_checkpoint": result.final_checkpoint,
                "final_refit_used": bool(result.final_refit_used),
            }
        ]
    ).to_csv(run_dir / "model_checkpoint_manifest.csv", index=False)

    core_eval, _, rescue_eval = load_eval_frames(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    final_model.to(device)
    print(f"Scoring eval rescue-only pool with {MODEL_NAME}: {rescue_eval.shape[0]} rows", flush=True)
    rescue_scored = score_frame(final_model, rescue_eval, cropper, stats, int(args.crop_size), int(args.score_batch_size), device, torch, int(args.seed) + 4242, log_prefix="eval_rescue_specialist")
    rescue_scored = rescue_eval.merge(rescue_scored[["year", "row_id", "specialist_score"]], on=["year", "row_id"], how="left")
    if rescue_scored["specialist_score"].isna().any():
        raise RuntimeError("Missing specialist scores in eval rescue pool")
    rescue_scored.to_csv(run_dir / "candidate_scores" / f"{MODEL_NAME}_eval_rescue_only_scores.csv", index=False)

    pred_rows = []
    metric_rows = []
    component_rows = []
    for total_k, rescue_ks in POLICY_SPECS.items():
        for rescue_k in rescue_ks:
            for fusion in RESCUE_FUSIONS:
                scores_by_year, rows = full_policy_scores(year_data=year_data, core=core_eval, rescue_scored=rescue_scored, total_k=int(total_k), rescue_k=int(rescue_k), rescue_fusion=fusion)
                model_name = f"{MODEL_NAME}__K{total_k}__rescue{rescue_k}__{fusion}"
                path = save_npz_predictions(run_dir, model_name, scores_by_year, year_data)
                pred_rows.append({"policy_name": model_name, "K": int(total_k), "K_rescue": int(rescue_k), "rescue_fusion": fusion, "prediction_path": str(path)})
                for row in rows:
                    row["policy_name"] = model_name
                    if component_info is not None:
                        yd = year_data[int(row["year"])]
                        order = deterministic_order(scores_by_year[int(row["year"])], yd.row_index)
                        selected = np.zeros(yd.row_index.shape[0], dtype=bool)
                        selected[order[: min(int(row["K"]), order.shape[0])]] = True
                        comp = selected_component_recall(selected, yd.labels.astype(bool), component_info[int(row["year"])])
                        row["component_recall"] = comp["component_recall"]
                        component_rows.append({"policy_name": model_name, **row, **comp})
                    metric_rows.append(row)
    pred_manifest = pd.DataFrame(pred_rows)
    pred_manifest.to_csv(run_dir / "prediction_manifest.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    component_df = pd.DataFrame(component_rows)
    component_df.to_csv(run_dir / "component_recall.csv", index=False)
    cal = calibration_table(metrics)
    cal.to_csv(run_dir / "policy_metrics_calibration.csv", index=False)
    reporting = metrics[metrics["year"].isin([2021, 2022])].copy()
    reporting.to_csv(run_dir / "policy_metrics_reporting_only.csv", index=False)
    selections = select_rules(cal)
    selections.to_csv(run_dir / "candidate_selections.csv", index=False)
    selected_reporting = reporting_table(metrics, selections)
    selected_reporting.to_csv(run_dir / "reporting_only_selected_policies.csv", index=False)

    ref_rows = []
    refs = [
        ("core_K10", 10_000, 0.4295, 5.50),
        ("core_K7p5", 7_500, 0.3518, 6.01),
        ("current_core18k_rescue2k_K20", 20_000, 0.5772, 3.69),
    ]
    for name, k, ref_recall, ref_lift in refs:
        sub = cal[cal["K"] == int(k)].sort_values(["min_recall_cal", "min_lift_cal"], ascending=False)
        if sub.empty:
            ref_rows.append({"reference": name, "K": k, "reference_min_recall": ref_recall, "reference_min_lift": ref_lift})
        else:
            b = sub.iloc[0]
            ref_rows.append({"reference": name, "K": k, "reference_min_recall": ref_recall, "reference_min_lift": ref_lift, "best_policy": b.policy_name, "best_min_recall": float(b.min_recall_cal), "best_min_lift": float(b.min_lift_cal), "beats_reference": bool(float(b.min_recall_cal) > ref_recall and float(b.min_lift_cal) >= 0.95 * ref_lift)})
    refs_df = pd.DataFrame(ref_rows)
    refs_df.to_csv(run_dir / "reference_comparison.csv", index=False)

    adopt = False
    reasons = []
    k20 = cal[cal["K"] == 20_000]
    if not k20.empty:
        b20 = k20.sort_values(["min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]
        if float(b20.min_recall_cal) >= 0.6000 and float(b20.min_lift_cal) >= 3.3:
            adopt = True
            reasons.append(f"K20 pass: min_recall={b20.min_recall_cal:.4f}, min_lift={b20.min_lift_cal:.3f}")
    k10 = cal[cal["K"] == 10_000]
    if not k10.empty:
        b10 = k10.sort_values(["min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]
        if float(b10.min_recall_cal) >= 0.4500 and float(b10.min_lift_cal) >= 5.0:
            adopt = True
            reasons.append(f"K10 pass: min_recall={b10.min_recall_cal:.4f}, min_lift={b10.min_lift_cal:.3f}")
    comp_pass = pd.DataFrame()
    if "min_component_recall_cal" in cal.columns:
        comp_pass = cal[(cal["K"] <= 20_000) & (cal["min_lift_cal"] >= 3.0) & (cal["min_component_recall_cal"] >= 0.61) & (cal["min_recall_cal"] >= 0.5572)]
        if not comp_pass.empty:
            adopt = True
            b = comp_pass.sort_values(["min_component_recall_cal", "min_recall_cal"], ascending=False).iloc[0]
            reasons.append(f"component pass: min_component_recall={b.min_component_recall_cal:.4f}, min_recall={b.min_recall_cal:.4f}")
    best_policy = ""
    if adopt:
        candidates = pd.concat([k20, k10, comp_pass], ignore_index=True).drop_duplicates("policy_name")
        best = candidates.sort_values(["min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]
        best_policy = str(best.policy_name)
    decision = {
        "adopt_rescue_specialist": bool(adopt),
        "reason": "; ".join(reasons) if reasons else "No GO/NO-GO adoption rule passed.",
        "final_policy_if_adopted": best_policy,
        "final_policy_if_rejected": "R7_SEP_FINAL_TIERED_CORE18K_RESCUE2K",
    }
    write_json(run_dir / "go_no_go_decision.json", decision)
    locked_cmd = "(not run)"
    if args.run_locked_eval:
        locked_cmd = run_locked_eval(args, run_dir)
    (run_dir / "warnings.txt").write_text("\n".join(warnings) + ("\n" if warnings else ""), encoding="utf-8")

    print_table("Data sanity", sanity, args.print_max_rows)
    print_table("Rescue-only training pool summary", pool_summary, args.print_max_rows)
    print_table("Training summary", pd.DataFrame([{"model_name": MODEL_NAME, "init_checkpoint": str(init_checkpoint), "max_epochs": int(args.max_epochs), "selected_epoch": int(result.selected_epoch), "final_refit_used": bool(result.final_refit_used)}]))
    print_table("2018 validation", history[[c for c in ["epoch", "rescue_auprc", "rescue_auroc", "recall_at_500", "recall_at_1000", "recall_at_2000", "lift_at_500", "lift_at_1000", "lift_at_2000"] if c in history.columns]], args.print_max_rows)
    cols = ["policy_name", "K", "K_core", "K_rescue", "rescue_fusion", "recall_2019", "recall_2020", "min_recall_cal", "lift_2019", "lift_2020", "min_lift_cal", "component_recall_2019", "component_recall_2020", "min_component_recall_cal"]
    print_table("Calibration policy table", cal[[c for c in cols if c in cal.columns]].sort_values(["K", "min_recall_cal", "min_lift_cal"], ascending=[True, False, False]), args.print_max_rows)
    print_table("Candidate selections", selections, args.print_max_rows)
    print_table("REPORTING ONLY test table", selected_reporting, args.print_max_rows)
    print_table("Reference comparison", refs_df, args.print_max_rows)
    print("\n=== Locked evaluator command ===", flush=True)
    print(locked_cmd, flush=True)
    print("\n=== GO/NO-GO ===", flush=True)
    print(json.dumps(decision, indent=2), flush=True)
    print("\n=== Short diagnosis ===", flush=True)
    if not k20.empty:
        b20 = k20.sort_values(["min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]
        print(f"- Best K20 specialist policy: {b20.policy_name}, min_recall={b20.min_recall_cal:.4f}, min_lift={b20.min_lift_cal:.3f}.", flush=True)
    if not k10.empty:
        b10 = k10.sort_values(["min_recall_cal", "min_lift_cal"], ascending=False).iloc[0]
        print(f"- Best K10 specialist policy: {b10.policy_name}, min_recall={b10.min_recall_cal:.4f}, min_lift={b10.min_lift_cal:.3f}.", flush=True)
    print(f"- Adoption decision: {'adopt specialist' if adopt else 'do not adopt specialist; freeze current core18k/rescue2k policy'}.", flush=True)
    print(f"\nRun directory: {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
