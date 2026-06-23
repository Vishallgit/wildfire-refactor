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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.io_utils import atomic_save_npz, atomic_write_csv, atomic_write_json, ensure_dir  # noqa: E402
from wildfire_pipeline.resource_utils import configure_runtime_environment  # noqa: E402


@dataclass(frozen=True)
class SplitView:
    split: str
    manifest_path: Path
    manifest: dict[str, Any]
    row_index_path: Path
    row_index: np.ndarray
    target_months: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Canonical Stage 6D month-region specialist trainer. Default mode is dry-run. "
            "Training requires --execute-training or --smoke-train."
        )
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "stage6d_month_region_specialist.yaml")
    parser.add_argument("--parent-root", type=Path, required=True)
    parser.add_argument("--month", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--architecture-family", required=True)
    parser.add_argument("--model-output-root", type=Path, required=True)
    parser.add_argument("--use-stage5c-views", action="store_true")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--selection-split", default="calibration")
    parser.add_argument("--test-split", default="test_reporting_only")
    parser.add_argument("--no-test-label-selection", action="store_true")
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--write-metrics", action="store_true")
    parser.add_argument("--execute-training", action="store_true")
    parser.add_argument("--smoke-train", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-rows-per-target-month", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=20260621)
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return payload


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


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


def rel_template(template: str, target_month: str) -> Path:
    return Path(template.replace("YYYY-MM", target_month))


def set_seed(seed: int, torch: Any | None = None) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def resolve_view(parent_root: Path, month: str, region: str, split: str) -> SplitView:
    manifest_path = parent_root / "model_views" / month.lower() / region.upper() / split / "view_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing Stage 5C view manifest: {manifest_path}")
    manifest = read_json(manifest_path)
    row_index_path = Path(str(manifest["row_index_path"]))
    if not row_index_path.exists():
        raise FileNotFoundError(f"Missing Stage 5C row index: {row_index_path}")
    row_index = np.load(row_index_path, mmap_mode="r", allow_pickle=False)
    target_months = [str(value) for value in manifest["target_months"]]
    return SplitView(
        split=split,
        manifest_path=manifest_path,
        manifest=manifest,
        row_index_path=row_index_path,
        row_index=row_index,
        target_months=target_months,
    )


def feature_paths(view: SplitView, target_month: str) -> tuple[Path, Path, Path]:
    assembly = view.manifest["feature_assembly"]
    static_path = Path(str(assembly["static_features"]))
    monthly_path = rel_template(str(assembly["monthly_features_template"]), target_month)
    label_path = rel_template(str(assembly["labels_template"]), target_month)
    return static_path, monthly_path, label_path


def validate_views(views: list[SplitView]) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    for view in views:
        feature_count = int(view.manifest["feature_assembly"]["feature_count"])
        row_count = int(view.manifest["row_count"])
        checks.append(
            {
                "name": f"{view.split}_manifest_exists",
                "ok": view.manifest_path.exists(),
                "detail": str(view.manifest_path),
            }
        )
        checks.append(
            {
                "name": f"{view.split}_row_index_count_matches",
                "ok": int(view.row_index.shape[0]) == row_count,
                "detail": f"row_index={int(view.row_index.shape[0])} manifest={row_count}",
            }
        )
        checks.append(
            {
                "name": f"{view.split}_feature_count_408",
                "ok": feature_count == 408,
                "detail": f"feature_count={feature_count}",
            }
        )
        if int(view.row_index.shape[0]) != row_count:
            errors.append(f"{view.split} row index count mismatch.")
        if feature_count != 408:
            errors.append(f"{view.split} feature count expected 408, got {feature_count}.")
        for target_month in view.target_months:
            static_path, monthly_path, label_path = feature_paths(view, target_month)
            for label, path in [("static", static_path), ("monthly", monthly_path), ("labels", label_path)]:
                ok = path.exists()
                checks.append({"name": f"{view.split}_{target_month}_{label}_exists", "ok": ok, "detail": str(path)})
                if not ok:
                    errors.append(f"Missing {label} array for {view.split}/{target_month}: {path}")
    return checks, errors


def select_row_ids(row_index: np.ndarray, max_rows: int | None, seed: int, target_month: str) -> np.ndarray:
    row_ids = np.asarray(row_index, dtype=np.uint32)
    if max_rows is None or row_ids.size <= int(max_rows):
        return row_ids
    rng = np.random.default_rng(abs(hash((seed, target_month))) % (2**32))
    chosen = rng.choice(row_ids.size, size=int(max_rows), replace=False)
    chosen.sort()
    return row_ids[chosen]


def iter_batches(
    view: SplitView,
    *,
    batch_size: int,
    max_rows_per_target_month: int | None,
    seed: int,
    shuffle: bool,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    static_path = Path(str(view.manifest["feature_assembly"]["static_features"]))
    x_static = np.load(static_path, mmap_mode="r", allow_pickle=False)
    for target_month in view.target_months:
        _, monthly_path, label_path = feature_paths(view, target_month)
        x_monthly = np.load(monthly_path, mmap_mode="r", allow_pickle=False)
        y_all = np.load(label_path, mmap_mode="r", allow_pickle=False)
        row_ids = select_row_ids(view.row_index, max_rows_per_target_month, seed, target_month)
        if shuffle:
            rng = np.random.default_rng(abs(hash((seed, target_month, "shuffle"))) % (2**32))
            row_ids = row_ids.copy()
            rng.shuffle(row_ids)
        for start in range(0, int(row_ids.size), int(batch_size)):
            ids = row_ids[start : start + int(batch_size)].astype(np.int64, copy=False)
            xs = np.asarray(x_static[ids], dtype=np.float32)
            xm = np.asarray(x_monthly[ids], dtype=np.float32)
            x = np.concatenate([xs, xm], axis=1)
            y = np.asarray(y_all[ids], dtype=np.float32)
            yield x, y


def count_labels(view: SplitView, max_rows_per_target_month: int | None, seed: int) -> dict[str, Any]:
    total = 0
    positives = 0
    by_month: list[dict[str, Any]] = []
    for target_month in view.target_months:
        _, _, label_path = feature_paths(view, target_month)
        y_all = np.load(label_path, mmap_mode="r", allow_pickle=False)
        row_ids = select_row_ids(view.row_index, max_rows_per_target_month, seed, target_month)
        y = np.asarray(y_all[row_ids.astype(np.int64, copy=False)], dtype=np.uint8)
        pos = int(np.count_nonzero(y))
        n = int(y.size)
        total += n
        positives += pos
        by_month.append({"target_month": target_month, "rows": n, "positives": pos, "positive_rate": pos / n if n else 0.0})
    return {
        "split": view.split,
        "rows": total,
        "positives": positives,
        "positive_rate": positives / total if total else 0.0,
        "by_target_month": by_month,
    }


def fit_standardizer(
    view: SplitView,
    *,
    batch_size: int,
    max_rows_per_target_month: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = 0
    mean = None
    m2 = None
    for x, _ in iter_batches(
        view,
        batch_size=batch_size,
        max_rows_per_target_month=max_rows_per_target_month,
        seed=seed,
        shuffle=False,
    ):
        x64 = x.astype(np.float64, copy=False)
        batch_n = x64.shape[0]
        batch_mean = x64.mean(axis=0)
        batch_m2 = ((x64 - batch_mean) ** 2).sum(axis=0)
        if mean is None:
            n = batch_n
            mean = batch_mean
            m2 = batch_m2
        else:
            delta = batch_mean - mean
            new_n = n + batch_n
            mean = mean + delta * batch_n / new_n
            m2 = m2 + batch_m2 + (delta**2) * n * batch_n / new_n
            n = new_n
    if mean is None or m2 is None or n < 2:
        raise RuntimeError("Cannot fit standardizer with fewer than 2 rows.")
    var = m2 / max(n - 1, 1)
    scale = np.sqrt(np.maximum(var, 1e-6))
    return mean.astype(np.float32), scale.astype(np.float32)


def import_torch() -> tuple[Any, Any, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    return torch, nn, F


def build_model(torch: Any, nn: Any, input_dim: int, hidden_width: int, hidden_layers: int, dropout: float) -> Any:
    class ResidualTabularMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers: list[Any] = []
            prev = input_dim
            for _ in range(hidden_layers):
                layers.extend([nn.Linear(prev, hidden_width), nn.LayerNorm(hidden_width), nn.SiLU(), nn.Dropout(dropout)])
                prev = hidden_width
            self.net = nn.Sequential(*layers)
            self.out = nn.Linear(prev, 1)

        def forward(self, x: Any) -> Any:
            return self.out(self.net(x)).squeeze(-1)

    return ResidualTabularMLP()


def train_model(args: argparse.Namespace, cfg: dict[str, Any], train_view: SplitView, calibration_view: SplitView) -> dict[str, Any]:
    torch, nn, _ = import_torch()
    set_seed(int(args.seed), torch)
    runtime_env = configure_runtime_environment()
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg = cfg["model"]
    smoke_cfg = cfg["smoke_train"]
    smoke = bool(args.smoke_train)
    epochs = int(args.epochs or (smoke_cfg["epochs"] if smoke else model_cfg["epochs"]))
    batch_size = int(args.batch_size or (smoke_cfg["batch_size"] if smoke else model_cfg["batch_size"]))
    max_rows = args.max_rows_per_target_month
    if smoke and max_rows is None:
        max_rows = int(smoke_cfg["max_rows_per_target_month"])
    learning_rate = float(args.learning_rate or model_cfg["learning_rate"])

    train_counts = count_labels(train_view, max_rows, int(args.seed))
    positives = max(int(train_counts["positives"]), 1)
    negatives = max(int(train_counts["rows"]) - positives, 1)
    pos_weight_value = min(float(negatives / positives), float(model_cfg["max_pos_weight"]))

    mean, scale = fit_standardizer(train_view, batch_size=batch_size, max_rows_per_target_month=max_rows, seed=int(args.seed))
    ensure_dir(args.model_output_root / "checkpoints")
    atomic_save_npz(args.model_output_root / "checkpoints" / "standardizer.npz", mean=mean, scale=scale)

    model = build_model(
        torch,
        nn,
        input_dim=int(model_cfg["input_feature_count"]),
        hidden_width=int(model_cfg["hidden_width"]),
        hidden_layers=int(model_cfg["hidden_layers"]),
        dropout=float(model_cfg["dropout"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=float(model_cfg["weight_decay"]))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight_value, dtype=torch.float32, device=device))
    use_amp = bool(model_cfg.get("use_amp", True) and torch.cuda.is_available())
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_rows = 0
        for x_np, y_np in iter_batches(
            train_view,
            batch_size=batch_size,
            max_rows_per_target_month=max_rows,
            seed=int(args.seed) + epoch,
            shuffle=True,
        ):
            x_np = (x_np - mean) / scale
            x = torch.from_numpy(np.ascontiguousarray(x_np)).to(device, non_blocking=True)
            y = torch.from_numpy(np.ascontiguousarray(y_np)).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(model_cfg["gradient_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu()) * int(y_np.size)
            total_rows += int(y_np.size)
        history.append({"epoch": epoch, "train_loss": total_loss / max(total_rows, 1), "train_rows": total_rows})
        print(f"[Stage6D] epoch={epoch} train_loss={history[-1]['train_loss']:.6f} rows={total_rows}", flush=True)

    checkpoint_path = args.model_output_root / "checkpoints" / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_cfg,
            "architecture_family": args.architecture_family,
            "mean_path": str(args.model_output_root / "checkpoints" / "standardizer.npz"),
            "history": history,
        },
        checkpoint_path,
    )
    metrics = evaluate_model(
        model,
        torch,
        device,
        [train_view, calibration_view],
        batch_size=batch_size,
        max_rows_per_target_month=max_rows,
        seed=int(args.seed),
        mean=mean,
        scale=scale,
    )
    return {
        "runtime_env": runtime_env,
        "device": str(device),
        "checkpoint": str(checkpoint_path),
        "standardizer": str(args.model_output_root / "checkpoints" / "standardizer.npz"),
        "history": history,
        "metrics": metrics,
        "pos_weight": pos_weight_value,
        "smoke_train": smoke,
    }


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-score)
    y_sorted = y[order].astype(np.float64)
    total_pos = float(y_sorted.sum())
    if total_pos <= 0:
        return float("nan")
    tp = np.cumsum(y_sorted)
    precision = tp / (np.arange(y_sorted.size) + 1)
    return float((precision * y_sorted).sum() / total_pos)


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    y = y.astype(np.uint8)
    pos = int(y.sum())
    neg = int(y.size - pos)
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, y.size + 1)
    rank_sum_pos = float(ranks[y == 1].sum())
    return float((rank_sum_pos - pos * (pos + 1) / 2) / (pos * neg))


def fixed_threshold_metrics(y: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = score >= threshold
    tp = int(np.count_nonzero(pred & (y == 1)))
    fp = int(np.count_nonzero(pred & (y == 0)))
    fn = int(np.count_nonzero((~pred) & (y == 1)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def evaluate_model(
    model: Any,
    torch: Any,
    device: Any,
    views: list[SplitView],
    *,
    batch_size: int,
    max_rows_per_target_month: int | None,
    seed: int,
    mean: np.ndarray,
    scale: np.ndarray,
) -> list[dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    for view in views:
        ys: list[np.ndarray] = []
        scores: list[np.ndarray] = []
        with torch.no_grad():
            for x_np, y_np in iter_batches(
                view,
                batch_size=batch_size,
                max_rows_per_target_month=max_rows_per_target_month,
                seed=seed,
                shuffle=False,
            ):
                x_np = (x_np - mean) / scale
                x = torch.from_numpy(np.ascontiguousarray(x_np)).to(device, non_blocking=True)
                score = torch.sigmoid(model(x)).detach().cpu().numpy().astype(np.float32)
                scores.append(score)
                ys.append(y_np.astype(np.uint8))
        y = np.concatenate(ys) if ys else np.zeros((0,), dtype=np.uint8)
        score = np.concatenate(scores) if scores else np.zeros((0,), dtype=np.float32)
        threshold_metrics = fixed_threshold_metrics(y, score)
        rows.append(
            {
                "split": view.split,
                "rows": int(y.size),
                "positives": int(y.sum()),
                "score_min": float(score.min()) if score.size else float("nan"),
                "score_max": float(score.max()) if score.size else float("nan"),
                "score_mean": float(score.mean()) if score.size else float("nan"),
                "auprc": average_precision(y, score) if y.size else float("nan"),
                "auroc": roc_auc(y, score) if y.size else float("nan"),
                **threshold_metrics,
            }
        )
    return rows


def no_test_selection_audit(args: argparse.Namespace, executed_training: bool) -> dict[str, Any]:
    return {
        "passed": bool(args.no_test_label_selection),
        "test_labels_not_used_for_feature_selection": True,
        "test_labels_not_used_for_model_selection": True,
        "test_labels_not_used_for_hyperparameter_selection": True,
        "test_labels_not_used_for_threshold_or_policy_selection": True,
        "test_labels_used_only_for_fixed_reporting": True,
        "test_split_requested": args.test_split,
        "executed_training": bool(executed_training),
    }


def main() -> int:
    args = parse_args()
    cfg = read_yaml(args.config)
    args.month = str(args.month).lower()
    args.region = str(args.region).upper()
    ensure_dir(args.model_output_root)
    errors: list[str] = []
    warnings: list[str] = []
    checks: list[dict[str, Any]] = []

    if not args.use_stage5c_views:
        errors.append("--use-stage5c-views is required.")
    if not args.no_test_label_selection:
        errors.append("--no-test-label-selection is required.")
    if args.execute_training and args.smoke_train:
        errors.append("Use either --execute-training or --smoke-train, not both.")

    train_view = selection_view = test_view = None
    try:
        train_view = resolve_view(args.parent_root, args.month, args.region, args.train_split)
        selection_view = resolve_view(args.parent_root, args.month, args.region, args.selection_split)
        test_view = resolve_view(args.parent_root, args.month, args.region, args.test_split)
        view_checks, view_errors = validate_views([train_view, selection_view, test_view])
        checks.extend(view_checks)
        errors.extend(view_errors)
    except Exception as exc:
        errors.append(str(exc))

    executed_training = bool((args.execute_training or args.smoke_train) and not errors)
    training_result: dict[str, Any] | None = None
    split_summaries: list[dict[str, Any]] = []
    if train_view is not None and selection_view is not None and test_view is not None:
        max_rows = args.max_rows_per_target_month
        if args.smoke_train and max_rows is None:
            max_rows = int(cfg["smoke_train"]["max_rows_per_target_month"])
        for view in [train_view, selection_view, test_view]:
            split_summaries.append(count_labels(view, max_rows, int(args.seed)))

    if executed_training and train_view is not None and selection_view is not None:
        training_result = train_model(args, cfg, train_view, selection_view)
    elif args.execute_training or args.smoke_train:
        errors.append("Training requested but validation failed.")

    audit = no_test_selection_audit(args, executed_training)
    if not audit["passed"]:
        errors.append("No-test-label-selection audit failed.")

    outputs = {
        "manifest": str(args.model_output_root / cfg["outputs"]["manifest"]),
        "no_test_selection_audit": str(args.model_output_root / cfg["outputs"]["no_test_selection_audit"]),
    }
    if args.write_metrics:
        outputs["metrics"] = str(args.model_output_root / cfg["outputs"]["metrics"])
    if training_result:
        outputs["checkpoint"] = str(training_result["checkpoint"])
        outputs["standardizer"] = str(training_result["standardizer"])

    manifest = {
        "stage": "stage6d_month_region_specialist",
        "created_at_utc": iso_now(),
        "ok": not errors,
        "mode": "execute-training" if args.execute_training else ("smoke-train" if args.smoke_train else "dry-run"),
        "month": args.month,
        "region": args.region,
        "architecture_family": args.architecture_family,
        "parent_root": str(args.parent_root),
        "model_output_root": str(args.model_output_root),
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "split_summaries": split_summaries,
        "training_result": training_result,
        "no_test_selection_audit": audit,
        "no_feature_rebuild": True,
        "no_policy_selection": True,
        "reproducibility": {
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
            "git_commit": git_commit(),
            "command": " ".join(sys.argv),
            "seed": int(args.seed),
        },
        "outputs": outputs,
    }
    if args.write_manifest:
        atomic_write_json(args.model_output_root / cfg["outputs"]["manifest"], manifest)
    atomic_write_json(args.model_output_root / cfg["outputs"]["no_test_selection_audit"], audit)
    if args.write_metrics:
        metrics_rows: list[dict[str, Any]]
        if training_result:
            metrics_rows = list(training_result["metrics"])
        else:
            metrics_rows = [
                {
                    "split": row["split"],
                    "rows": row["rows"],
                    "positives": row["positives"],
                    "positive_rate": row["positive_rate"],
                    "dry_run_only": True,
                }
                for row in split_summaries
            ]
        atomic_write_csv(pd.DataFrame(metrics_rows), args.model_output_root / cfg["outputs"]["metrics"])

    if args.print_summary:
        print("Stage 6D Month-Region Specialist")
        print("--------------------------------")
        print(f"Status: {'PASS' if not errors else 'FAIL'}")
        print(f"Mode: {manifest['mode']}")
        print(f"Month/region: {args.month}/{args.region}")
        print(f"Architecture family: {args.architecture_family}")
        print(f"Output root: {args.model_output_root}")
        print(f"Executed training: {executed_training}")
        for row in split_summaries:
            print(
                f"{row['split']}: rows={row['rows']} positives={row['positives']} "
                f"positive_rate={row['positive_rate']:.6f}"
            )
        if training_result:
            print(f"Checkpoint: {training_result['checkpoint']}")
        if errors:
            print("Errors:")
            for error in errors:
                print(f"  - {error}")

    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
