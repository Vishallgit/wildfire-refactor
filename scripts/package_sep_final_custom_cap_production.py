#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT))

from train_month_region_specialist import feature_paths, resolve_view  # noqa: E402


DEFAULT_PARENT = Path("/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2")
MONTH_VIEW = "sep_v2"
POLICY_ID = "SEP_FINAL_CUSTOM_CAP_ALL_REGION_V1"
REGION_POLICIES: dict[str, dict[str, Any]] = {
    "R1": {
        "alert_cap": 2500,
        "model_family": "p48_region_crop_pairrank",
        "candidate_source": "stage7v2_region_prior",
        "candidate_m": 60000,
        "fusion": "crop50_prior50",
    },
    "R2": {
        "alert_cap": 5000,
        "model_family": "p48_region_crop_pairrank",
        "candidate_source": "stage7v2_region_prior",
        "candidate_m": 60000,
        "fusion": "crop_only",
    },
    "R3": {
        "alert_cap": 4000,
        "model_family": "p48_region_crop_pairrank",
        "candidate_source": "stage7v2_region_prior",
        "candidate_m": 60000,
        "fusion": "crop_only",
    },
    "R4": {
        "alert_cap": 3000,
        "model_family": "p48_region_crop_pairrank",
        "candidate_source": "stage7v2_region_prior",
        "candidate_m": 60000,
        "fusion": "crop_only",
    },
    "R5": {
        "alert_cap": 2000,
        "model_family": "p48_region_crop_pairrank",
        "candidate_source": "stage7v2_region_prior",
        "candidate_m": 60000,
        "fusion": "crop_only",
    },
    "R6": {
        "alert_cap": 1000,
        "model_family": "p48_region_crop_pairrank",
        "candidate_source": "stage7v2_region_prior",
        "candidate_m": 60000,
        "fusion": "crop_only",
    },
    "R7": {
        "alert_cap": 500,
        "model_family": "p48_rescue_specialist",
        "core_source": "baseline_listwise_rankavg_m20000",
        "high_rescue_source": "r7_sep_strong_gbdt_binary_hardmix_v2_cap5000_hw0p5_m60000",
        "frozen_policy_source": "r7_sep_p48_rescue_specialist_v1__K20000__rescue2000__specialist_only",
        "final_rank_source": "saved_rescue_specialist_score",
    },
    "R8": {
        "alert_cap": 500,
        "model_family": "train_history_frequency_fallback",
        "history_years": list(range(2008, 2019)),
        "selection_rule": "top cells by 2008-2018 September burn frequency, deterministic row_id tie break",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package the frozen September custom-cap all-region production bundle.")
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument(
        "--region-crop-run",
        type=Path,
        default=DEFAULT_PARENT / "sep_region_crop_reranker_specialists" / "20260628_025153",
    )
    parser.add_argument(
        "--r7-rescue-run",
        type=Path,
        default=DEFAULT_PARENT / "r7_sep_rescue_specialist" / "20260628_094100",
    )
    parser.add_argument(
        "--r7-core-crop-run",
        type=Path,
        default=DEFAULT_PARENT / "r7_sep_crop_reranker_fast_full" / "20260627_235515",
    )
    parser.add_argument(
        "--strong-tabular-run",
        type=Path,
        default=DEFAULT_PARENT / "r7_sep_strong_tabular_rankers" / "20260627_101722",
    )
    parser.add_argument(
        "--visual-review-dir",
        type=Path,
        default=DEFAULT_PARENT / "models" / "sep" / "custom_cap_all_region_visual_review",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_PARENT / "models" / "sep" / "production_final_custom_cap_v1",
    )
    parser.add_argument("--r8-history-years", nargs="+", type=int, default=list(range(2008, 2019)))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_artifact(src: Path, dst: Path, rows: list[dict[str, Any]], role: str, dry_run: bool = False) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    rows.append(
        {
            "role": role,
            "source_path": str(src),
            "bundle_path": str(dst),
            "bytes": int(src.stat().st_size),
            "sha256": sha256_file(src),
        }
    )


def split_for_year(year: int) -> str:
    if 2008 <= int(year) <= 2018:
        return "train"
    if 2019 <= int(year) <= 2020:
        return "calibration"
    if 2021 <= int(year) <= 2022:
        return "test_reporting_only"
    raise ValueError(year)


def load_region_year(parent: Path, region: str, year: int) -> tuple[np.ndarray, np.ndarray]:
    view = resolve_view(parent, MONTH_VIEW, region, split_for_year(year))
    target_month = f"{int(year)}-09"
    if target_month not in view.target_months:
        raise KeyError(f"{target_month} missing from {view.manifest_path}")
    _, _, label_path = feature_paths(view, target_month)
    y_all = np.load(label_path, mmap_mode="r", allow_pickle=False)
    row_ids = np.asarray(view.row_index, dtype=np.uint32)
    labels = np.asarray(y_all[row_ids.astype(np.int64, copy=False)], dtype=np.uint8)
    return row_ids, labels


def write_r8_fallback(parent: Path, out_dir: Path, years: list[int]) -> dict[str, Any]:
    row_ids_ref: np.ndarray | None = None
    counts: np.ndarray | None = None
    for year in years:
        row_ids, labels = load_region_year(parent, "R8", int(year))
        if row_ids_ref is None:
            row_ids_ref = row_ids
            counts = np.zeros(row_ids.shape[0], dtype=np.uint16)
        elif not np.array_equal(row_ids_ref, row_ids):
            raise ValueError(f"R8 row index differs for history year {year}")
        assert counts is not None
        counts += labels.astype(np.uint16)
    if row_ids_ref is None or counts is None:
        raise RuntimeError("No R8 train years loaded")
    order = np.lexsort((row_ids_ref.astype(np.uint64), -counts.astype(np.float64)))
    top = order[: int(REGION_POLICIES["R8"]["alert_cap"])]
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "r8_train_2008_2018_top500_fire_frequency_rows.csv"
    npz_path = out_dir / "r8_train_2008_2018_top500_fire_frequency_rows.npz"
    table = pd.DataFrame(
        {
            "rank": np.arange(1, top.shape[0] + 1, dtype=np.int32),
            "row_id": row_ids_ref[top].astype(np.uint32),
            "train_fire_count_2008_2018": counts[top].astype(np.uint16),
        }
    )
    table.to_csv(csv_path, index=False)
    np.savez_compressed(
        npz_path,
        rank=table["rank"].to_numpy(np.int32),
        row_id=table["row_id"].to_numpy(np.uint32),
        train_fire_count_2008_2018=table["train_fire_count_2008_2018"].to_numpy(np.uint16),
    )
    return {
        "csv": str(csv_path),
        "npz": str(npz_path),
        "rows": int(table.shape[0]),
        "max_train_fire_count": int(table["train_fire_count_2008_2018"].max()) if not table.empty else 0,
        "history_years": [int(y) for y in years],
    }


def read_checkpoint_manifest(path: Path) -> dict[str, Any]:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Empty checkpoint manifest: {path}")
    return df.iloc[0].to_dict()


def write_artifact_inventory(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["role", "source_path", "bundle_path", "bytes", "sha256"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in cols})


def main() -> int:
    args = parse_args()
    out = args.out_dir
    artifacts: list[dict[str, Any]] = []
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)

    region_artifacts: dict[str, dict[str, Any]] = {}
    for region in [f"R{i}" for i in range(1, 7)]:
        region_dir = args.region_crop_run / region
        manifest_path = region_dir / "checkpoint_manifest.csv"
        manifest = read_checkpoint_manifest(manifest_path)
        ckpt_src = Path(str(manifest["final_checkpoint_path"]))
        stats_src = region_dir / "normalization_stats.npz"
        copy_artifact(ckpt_src, out / "artifacts" / region / "checkpoint.pt", artifacts, f"{region}_crop_checkpoint", args.dry_run)
        copy_artifact(stats_src, out / "artifacts" / region / "normalization_stats.npz", artifacts, f"{region}_normalization_stats", args.dry_run)
        copy_artifact(manifest_path, out / "artifacts" / region / "checkpoint_manifest.csv", artifacts, f"{region}_checkpoint_manifest", args.dry_run)
        region_artifacts[region] = {
            **REGION_POLICIES[region],
            "checkpoint": f"artifacts/{region}/checkpoint.pt",
            "normalization_stats": f"artifacts/{region}/normalization_stats.npz",
            "checkpoint_manifest": f"artifacts/{region}/checkpoint_manifest.csv",
            "selected_epoch": int(manifest["selected_epoch"]),
            "parameters": int(manifest["parameters"]),
        }

    r7_manifest = pd.read_csv(args.r7_rescue_run / "model_checkpoint_manifest.csv").iloc[0].to_dict()
    copy_artifact(Path(str(r7_manifest["final_checkpoint"])), out / "artifacts" / "R7" / "rescue_specialist_checkpoint.pt", artifacts, "R7_rescue_specialist_checkpoint", args.dry_run)
    copy_artifact(args.r7_rescue_run / "model_checkpoint_manifest.csv", out / "artifacts" / "R7" / "model_checkpoint_manifest.csv", artifacts, "R7_rescue_checkpoint_manifest", args.dry_run)
    copy_artifact(args.r7_rescue_run / "train_config.json", out / "artifacts" / "R7" / "rescue_train_config.json", artifacts, "R7_rescue_train_config", args.dry_run)
    copy_artifact(args.r7_core_crop_run / "checkpoints" / "r7_crop48_bce_pairrank_v1_final.pt", out / "artifacts" / "R7" / "core_crop_checkpoint.pt", artifacts, "R7_core_crop_checkpoint", args.dry_run)
    copy_artifact(args.r7_core_crop_run / "normalization_stats.npz", out / "artifacts" / "R7" / "normalization_stats.npz", artifacts, "R7_normalization_stats", args.dry_run)
    copy_artifact(args.strong_tabular_run / "models" / "r7_sep_strong_gbdt_binary_hardmix_v2_cap5000_hw0p5.joblib", out / "artifacts" / "R7" / "high_lgbm_rescue_source.joblib", artifacts, "R7_high_lgbm_rescue_source", args.dry_run)
    region_artifacts["R7"] = {
        **REGION_POLICIES["R7"],
        "rescue_specialist_checkpoint": "artifacts/R7/rescue_specialist_checkpoint.pt",
        "core_crop_checkpoint": "artifacts/R7/core_crop_checkpoint.pt",
        "normalization_stats": "artifacts/R7/normalization_stats.npz",
        "high_lgbm_rescue_source": "artifacts/R7/high_lgbm_rescue_source.joblib",
        "selected_epoch": int(r7_manifest["selected_epoch"]),
    }

    r8_info = write_r8_fallback(args.parent_root, out / "fallback", [int(y) for y in args.r8_history_years])
    region_artifacts["R8"] = {**REGION_POLICIES["R8"], "fallback_rows_csv": "fallback/r8_train_2008_2018_top500_fire_frequency_rows.csv", "fallback_rows_npz": "fallback/r8_train_2008_2018_top500_fire_frequency_rows.npz"}

    if args.visual_review_dir.exists():
        for rel in [
            Path("sep_custom_cap_all_region_visual_manifest.json"),
            Path("sep_custom_cap_all_region_visual_metrics.csv"),
            Path("plots/sep_2019_2022_custom_cap_all_region_visual_review_contact_sheet.png"),
        ]:
            src = args.visual_review_dir / rel
            if src.exists():
                copy_artifact(src, out / "evidence" / rel, artifacts, f"visual_evidence_{rel.name}", args.dry_run)

    policy = {
        "policy_id": POLICY_ID,
        "month_view": MONTH_VIEW,
        "created_at_utc": iso_now(),
        "no_training_required": True,
        "production_inference_contract": {
            "feature_stage": "Build/rebuild canonical Sep V2 features first.",
            "score_stage": "Score using saved artifacts in this bundle and fixed region policies.",
            "selection_stage": "Apply per-region alert caps, then union all selected cells.",
            "total_alert_cap_per_year": int(sum(int(p["alert_cap"]) for p in REGION_POLICIES.values())),
            "test_labels_used_for_policy_choice": False,
        },
        "region_policies": region_artifacts,
        "r8_fallback": r8_info,
        "large_experiment_outputs_required": False,
        "large_experiment_outputs_to_ignore": [
            str(args.region_crop_run),
            str(args.r7_rescue_run),
            str(args.r7_core_crop_run),
            str(args.visual_review_dir),
        ],
    }
    write_json(out / "policy" / "sep_final_custom_cap_policy.json", policy)
    write_json(
        out / "production_manifest.json",
        {
            "policy_id": POLICY_ID,
            "created_at_utc": policy["created_at_utc"],
            "bundle_root": str(out),
            "parent_root": str(args.parent_root),
            "artifact_count": len(artifacts),
            "artifact_bytes": int(sum(int(row["bytes"]) for row in artifacts)),
            "notes": [
                "This bundle contains only frozen deployable artifacts and evidence.",
                "Training sample indices, candidate-score CSVs, and exploratory run folders are not required for production inference.",
                "Historical experiment folders were not deleted by this packager; the production runner should use this bundle only.",
            ],
        },
    )
    write_artifact_inventory(out / "artifact_inventory.csv", artifacts)
    readme = f"""# {POLICY_ID}

Frozen September custom-cap all-region production bundle.

This bundle is intentionally small. It contains saved model weights,
normalization stats, the fixed per-region policy/caps, R8 train-only fallback
rows, and visual-review evidence. It does not require model training.

Production contract:

1. Rebuild Sep V2 features for the target prediction year.
2. Score with the saved artifacts in this bundle.
3. Apply the fixed caps in `policy/sep_final_custom_cap_policy.json`.
4. Do not use labels or run model fitting during prediction.

Total alert cap per year: {policy['production_inference_contract']['total_alert_cap_per_year']:,}.
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    print(f"Packaged {POLICY_ID} at {out}")
    print(f"Artifacts: {len(artifacts)} files, {sum(int(row['bytes']) for row in artifacts) / (1024 * 1024):.1f} MiB")
    print(f"Policy: {out / 'policy' / 'sep_final_custom_cap_policy.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
