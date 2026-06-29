#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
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
YEARS = [2019, 2020, 2021, 2022]
REGION_IDS = {f"R{i}": i for i in range(1, 9)}
REGION_COLORS = {
    "R1": "#f8dc7d",
    "R2": "#a8d79a",
    "R3": "#c7a7df",
    "R4": "#f4ae76",
    "R5": "#f4b8ca",
    "R6": "#7fd3a3",
    "R7": "#82aee6",
    "R8": "#d8d8d8",
}
REGION_NAMES = {
    "R1": "Tasmania island specialist",
    "R2": "mainland persistent belt A",
    "R3": "mainland persistent belt B",
    "R4": "central/boom-bust inland",
    "R5": "east/northeast recurrent",
    "R6": "southeast intermittent",
    "R7": "rare coastal-interior",
    "R8": "background conservative",
}
OCEAN = "#7fc4d6"
LAND = "#efe6d2"
GROUND_TRUTH = "#ff2a1a"
ALERT = "#000000"


# User-requested final visual caps. R1-R6 use the latest selected wider crop
# source/fusion; R7 uses rescue-specialist scores; R8 has no trained model, so
# it uses a train-only historical-burn-frequency fallback.
REGION_POLICIES = {
    "R1": {"M": 60000, "K": 2500, "fusion": "crop50_prior50", "source": "wider_crop"},
    "R2": {"M": 60000, "K": 5000, "fusion": "crop_only", "source": "wider_crop"},
    "R3": {"M": 60000, "K": 4000, "fusion": "crop_only", "source": "wider_crop"},
    "R4": {"M": 60000, "K": 3000, "fusion": "crop_only", "source": "wider_crop"},
    "R5": {"M": 60000, "K": 2000, "fusion": "crop_only", "source": "wider_crop"},
    "R6": {"M": 60000, "K": 1000, "fusion": "crop_only", "source": "wider_crop"},
    "R7": {"K": 500, "fusion": "rescue_specialist_score", "source": "r7_rescue_specialist"},
    "R8": {"K": 500, "fusion": "train_2008_2018_fire_frequency", "source": "historical_frequency_fallback"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot September all-region custom-cap final visual review.")
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT)
    parser.add_argument(
        "--wider-run",
        type=Path,
        default=DEFAULT_PARENT / "sep_region_wider_crop_policy_audit" / "20260628_110329",
    )
    parser.add_argument(
        "--r7-prediction",
        type=Path,
        default=DEFAULT_PARENT
        / "r7_sep_rescue_specialist/20260628_094100/predictions/sep_v2/R7/"
        / "r7_sep_p48_rescue_specialist_v1__K20000__rescue2000__specialist_only_scores.npz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_PARENT / "models/sep/custom_cap_all_region_visual_review",
    )
    parser.add_argument("--years", nargs="+", type=int, default=YEARS)
    parser.add_argument("--r8-history-years", nargs="+", type=int, default=list(range(2008, 2019)))
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def hex_to_rgb01(color: str) -> tuple[float, float, float]:
    value = color.lstrip("#")
    return tuple(int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def split_for_year(year: int) -> str:
    if 2008 <= year <= 2018:
        return "train"
    if year in {2019, 2020}:
        return "calibration"
    if year in {2021, 2022}:
        return "test_reporting_only"
    raise ValueError(year)


def load_domain(parent: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    domain = np.asarray(np.load(parent / "masks/domain_mask_block4_uint8.npy", allow_pickle=False), dtype=np.uint8)
    region = np.asarray(
        np.load(
            parent / "models/sep/stage8h_operational_regions_v2/maps/region_id_sep_v2_operational_8_block4_uint8.npy",
            allow_pickle=False,
        ),
        dtype=np.uint8,
    )
    if domain.shape != region.shape:
        raise ValueError(f"domain {domain.shape} != region {region.shape}")
    return domain, region, np.flatnonzero(domain.reshape(-1) > 0)


def map_row_ids_to_flat(domain_flat_indices: np.ndarray, row_ids: np.ndarray) -> np.ndarray:
    row_ids = np.asarray(row_ids, dtype=np.int64)
    if row_ids.size and int(row_ids.max()) >= domain_flat_indices.size:
        raise ValueError(f"row_id max {int(row_ids.max())} outside domain row count {domain_flat_indices.size}")
    return domain_flat_indices[row_ids]


def load_region_year(parent: Path, region_name: str, year: int) -> tuple[np.ndarray, np.ndarray]:
    split = split_for_year(int(year))
    target_month = f"{int(year)}-09"
    view = resolve_view(parent, MONTH_VIEW, region_name, split)
    if target_month not in view.target_months:
        raise KeyError(f"{target_month} missing from {MONTH_VIEW}/{region_name}/{split}")
    _, _, label_path = feature_paths(view, target_month)
    y_all = np.load(label_path, mmap_mode="r", allow_pickle=False)
    row_ids = np.asarray(view.row_index, dtype=np.uint32)
    labels = np.asarray(y_all[row_ids.astype(np.int64, copy=False)], dtype=np.uint8)
    return row_ids, labels


def load_region_label_map(
    parent: Path,
    region_name: str,
    year: int,
    domain_flat_indices: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    row_ids, labels = load_region_year(parent, region_name, year)
    out = np.zeros(int(np.prod(shape)), dtype=np.uint8)
    out[map_row_ids_to_flat(domain_flat_indices, row_ids)] = labels
    return out.reshape(shape)


def load_all_ground_truth(parent: Path, years: list[int], domain_flat_indices: np.ndarray, shape: tuple[int, int]) -> dict[int, np.ndarray]:
    by_year: dict[int, np.ndarray] = {}
    for year in years:
        full = np.zeros(shape, dtype=np.uint8)
        for region_name in REGION_IDS:
            full |= load_region_label_map(parent, region_name, int(year), domain_flat_indices, shape)
        by_year[int(year)] = full
    return by_year


def fused_candidate_score(candidate: pd.DataFrame, fusion: str) -> pd.DataFrame:
    cand = candidate.sort_values(["crop_score", "cell_id"], ascending=[False, True]).reset_index(drop=True).copy()
    denom = max(cand.shape[0] - 1, 1)
    cand["crop_rank"] = 1.0 - (np.arange(cand.shape[0], dtype=np.float64) / float(denom))
    weights = {
        "prior_only": 0.0,
        "crop30_prior70": 0.3,
        "crop50_prior50": 0.5,
        "crop70_prior30": 0.7,
        "crop_only": 1.0,
    }
    if fusion not in weights:
        raise ValueError(fusion)
    weight = weights[fusion]
    cand["final_score"] = weight * cand["crop_rank"].to_numpy(np.float64) + (1.0 - weight) * cand["rank_score"].to_numpy(np.float64)
    return cand


def rank_percentile(scores: np.ndarray, row_ids: np.ndarray) -> np.ndarray:
    order = np.lexsort((np.asarray(row_ids, dtype=np.uint64), -np.asarray(scores, dtype=np.float64)))
    out = np.empty(order.shape[0], dtype=np.float32)
    denom = max(order.shape[0] - 1, 1)
    out[order] = 1.0 - (np.arange(order.shape[0], dtype=np.float32) / float(denom))
    return out


def add_region_policy_maps(
    *,
    wider_run: Path,
    years: list[int],
    domain_flat_indices: np.ndarray,
    score_maps: dict[int, np.ndarray],
    selected_maps: dict[int, np.ndarray],
    metric_rows: list[dict[str, Any]],
) -> None:
    for region_name, policy in REGION_POLICIES.items():
        if policy["source"] != "wider_crop":
            continue
        score_path = wider_run / region_name / f"M{int(policy['M'])}" / "candidate_scores.csv"
        if not score_path.exists():
            raise FileNotFoundError(score_path)
        data = pd.read_csv(score_path)
        for year in years:
            sub = data[data["year"].astype(int) == int(year)].copy()
            if sub.empty:
                continue
            cand = fused_candidate_score(sub, str(policy["fusion"]))
            selected = cand.sort_values(["final_score", "cell_id"], ascending=[False, True]).head(int(policy["K"]))
            cand_flat = map_row_ids_to_flat(domain_flat_indices, cand["cell_id"].to_numpy(np.uint32))
            sel_flat = map_row_ids_to_flat(domain_flat_indices, selected["cell_id"].to_numpy(np.uint32))
            score_maps[int(year)].reshape(-1)[cand_flat] = np.maximum(
                score_maps[int(year)].reshape(-1)[cand_flat],
                cand["final_score"].to_numpy(np.float32),
            )
            selected_maps[int(year)].reshape(-1)[sel_flat] = 1
            selected_ids = set(int(v) for v in selected["cell_id"].to_numpy(np.uint32))
            selected_bool = np.asarray([int(v) in selected_ids for v in sub["cell_id"].to_numpy(np.uint32)], dtype=bool)
            labels = sub["label"].to_numpy(np.uint8).astype(bool)
            positives = int(labels.sum())
            tp = int(np.count_nonzero(labels & selected_bool))
            alerts = int(selected_bool.sum())
            metric_rows.append(
                {
                    "region": region_name,
                    "year": int(year),
                    "source": policy["source"],
                    "policy": f"M{policy['M']}_K{policy['K']}_{policy['fusion']}",
                    "region_positive_pixels": positives,
                    "alerts": alerts,
                    "tp": tp,
                    "recall": tp / positives if positives else 0.0,
                    "precision": tp / alerts if alerts else 0.0,
                }
            )


def add_r7_policy_maps(
    *,
    r7_prediction: Path,
    years: list[int],
    domain_flat_indices: np.ndarray,
    score_maps: dict[int, np.ndarray],
    selected_maps: dict[int, np.ndarray],
    metric_rows: list[dict[str, Any]],
) -> None:
    policy = REGION_POLICIES["R7"]
    z = np.load(r7_prediction, allow_pickle=False)
    row_id = np.asarray(z["row_id"], dtype=np.uint32)
    target_idx = np.asarray(z["target_month_index"], dtype=np.uint16)
    label = np.asarray(z["label"], dtype=np.uint8)
    score = np.asarray(z["score"], dtype=np.float32)
    unique_idx = sorted(int(v) for v in np.unique(target_idx))
    index_to_year = {idx: int(year) for idx, year in zip(unique_idx, years)}
    for idx, year in index_to_year.items():
        mask = target_idx == idx
        rows = row_id[mask]
        scores_y = score[mask]
        labels_y = label[mask].astype(bool)
        finite_mask = scores_y > -999999.0
        if np.any(finite_mask):
            display_scores = np.zeros(scores_y.shape[0], dtype=np.float32)
            display_scores[finite_mask] = rank_percentile(scores_y[finite_mask], rows[finite_mask])
        else:
            display_scores = rank_percentile(scores_y, rows)
        order = np.lexsort((rows.astype(np.uint64), -scores_y.astype(np.float64)))
        selected_pos = order[: int(policy["K"])]
        flat = map_row_ids_to_flat(domain_flat_indices, rows)
        score_maps[int(year)].reshape(-1)[flat] = np.maximum(score_maps[int(year)].reshape(-1)[flat], display_scores)
        selected_maps[int(year)].reshape(-1)[flat[selected_pos]] = 1
        selected_bool = np.zeros(rows.shape[0], dtype=bool)
        selected_bool[selected_pos] = True
        tp = int(np.count_nonzero(labels_y & selected_bool))
        positives = int(np.count_nonzero(labels_y))
        alerts = int(np.count_nonzero(selected_bool))
        metric_rows.append(
            {
                "region": "R7",
                "year": int(year),
                "source": policy["source"],
                "policy": f"K{policy['K']}_{policy['fusion']}",
                "region_positive_pixels": positives,
                "alerts": alerts,
                "tp": tp,
                "recall": tp / positives if positives else 0.0,
                "precision": tp / alerts if alerts else 0.0,
            }
        )


def add_r8_historical_frequency_maps(
    *,
    parent: Path,
    years: list[int],
    history_years: list[int],
    domain_flat_indices: np.ndarray,
    score_maps: dict[int, np.ndarray],
    selected_maps: dict[int, np.ndarray],
    metric_rows: list[dict[str, Any]],
) -> None:
    policy = REGION_POLICIES["R8"]
    row_ids_ref: np.ndarray | None = None
    counts: np.ndarray | None = None
    for year in history_years:
        row_ids, labels = load_region_year(parent, "R8", int(year))
        if row_ids_ref is None:
            row_ids_ref = row_ids
            counts = np.zeros(row_ids.shape[0], dtype=np.float32)
        elif not np.array_equal(row_ids_ref, row_ids):
            raise ValueError("R8 row index differs across history years")
        assert counts is not None
        counts += labels.astype(np.float32)
    if row_ids_ref is None or counts is None:
        raise RuntimeError("No R8 history rows loaded")
    selected_order = np.lexsort((row_ids_ref.astype(np.uint64), -counts.astype(np.float64)))
    selected_order = selected_order[: int(policy["K"])]
    selected_rows = set(int(v) for v in row_ids_ref[selected_order])
    display_scores = np.zeros(row_ids_ref.shape[0], dtype=np.float32)
    display_scores[selected_order] = rank_percentile(counts[selected_order], row_ids_ref[selected_order])
    flat = map_row_ids_to_flat(domain_flat_indices, row_ids_ref)
    for year in years:
        row_ids, labels = load_region_year(parent, "R8", int(year))
        if not np.array_equal(row_ids_ref, row_ids):
            raise ValueError(f"R8 row index differs for {year}")
        score_maps[int(year)].reshape(-1)[flat] = np.maximum(score_maps[int(year)].reshape(-1)[flat], display_scores)
        selected_bool = np.asarray([int(v) in selected_rows for v in row_ids], dtype=bool)
        selected_maps[int(year)].reshape(-1)[flat[selected_bool]] = 1
        labels_bool = labels.astype(bool)
        tp = int(np.count_nonzero(labels_bool & selected_bool))
        positives = int(np.count_nonzero(labels_bool))
        alerts = int(np.count_nonzero(selected_bool))
        metric_rows.append(
            {
                "region": "R8",
                "year": int(year),
                "source": policy["source"],
                "policy": f"K{policy['K']}_{policy['fusion']}",
                "region_positive_pixels": positives,
                "alerts": alerts,
                "tp": tp,
                "recall": tp / positives if positives else 0.0,
                "precision": tp / alerts if alerts else 0.0,
            }
        )


def build_region_rgb(region: np.ndarray, domain: np.ndarray) -> np.ndarray:
    rgb = np.zeros(region.shape + (3,), dtype=np.float32)
    rgb[:, :] = hex_to_rgb01(OCEAN)
    rgb[domain > 0] = hex_to_rgb01(LAND)
    for region_name, region_id in REGION_IDS.items():
        rgb[(region == region_id) & (domain > 0)] = hex_to_rgb01(REGION_COLORS[region_name])
    return rgb


def add_sparse_overlay(ax: Any, values: np.ndarray, color: str) -> None:
    import matplotlib.colors as mcolors

    masked = np.ma.masked_where(values <= 0, values)
    cmap = mcolors.ListedColormap([color])
    cmap.set_bad((0, 0, 0, 0))
    ax.imshow(masked, cmap=cmap, interpolation="nearest", origin="upper", vmin=1, vmax=1)


def add_region_labels(ax: Any, region: np.ndarray, domain: np.ndarray) -> None:
    for region_name, region_id in REGION_IDS.items():
        mask = (region == region_id) & (domain > 0)
        if not np.any(mask):
            continue
        ys, xs = np.where(mask)
        ax.text(
            float(np.median(xs)),
            float(np.median(ys)),
            region_name,
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="#202020",
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "#777777", "alpha": 0.86},
        )


def render_plots(
    *,
    out_dir: Path,
    years: list[int],
    domain: np.ndarray,
    region: np.ndarray,
    truth_maps: dict[int, np.ndarray],
    score_maps: dict[int, np.ndarray],
    selected_maps: dict[int, np.ndarray],
    dpi: int,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    out_dir.mkdir(parents=True, exist_ok=True)
    display_domain = np.flipud(domain)
    display_region = np.flipud(region)
    region_rgb = build_region_rgb(display_region, display_domain)
    paths: list[Path] = []

    def draw_row(panels: np.ndarray, year: int) -> None:
        truth = np.flipud(truth_maps[year])
        score = np.flipud(score_maps[year])
        selected = np.flipud(selected_maps[year])
        masked_score = np.ma.masked_where((display_domain <= 0) | (score <= 0), score)

        panels[0].imshow(region_rgb, interpolation="nearest", origin="upper")
        add_sparse_overlay(panels[0], truth, GROUND_TRUTH)
        panels[0].set_title(f"Sep {year} Ground Truth | fires {int(truth.sum()):,}", fontsize=12, fontweight="bold")

        panels[1].imshow(np.where(display_domain[..., None] > 0, hex_to_rgb01(LAND), hex_to_rgb01(OCEAN)), interpolation="nearest", origin="upper")
        panels[1].imshow(masked_score, interpolation="nearest", origin="upper", cmap="plasma", vmin=0.0, vmax=1.0)
        panels[1].set_title("Final Rank Score", fontsize=12, fontweight="bold")

        panels[2].imshow(region_rgb, interpolation="nearest", origin="upper")
        add_sparse_overlay(panels[2], selected, ALERT)
        panels[2].set_title(f"Custom Alert Caps | alerts {int(selected.sum()):,}", fontsize=12, fontweight="bold")

        panels[3].imshow(region_rgb, interpolation="nearest", origin="upper")
        add_region_labels(panels[3], display_region, display_domain)
        panels[3].set_title("Sep V2 Region Mask", fontsize=12, fontweight="bold")

        for ax in panels:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor(OCEAN)
            for spine in ax.spines.values():
                spine.set_visible(False)

    legend_items = [
        *[Patch(facecolor=REGION_COLORS[r], edgecolor="none", label=f"{r} {REGION_NAMES[r]}") for r in REGION_IDS],
        Line2D([0], [0], marker="s", linestyle="none", color=GROUND_TRUTH, markersize=7, label="ground-truth fire"),
        Line2D([0], [0], marker="s", linestyle="none", color=ALERT, markersize=7, label="selected alert"),
    ]

    fig, axes = plt.subplots(len(years), 4, figsize=(22, 4.9 * len(years)), dpi=dpi)
    axes_2d = np.asarray(axes).reshape(len(years), 4)
    for i, year in enumerate(years):
        draw_row(axes_2d[i], int(year))
    fig.legend(handles=legend_items, loc="lower center", ncol=5, frameon=True, fontsize=9)
    fig.suptitle("September 2019-2022 Final Custom-Cap All-Region Visual Review", fontsize=20, fontweight="bold")
    fig.tight_layout(rect=[0, 0.055, 1, 0.975])
    contact = out_dir / "sep_2019_2022_custom_cap_all_region_visual_review_contact_sheet.png"
    fig.savefig(contact, bbox_inches="tight")
    plt.close(fig)
    paths.append(contact)

    for year in years:
        fig, panels = plt.subplots(1, 4, figsize=(22, 5.8), dpi=dpi)
        draw_row(np.asarray(panels), int(year))
        fig.legend(handles=legend_items, loc="lower center", ncol=5, frameon=True, fontsize=9)
        fig.suptitle(f"September {year} Final Custom-Cap All-Region Visual Review", fontsize=20, fontweight="bold")
        fig.tight_layout(rect=[0, 0.12, 1, 0.92])
        path = out_dir / f"sep_{year}_custom_cap_all_region_visual_review.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def main() -> int:
    args = parse_args()
    years = [int(y) for y in args.years]
    domain, region, domain_flat_indices = load_domain(args.parent_root)
    shape = tuple(int(v) for v in domain.shape)
    truth_maps = load_all_ground_truth(args.parent_root, years, domain_flat_indices, shape)
    score_maps = {year: np.zeros(shape, dtype=np.float32) for year in years}
    selected_maps = {year: np.zeros(shape, dtype=np.uint8) for year in years}
    metric_rows: list[dict[str, Any]] = []

    add_region_policy_maps(
        wider_run=args.wider_run,
        years=years,
        domain_flat_indices=domain_flat_indices,
        score_maps=score_maps,
        selected_maps=selected_maps,
        metric_rows=metric_rows,
    )
    add_r7_policy_maps(
        r7_prediction=args.r7_prediction,
        years=years,
        domain_flat_indices=domain_flat_indices,
        score_maps=score_maps,
        selected_maps=selected_maps,
        metric_rows=metric_rows,
    )
    add_r8_historical_frequency_maps(
        parent=args.parent_root,
        years=years,
        history_years=[int(y) for y in args.r8_history_years],
        domain_flat_indices=domain_flat_indices,
        score_maps=score_maps,
        selected_maps=selected_maps,
        metric_rows=metric_rows,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metric_rows).sort_values(["region", "year"])
    metrics.to_csv(args.out_dir / "sep_custom_cap_all_region_visual_metrics.csv", index=False)
    manifest = {
        "years": years,
        "wider_run": str(args.wider_run),
        "r7_prediction": str(args.r7_prediction),
        "region_policies": REGION_POLICIES,
        "r8_fallback_note": "R8 has no trained crop/policy score; selected top 500 by train-only 2008-2018 September burn frequency.",
        "score_panel_note": "Final rank score / rank fallback, not calibrated probability.",
        "total_alert_cap_per_year": int(sum(int(policy["K"]) for policy in REGION_POLICIES.values())),
    }
    (args.out_dir / "sep_custom_cap_all_region_visual_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    paths = render_plots(
        out_dir=args.out_dir / "plots",
        years=years,
        domain=domain,
        region=region,
        truth_maps=truth_maps,
        score_maps=score_maps,
        selected_maps=selected_maps,
        dpi=int(args.dpi),
    )
    print("Wrote:")
    for path in paths:
        print(path)
    print("Metrics:", args.out_dir / "sep_custom_cap_all_region_visual_metrics.csv")
    print("Manifest:", args.out_dir / "sep_custom_cap_all_region_visual_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
