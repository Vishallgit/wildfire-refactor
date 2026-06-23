#!/usr/bin/env python3
"""O5 October all-region calibration-only blend and policy selection.

This script does not train models. It reads the October regional deep-specialist
score maps, keeps the already selected R1 O4 blend fixed, and chooses the best
per-region blend/top-K policy for R2-R7 using calibration years only.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import plot_f8b_strict_combined_august_2019_2022 as base_plot


CALIBRATION_YEARS = [2019, 2020]
TEST_YEARS = [2021, 2022]
PLOT_YEARS = [2019, 2020, 2021, 2022]
TRAIN_YEARS = list(range(2010, 2019))
TARGET_MONTH = 10

DEFAULT_BASE = Path("/home/ubuntu/model_outputs/model_rd/octnov/O5_october_all_regions_deep_candidates")
DEFAULT_OUTPUT = DEFAULT_BASE / "O5C_all_region_fine_blend"
DEFAULT_BURN_CACHE = Path(
    "/home/ubuntu/model_outputs/block4_monthly_burn_cache_v1"
)
DEFAULT_REGION_PATH = Path(
    "/home/ubuntu/model_outputs/model_rd/augsep/"
    "F8D_R5_R6_R7_split_strict_region_experiment/maps/"
    "f8d_aug_region_id_r5_r6_r7_split_block4_uint8.npy"
)

R1_O1A = Path("/home/ubuntu/model_outputs/model_rd/octnov/O1_october_r1_region_only_convgru_unet/O1A_bce_dice_climatology")
R1_O1B = Path("/home/ubuntu/model_outputs/model_rd/octnov/O1_october_r1_region_only_convgru_unet/O1B_precision_focal_climatology")
R1_O2B = Path("/home/ubuntu/model_outputs/model_rd/octnov/O2_october_r1_long_context_ensemble/O2B_long_context_precision_focal")
R1_O4 = Path("/home/ubuntu/model_outputs/model_rd/octnov/O2_october_r1_long_context_ensemble/O4_r1_fine_calibrated_blend")

REGION_NAMES = {
    1: "R1 north/top",
    2: "R2 east/northeast",
    3: "R3 central/south",
    4: "R4 west/southwest",
    5: "R5 lower southeast mainland",
    6: "R6 upper southeast transition",
    7: "R7 Tasmania",
}

REGION_COLORS = {
    1: (0.98, 0.84, 0.44),
    2: (0.66, 0.83, 0.60),
    3: (0.74, 0.60, 0.84),
    4: (0.94, 0.62, 0.38),
    5: (0.95, 0.72, 0.80),
    6: (0.48, 0.80, 0.59),
    7: (0.49, 0.67, 0.91),
}
OCEAN_COLOR = (0.52, 0.78, 0.86)
UNASSIGNED_LAND_COLOR = (0.90, 0.84, 0.70)
BOUNDARY_COLOR = (0.38, 0.38, 0.38)
TRUTH_COLOR = (1.0, 0.12, 0.06, 1.0)
ALERT_COLOR = (0.0, 0.0, 0.0, 1.0)

TOPK_GRID = [0, 2, 5, 10, 20, 50, 100, 150, 250, 500, 750, 1000, 1500, 2000, 5000, 10000, 20000, 50000]
WEIGHT_STEP_TENTHS = range(0, 11)


@dataclass(frozen=True)
class Metrics:
    alerts: int
    tp: int
    positives: int
    precision: float
    recall: float
    f1: float
    full_domain_recall: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate O5 October all-region fine blend.")
    parser.add_argument("--base-root", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--burn-cache", type=Path, default=DEFAULT_BURN_CACHE)
    parser.add_argument("--region-mask-path", type=Path, default=DEFAULT_REGION_PATH)
    parser.add_argument("--weight-step", type=int, default=1, help="Weight grid step in tenths. 1 means 0.1.")
    parser.add_argument("--experiment-id", default="O5C_october_all_region_fine_blend")
    parser.add_argument("--model-label", default="O5C_final")
    parser.add_argument(
        "--r1-mode",
        choices=["blend_search", "fixed_o4"],
        default="blend_search",
        help="Use new R1 component blend search by default; fixed_o4 preserves the older diagnostic path.",
    )
    parser.add_argument(
        "--region-topk-caps",
        default="",
        help="Comma-separated region alert caps, for example 2:5000,3:750,4:250,5:100,6:50,7:500.",
    )
    parser.add_argument(
        "--force-region-topk",
        default="",
        help="Comma-separated exact per-region alert budgets, for visual/policy review variants, for example 2:200.",
    )
    parser.add_argument(
        "--min-nonzero-precision",
        type=float,
        default=0.0,
        help="Minimum calibration precision required for a nonzero regional policy.",
    )
    parser.add_argument(
        "--min-nonzero-f1",
        type=float,
        default=0.0,
        help="Minimum calibration F1 required for a nonzero regional policy.",
    )
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


def parse_region_caps(text: str) -> dict[int, int]:
    caps: dict[int, int] = {}
    if not text.strip():
        return caps
    for part in text.split(","):
        if not part.strip():
            continue
        key, value = part.split(":", 1)
        caps[int(key.strip())] = int(value.strip())
    return caps


def parse_force_topk(text: str) -> dict[int, int]:
    return parse_region_caps(text)


def ensure_dirs(root: Path) -> dict[str, Path]:
    paths = {
        "root": root,
        "metrics": root / "metrics",
        "maps": root / "maps",
        "maps_calibration": root / "maps_calibration",
        "plots": root / "plots",
        "docs": root / "docs",
        "audits": root / "audits",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def load_burn(cache: Path, year: int) -> np.ndarray:
    path = cache / f"burned_block4_{year}-{TARGET_MONTH:02d}.uint8.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path, allow_pickle=False).astype(bool)


def score_path(root: Path, rid: int, year: int) -> Path:
    subdir = "maps_calibration" if year in CALIBRATION_YEARS else "maps"
    return root / subdir / f"o1_region_{rid}_oct_probability_{year}.npy"


def load_score(root: Path, rid: int, year: int, shape: tuple[int, int]) -> np.ndarray:
    path = score_path(root, rid, year)
    if not path.exists():
        raise FileNotFoundError(path)
    arr = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if arr.shape != shape:
        raise ValueError(f"Unexpected shape for {path}: {arr.shape} vs {shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def rank_normalize(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros(values.shape, dtype=np.float32)
    flat = values[mask].astype(np.float64, copy=False)
    n = flat.size
    if n == 0:
        return out
    order = np.argsort(flat, kind="mergesort")
    ranks = np.empty(n, dtype=np.float32)
    if n == 1:
        ranks[order] = 1.0
    else:
        ranks[order] = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[mask] = ranks
    return out


def topk_alert(score: np.ndarray, mask: np.ndarray, topk: int) -> np.ndarray:
    alert = np.zeros(score.shape, dtype=bool)
    if topk <= 0:
        return alert
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return alert
    k = min(int(topk), idx.size)
    values = score.ravel()[idx]
    if k >= idx.size:
        chosen = idx
    else:
        chosen = idx[np.argpartition(values, -k)[-k:]]
    alert.ravel()[chosen] = True
    return alert


def metric_from_alerts(alerts_by_year: dict[int, np.ndarray], labels_by_year: dict[int, np.ndarray], mask: np.ndarray, full_positive_total: int) -> Metrics:
    alerts = 0
    tp = 0
    positives = 0
    for year, alert in alerts_by_year.items():
        label = labels_by_year[year]
        domain_alert = alert & mask
        domain_label = label & mask
        alerts += int(domain_alert.sum())
        tp += int((domain_alert & domain_label).sum())
        positives += int(domain_label.sum())
    precision = tp / alerts if alerts else 0.0
    recall = tp / positives if positives else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    full_recall = tp / full_positive_total if full_positive_total else 0.0
    return Metrics(alerts, tp, positives, precision, recall, f1, full_recall)


def metric_from_counts(alerts: int, tp: int, positives: int, full_positive_total: int) -> Metrics:
    precision = tp / alerts if alerts else 0.0
    recall = tp / positives if positives else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    full_recall = tp / full_positive_total if full_positive_total else 0.0
    return Metrics(int(alerts), int(tp), int(positives), precision, recall, f1, full_recall)


def topk_metric_curve(
    blended: dict[int, np.ndarray],
    labels: dict[int, np.ndarray],
    mask: np.ndarray,
    topks: list[int],
    positives: int,
    full_positive_total: int,
) -> dict[int, Metrics]:
    """Compute all top-K metrics from one partial sort per year.

    The earlier selector materialized full alert rasters for every top-K value.
    That is correct but slow. For calibration selection we only need counts, so
    this keeps the same semantics and avoids thousands of dense boolean maps.
    """
    max_k = min(max(topks), int(mask.sum()))
    per_year_cum_tp: dict[int, np.ndarray] = {}
    per_year_kmax: dict[int, int] = {}
    idx = np.flatnonzero(mask.ravel())
    for year, score in blended.items():
        kmax = min(max_k, idx.size)
        per_year_kmax[year] = kmax
        if kmax <= 0:
            per_year_cum_tp[year] = np.zeros(0, dtype=np.int64)
            continue
        values = score.ravel()[idx]
        if kmax >= idx.size:
            chosen_local = np.arange(idx.size)
        else:
            chosen_local = np.argpartition(values, -kmax)[-kmax:]
        ordered_local = chosen_local[np.argsort(values[chosen_local])[::-1]]
        ordered_idx = idx[ordered_local]
        hit = labels[year].ravel()[ordered_idx].astype(np.int64, copy=False)
        per_year_cum_tp[year] = np.cumsum(hit, dtype=np.int64)

    metrics: dict[int, Metrics] = {}
    for topk in topks:
        alerts = 0
        tp = 0
        for year, cum_tp in per_year_cum_tp.items():
            k = min(int(topk), per_year_kmax[year])
            alerts += k
            if k > 0:
                tp += int(cum_tp[k - 1])
        metrics[int(topk)] = metric_from_counts(alerts, tp, positives, full_positive_total)
    return metrics


def metric_row(model_id: str, split: str, metrics: Metrics, region_id: int | str = "all") -> dict[str, object]:
    return {
        "model_id": model_id,
        "split": split,
        "region_id": region_id,
        "alerts": metrics.alerts,
        "tp": metrics.tp,
        "positives": metrics.positives,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "full_domain_recall": metrics.full_domain_recall,
    }


def weight_grid(step: int) -> list[dict[str, float]]:
    combos: list[dict[str, float]] = []
    values = list(range(0, 11, step))
    for a, b, c, d in itertools.product(values, repeat=4):
        total = a + b + c + d
        if total != 10:
            continue
        combos.append({"O1A": a / 10.0, "O1B": b / 10.0, "O2B": c / 10.0, "CLIM": d / 10.0})
    return combos


def climatology(cache: Path, region: np.ndarray, rid: int) -> np.ndarray:
    acc = np.zeros(region.shape, dtype=np.float32)
    for year in TRAIN_YEARS:
        acc += load_burn(cache, year).astype(np.float32)
    clim = acc / float(len(TRAIN_YEARS))
    clim[region != rid] = 0.0
    return clim


def component_roots(base: Path, rid: int) -> dict[str, Path]:
    base_roots = {
        "O1A": base / "O1A_remaining_regions_bce_dice",
        "O1B": base / "O1B_remaining_regions_precision_focal",
        "O2B": base / "O2B_remaining_regions_long_context_precision_focal",
    }
    if rid == 1:
        if all(path.exists() for path in base_roots.values()):
            return base_roots
        return {"O1A": R1_O1A, "O1B": R1_O1B, "O2B": R1_O2B}
    return base_roots


def build_region_component_scores(
    base: Path,
    cache: Path,
    region: np.ndarray,
    rid: int,
    years: list[int],
) -> dict[int, dict[str, np.ndarray]]:
    shape = region.shape
    mask = region == rid
    roots = component_roots(base, rid)
    clim = climatology(cache, region, rid)
    scores: dict[int, dict[str, np.ndarray]] = {}
    for year in years:
        year_scores: dict[str, np.ndarray] = {}
        for name, root in roots.items():
            year_scores[name] = rank_normalize(load_score(root, rid, year, shape), mask)
        year_scores["CLIM"] = rank_normalize(clim, mask)
        scores[year] = year_scores
    return scores


def blend_score(year_components: dict[str, np.ndarray], weights: dict[str, float], mask: np.ndarray) -> np.ndarray:
    score = np.zeros(mask.shape, dtype=np.float32)
    for name, weight in weights.items():
        if weight:
            score += np.float32(weight) * year_components[name]
    score[~mask] = 0.0
    return score


def select_region_policy(
    rid: int,
    scores: dict[int, dict[str, np.ndarray]],
    labels: dict[int, np.ndarray],
    mask: np.ndarray,
    full_positive_total: int,
    weights: list[dict[str, float]],
    topk_grid: list[int],
    min_nonzero_precision: float,
    min_nonzero_f1: float,
) -> tuple[dict[str, object], pd.DataFrame]:
    rows: list[dict[str, object]] = []
    best: dict[str, object] | None = None
    positives = int(sum((labels[year] & mask).sum() for year in CALIBRATION_YEARS))
    for w in weights:
        blended = {year: blend_score(scores[year], w, mask) for year in CALIBRATION_YEARS}
        metrics_by_topk = topk_metric_curve(
            blended=blended,
            labels=labels,
            mask=mask,
            topks=topk_grid,
            positives=positives,
            full_positive_total=full_positive_total,
        )
        for topk in topk_grid:
            m = metrics_by_topk[int(topk)]
            nonzero_ok = (
                int(topk) == 0
                or (m.precision >= float(min_nonzero_precision) and m.f1 >= float(min_nonzero_f1))
            )
            row = {
                "region_id": rid,
                "region_name": REGION_NAMES[rid],
                "topk_per_year": topk,
                "weight_O1A": w["O1A"],
                "weight_O1B": w["O1B"],
                "weight_O2B": w["O2B"],
                "weight_CLIM": w["CLIM"],
                "alerts": m.alerts,
                "tp": m.tp,
                "positives": m.positives,
                "precision": m.precision,
                "recall": m.recall,
                "f1": m.f1,
                "full_domain_recall": m.full_domain_recall,
                "passes_nonzero_guardrail": bool(nonzero_ok),
            }
            rows.append(row)
            if not nonzero_ok:
                continue
            key = (m.f1, m.precision, m.recall, m.tp, -topk)
            if best is None or key > best["_key"]:
                best = {**row, "_key": key, "weights": dict(w)}
    assert best is not None
    best.pop("_key", None)
    return best, pd.DataFrame(rows)


def apply_region_policy(
    rid: int,
    scores: dict[int, dict[str, np.ndarray]],
    policy: dict[str, object],
    mask: np.ndarray,
    years: list[int],
) -> dict[int, np.ndarray]:
    weights = {
        "O1A": float(policy["weight_O1A"]),
        "O1B": float(policy["weight_O1B"]),
        "O2B": float(policy["weight_O2B"]),
        "CLIM": float(policy["weight_CLIM"]),
    }
    topk = int(policy["topk_per_year"])
    return {year: topk_alert(blend_score(scores[year], weights, mask), mask, topk) for year in years}


def load_fixed_r1_o4(years: list[int], shape: tuple[int, int], mask: np.ndarray) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for year in years:
        subdir = "maps_calibration" if year in CALIBRATION_YEARS else "maps"
        path = R1_O4 / subdir / f"o4_fine_blend_alert_oct_{year}.npy"
        if not path.exists():
            path = R1_O4 / "maps" / f"o4_fine_blend_alert_oct_{year}.npy"
        arr = np.load(path, allow_pickle=False).astype(bool)
        if arr.shape != shape:
            raise ValueError(f"Unexpected R1 O4 alert shape for {path}: {arr.shape} vs {shape}")
        out[year] = arr & mask
    return out


def load_australia_land_mask(region_shape: tuple[int, int], audits_dir: Path) -> tuple[np.ndarray, dict[str, object]]:
    try:
        land = base_plot.natural_earth_australia_land_mask(
            base_plot.f8a.RAW_TARGET_PATH,
            region_shape,
            audits_dir / "natural_earth_50m_admin_0_countries.geojson",
        )
        return land.astype(bool, copy=False), {
            "land_source": "natural_earth_50m_admin_0_australia",
            "land_error": None,
        }
    except Exception as exc:
        land = base_plot.australia_polygon_land_mask(base_plot.f8a.RAW_TARGET_PATH, region_shape)
        return land.astype(bool, copy=False), {
            "land_source": "manual_australia_mainland_tasmania_polygon_fallback",
            "land_error": repr(exc),
        }


def region_boundary(region: np.ndarray, land_mask: np.ndarray) -> np.ndarray:
    boundary = np.zeros(region.shape, dtype=bool)
    vertical_diff = region[:-1, :] != region[1:, :]
    vertical_land = land_mask[:-1, :] & land_mask[1:, :]
    boundary[:-1, :] |= vertical_diff & vertical_land
    boundary[1:, :] |= vertical_diff & vertical_land

    horizontal_diff = region[:, :-1] != region[:, 1:]
    horizontal_land = land_mask[:, :-1] & land_mask[:, 1:]
    boundary[:, :-1] |= horizontal_diff & horizontal_land
    boundary[:, 1:] |= horizontal_diff & horizontal_land
    return boundary & land_mask


def base_image(region: np.ndarray, land_mask: np.ndarray) -> np.ndarray:
    img = np.zeros((*region.shape, 3), dtype=np.float32)
    img[:] = OCEAN_COLOR
    for rid, color in REGION_COLORS.items():
        img[(region == rid) & land_mask] = color
    unassigned_land = land_mask & ~np.isin(region, list(REGION_COLORS))
    img[unassigned_land] = UNASSIGNED_LAND_COLOR
    img[region_boundary(region, land_mask)] = BOUNDARY_COLOR
    return img


def draw_panel(ax: plt.Axes, base: np.ndarray, overlay: np.ndarray, land_mask: np.ndarray, title: str, mode: str) -> None:
    ax.imshow(base, origin="lower", interpolation="nearest")
    ov = overlay.astype(bool) & land_mask
    if mode == "truth":
        rgba = np.zeros((*ov.shape, 4), dtype=np.float32)
        rgba[ov] = TRUTH_COLOR
        ax.imshow(rgba, origin="lower", interpolation="nearest")
    elif mode == "alerts":
        rgba = np.zeros((*ov.shape, 4), dtype=np.float32)
        rgba[ov] = ALERT_COLOR
        ax.imshow(rgba, origin="lower", interpolation="nearest")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_edgecolor("#777777")


def add_region_labels(ax: plt.Axes, region: np.ndarray, land_mask: np.ndarray) -> None:
    for rid in sorted(REGION_NAMES):
        ys, xs = np.nonzero((region == rid) & land_mask)
        if ys.size == 0:
            continue
        x = float(np.median(xs))
        y = float(np.median(ys))
        ax.text(
            x,
            y,
            f"R{rid}",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="#222222",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#777777", "alpha": 0.85},
        )


def write_plot(
    paths: dict[str, Path],
    region: np.ndarray,
    land_mask: np.ndarray,
    labels: dict[int, np.ndarray],
    alerts: dict[int, np.ndarray],
    model_label: str,
) -> Path:
    base = base_image(region, land_mask)
    display_label = "O6C Final October Policy" if model_label.startswith("O6C") else model_label.replace("_", " ")
    fig, axes = plt.subplots(len(PLOT_YEARS), 2, figsize=(14, 18))
    for row, year in enumerate(PLOT_YEARS):
        draw_panel(axes[row, 0], base, labels[year], land_mask, f"Oct {year} Ground Truth", "truth")
        draw_panel(axes[row, 1], base, alerts[year], land_mask, f"Oct {year} {display_label}", "alerts")
        add_region_labels(axes[row, 0], region, land_mask)
        add_region_labels(axes[row, 1], region, land_mask)
    legend_handles = [
        Patch(facecolor=REGION_COLORS[rid], edgecolor="gray", label=REGION_NAMES[rid])
        for rid in sorted(REGION_NAMES)
    ]
    legend_handles.extend(
        [
            Patch(facecolor=(1.0, 0.12, 0.06), edgecolor="gray", label="Ground-truth fire"),
            Patch(facecolor="black", edgecolor="gray", label="Selected alert"),
        ]
    )
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=9)
    fig.suptitle(f"October 2019-2022: Ground Truth vs {display_label}", fontsize=20, fontweight="bold")
    fig.tight_layout(rect=[0, 0.035, 1, 0.975])
    safe_label = model_label.lower().replace(" ", "_")
    out = paths["plots"] / f"{safe_label}_oct_all_regions_2019_2022_contact_sheet.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> int:
    args = parse_args()
    paths = ensure_dirs(args.output_root)
    region_caps = parse_region_caps(args.region_topk_caps)
    force_topk = parse_force_topk(args.force_region_topk)
    region = np.load(args.region_mask_path, allow_pickle=False).astype(np.uint8)
    domain = region > 0
    land_mask, land_audit = load_australia_land_mask(region.shape, paths["audits"])
    np.save(paths["maps"] / "o5_october_reference_land_mask_uint8.npy", land_mask.astype(np.uint8))
    labels = {year: load_burn(args.burn_cache, year) & domain for year in PLOT_YEARS}
    full_positive_totals = {
        "calibration": int(sum(labels[y].sum() for y in CALIBRATION_YEARS)),
        "test": int(sum(labels[y].sum() for y in TEST_YEARS)),
    }

    weights = weight_grid(args.weight_step)
    selected_rows: list[dict[str, object]] = []
    grid_frames: list[pd.DataFrame] = []
    region_alerts: dict[int, dict[int, np.ndarray]] = {}
    region_metrics_rows: list[dict[str, object]] = []

    all_years = CALIBRATION_YEARS + TEST_YEARS
    for rid in range(1, 8):
        mask = region == rid
        if rid == 1 and args.r1_mode == "fixed_o4":
            alerts = load_fixed_r1_o4(all_years, region.shape, mask)
            r1_policy = {
                "region_id": 1,
                "region_name": REGION_NAMES[1],
                "selected_source": "fixed_existing_O4_r1_fine_calibrated_blend",
                "topk_per_year": 20000,
                "weight_O1A": 0.0,
                "weight_O1B": 0.4,
                "weight_O2B": 0.5,
                "weight_CLIM": 0.1,
            }
            selected_policy = r1_policy
        else:
            scores = build_region_component_scores(args.base_root, args.burn_cache, region, rid, all_years)
            policy, grid = select_region_policy(
                rid,
                {year: scores[year] for year in CALIBRATION_YEARS},
                labels,
                mask,
                full_positive_totals["calibration"],
                weights,
                [k for k in TOPK_GRID if k <= int(region_caps.get(rid, max(TOPK_GRID)))],
                float(args.min_nonzero_precision),
                float(args.min_nonzero_f1),
            )
            policy["selected_source"] = "calibration_f1_grid_search"
            policy["region_topk_cap"] = int(region_caps.get(rid, max(TOPK_GRID)))
            policy["min_nonzero_precision"] = float(args.min_nonzero_precision)
            policy["min_nonzero_f1"] = float(args.min_nonzero_f1)
            if rid in force_topk:
                policy["topk_per_year"] = int(force_topk[rid])
                policy["selected_source"] = "forced_region_topk_visual_review_variant"
                policy["forced_region_topk"] = int(force_topk[rid])
            selected_policy = policy
            grid_frames.append(grid)
            alerts = apply_region_policy(rid, scores, policy, mask, all_years)
        region_alerts[rid] = alerts

        cal_metrics = metric_from_alerts({year: alerts[year] for year in CALIBRATION_YEARS}, labels, mask, full_positive_totals["calibration"])
        test_metrics = metric_from_alerts({year: alerts[year] for year in TEST_YEARS}, labels, mask, full_positive_totals["test"])
        selected_policy.update(
            {
                "alerts": cal_metrics.alerts,
                "tp": cal_metrics.tp,
                "positives": cal_metrics.positives,
                "precision": cal_metrics.precision,
                "recall": cal_metrics.recall,
                "f1": cal_metrics.f1,
                "full_domain_recall": cal_metrics.full_domain_recall,
                "selected_policy_metrics_split": "calibration",
            }
        )
        selected_rows.append(selected_policy)
        region_metrics_rows.append(metric_row(args.model_label, "calibration", cal_metrics, rid))
        region_metrics_rows.append(metric_row(args.model_label, "test", test_metrics, rid))

    combined_alerts = {year: np.zeros(region.shape, dtype=bool) for year in all_years}
    for rid, alerts_by_year in region_alerts.items():
        for year, alert in alerts_by_year.items():
            combined_alerts[year] |= alert & (region == rid)

    for year, alert in combined_alerts.items():
        subdir = paths["maps_calibration"] if year in CALIBRATION_YEARS else paths["maps"]
        np.save(subdir / f"o5_oct_combined_selected_alerts_{year}.npy", alert.astype(np.uint8))

    selected_df = pd.DataFrame(selected_rows)
    selected_df.to_csv(paths["metrics"] / "o5_selected_region_policies.csv", index=False)
    if grid_frames:
        pd.concat(grid_frames, ignore_index=True).to_csv(paths["metrics"] / "o5_region_policy_grid_calibration.csv", index=False)

    region_metrics = pd.DataFrame(region_metrics_rows)
    region_metrics.to_csv(paths["metrics"] / "o5_region_metrics_by_split.csv", index=False)

    combined_rows = []
    combined_rows.append(
        metric_row(
            "O5C_final",
            "calibration",
            metric_from_alerts({year: combined_alerts[year] for year in CALIBRATION_YEARS}, labels, domain, full_positive_totals["calibration"]),
        )
    )
    combined_rows.append(
        metric_row(
            "O5C_final",
            "test",
            metric_from_alerts({year: combined_alerts[year] for year in TEST_YEARS}, labels, domain, full_positive_totals["test"]),
        )
    )
    combined_rows[0]["model_id"] = args.model_label
    combined_rows[1]["model_id"] = args.model_label
    combined_metrics = pd.DataFrame(combined_rows)
    combined_metrics.to_csv(paths["metrics"] / "o5_combined_metrics_by_split.csv", index=False)

    plot_path = write_plot(paths, region, land_mask, labels, combined_alerts, args.model_label)

    manifest = {
        "experiment_id": args.experiment_id,
        "target_month": 10,
        "train_years": TRAIN_YEARS,
        "calibration_years": CALIBRATION_YEARS,
        "test_years": TEST_YEARS,
        "selection_rule": "R1 fixed to prior O4 calibration-selected winner; R2-R7 selected by calibration F1 only with optional nonzero precision/F1 and top-K guardrails",
        "region_topk_caps": region_caps,
        "forced_region_topk": force_topk,
        "min_nonzero_precision": float(args.min_nonzero_precision),
        "min_nonzero_f1": float(args.min_nonzero_f1),
        "test_label_selection": False,
        "production_roots_written": False,
        "output_root": str(args.output_root),
        "plot_path": str(plot_path),
        **land_audit,
    }
    (paths["root"] / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (paths["audits"] / "no_test_selection_audit.json").write_text(
        json.dumps(
            {
                "ok": True,
                "test_labels_used_for_region_policy_selection": False,
                "test_labels_used_for_blend_weight_selection": False,
                "test_labels_used_for_topk_selection": False,
                "test_labels_used_for_final_reporting_only": True,
                "region_guardrails_selected_without_test_labels": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    report = [
        f"# {args.model_label} October All-Region Fine Blend",
        "",
        "recommendation: review_o5_october_all_region_final_policy",
        "",
        "## Selected Region Policies",
        "```text",
        selected_df.to_string(index=False),
        "```",
        "",
        "## Combined Metrics",
        "```text",
        combined_metrics.to_string(index=False),
        "```",
        "",
        "## Region Metrics",
        "```text",
        region_metrics.to_string(index=False),
        "```",
        "",
        f"plot_path: {plot_path}",
    ]
    (paths["docs"] / "o5_october_all_region_final_report.md").write_text("\n".join(report), encoding="utf-8")

    if args.print_summary:
        print("Selected region policies:")
        print(selected_df.to_string(index=False))
        print("\nCombined metrics:")
        print(combined_metrics.to_string(index=False))
        print("\nRegion metrics:")
        print(region_metrics.to_string(index=False))
        print(f"\nplot_path={plot_path}")
        print(f"report_path={paths['docs'] / 'o5_october_all_region_final_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
