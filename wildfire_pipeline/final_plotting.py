from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.domain_mask import load_domain_mask_block4
from wildfire_pipeline.io_utils import ensure_dir
from wildfire_pipeline.path_resolver import resolve_output_root, resolve_pair_paths


PANEL_TITLES = ["Ground Truth", "Raw Probability", "Model Prediction"]


def safe_text_for_pillow(text: str) -> str:
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u00d7": "x",
        "\u00a0": " ",
        "\u00c3\u0097": "x",
    }
    out = str(text)
    for bad, good in replacements.items():
        out = out.replace(bad, good)
    return out.encode("ascii", errors="replace").decode("ascii")


def load_unicode_font_or_default(size: int = 18):
    from PIL import ImageFont

    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]:
        try:
            if Path(path).exists():
                return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _plot_year_title(config: PipelineConfig, month_id: str | int, season_year: int) -> tuple[str, int]:
    month = config.get_month_spec(month_id)
    calendar_year = int(season_year) + int(month.target_calendar_year_offset_from_season_year)
    return f"{month.month_name} {calendar_year}", calendar_year


def per_year_plot_path(config: PipelineConfig | None, pair_id: str, month_id: str | int, season_year: int) -> Path:
    cfg = config or load_pipeline_config()
    month = cfg.get_month_spec(month_id)
    _, calendar_year = _plot_year_title(cfg, month.month_id, int(season_year))
    return (
        resolve_pair_paths(pair_id, cfg)["final_output_root"]
        / "per_year"
        / f"{month.month_id}_{calendar_year}_ground_truth_raw_probability_model_prediction.png"
    )


def contact_sheet_paths(
    config: PipelineConfig | None,
    pair_id: str,
    plot_years: list[int] | tuple[int, ...],
    focus_years: list[int] | tuple[int, ...],
) -> dict[str, Path]:
    cfg = config or load_pipeline_config()
    root = resolve_pair_paths(pair_id, cfg)["final_output_root"] / "contact_sheets"
    pair = cfg.get_pair_spec(pair_id)
    all_start, all_end = min(plot_years), max(plot_years)
    focus_start, focus_end = min(focus_years), max(focus_years)
    paths: dict[str, Path] = {}
    for month_id in pair.months:
        paths[f"{month_id}_all"] = root / f"final_{month_id}_ground_truth_raw_probability_model_prediction_{all_start}_{all_end}.png"
        paths[f"{month_id}_focus"] = root / f"final_{month_id}_ground_truth_raw_probability_model_prediction_{focus_start}_{focus_end}.png"
    paths["pair_all"] = root / f"final_{pair_id}_ground_truth_raw_probability_model_prediction_{all_start}_{all_end}.png"
    paths["pair_focus"] = root / f"final_{pair_id}_ground_truth_raw_probability_model_prediction_{focus_start}_{focus_end}.png"
    return paths


def all_month_contact_sheet_paths(
    config: PipelineConfig | None,
    plot_years: list[int] | tuple[int, ...],
    focus_years: list[int] | tuple[int, ...],
) -> dict[str, Path]:
    cfg = config or load_pipeline_config()
    root = resolve_output_root(cfg) / "block4_all_months_final_outputs_v1" / "contact_sheets"
    all_start, all_end = min(plot_years), max(plot_years)
    focus_start, focus_end = min(focus_years), max(focus_years)
    return {
        "all_months_all": root / f"final_all_months_ground_truth_raw_probability_model_prediction_{all_start}_{all_end}.png",
        "all_months_focus": root / f"final_all_months_ground_truth_raw_probability_model_prediction_{focus_start}_{focus_end}.png",
    }


def _mask_outside_domain(arr: np.ndarray, domain_mask: np.ndarray | None) -> np.ndarray:
    if domain_mask is None:
        return arr
    mask = np.asarray(domain_mask, dtype=np.bool_)
    return np.ma.masked_where(~mask, arr)


def _plot_domain_mask(
    ground_truth: np.ndarray,
    raw_probability: np.ndarray,
    model_prediction: np.ndarray,
    domain_mask: np.ndarray | None,
) -> np.ndarray | None:
    if domain_mask is None:
        return None
    mask = np.asarray(domain_mask, dtype=np.bool_).copy()
    try:
        from scipy.ndimage import binary_closing, binary_fill_holes, generate_binary_structure

        if mask.mean() < 0.25:
            structure = generate_binary_structure(2, 1)
            closed_mask = binary_closing(mask, structure=structure, iterations=31)
            filled_mask = np.asarray(binary_fill_holes(closed_mask), dtype=np.bool_)
            if mask.sum() < filled_mask.sum() <= mask.size * 0.45:
                return filled_mask
            return mask
        filled_mask = np.asarray(binary_fill_holes(mask), dtype=np.bool_)
        if filled_mask.sum() <= mask.sum() * 1.35 and filled_mask.mean() < 0.80:
            mask = filled_mask
        filled_mask = np.asarray(binary_fill_holes(mask), dtype=np.bool_)
        if filled_mask.sum() <= mask.sum() * 1.10 and filled_mask.mean() < 0.80:
            return filled_mask
        return mask
    except Exception:
        return mask


def _zero_fill_inside_domain(arr: np.ndarray, domain_mask: np.ndarray | None) -> np.ndarray:
    values = np.asarray(arr, dtype=np.float32)
    filled = np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
    if domain_mask is None:
        return filled
    mask = np.asarray(domain_mask, dtype=np.bool_)
    return np.where(mask, filled, np.nan).astype(np.float32)


def plot_ground_truth_raw_probability_model_prediction(
    ground_truth: np.ndarray,
    raw_probability: np.ndarray,
    model_prediction: np.ndarray,
    output_path: str | Path,
    overall_title: str,
    domain_mask: np.ndarray | None = None,
    config: PipelineConfig | None = None,
) -> Path:
    cfg = config or load_pipeline_config()
    final_cfg = cfg.global_config.get("final_outputs", {})
    dpi = int(final_cfg.get("plot_dpi", 140))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, to_rgba

    target = Path(output_path)
    ensure_dir(target.parent)
    ocean_color = "#8fc7dc"
    land_zero_color = "#efe6d2"
    figure_bg = "#f8fbfd"
    cmap_binary = ListedColormap([land_zero_color, "#ff3b24"])
    cmap_binary.set_bad(color=(0, 0, 0, 0))
    prob_colors = np.vstack(([to_rgba(land_zero_color)], plt.cm.plasma(np.linspace(0.05, 1.0, 255))))
    cmap_prob = ListedColormap(prob_colors)
    cmap_prob.set_bad(color=(0, 0, 0, 0))
    plot_mask = _plot_domain_mask(ground_truth, raw_probability, model_prediction, domain_mask)
    panels = [
        (_mask_outside_domain(np.asarray(ground_truth, dtype=np.uint8), plot_mask), "Ground Truth", cmap_binary, 0.0, 1.0),
        (np.ma.masked_invalid(_zero_fill_inside_domain(raw_probability, plot_mask)), "Raw Probability", cmap_prob, 0.0, 1.0),
        (_mask_outside_domain(np.asarray(model_prediction, dtype=np.uint8), plot_mask), "Model Prediction", cmap_binary, 0.0, 1.0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.1), dpi=dpi)
    fig.patch.set_facecolor(figure_bg)
    images = []
    for ax, (data, title, cmap, vmin, vmax) in zip(axes, panels):
        ax.set_facecolor(ocean_color)
        image = ax.imshow(data, interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
        images.append(image)
        ax.set_title(title, fontsize=15, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    colorbar = fig.colorbar(images[1], ax=axes[1], fraction=0.046, pad=0.035)
    colorbar.set_ticks([1.0, 0.0])
    colorbar.set_ticklabels(["High", "Low"])
    colorbar.ax.tick_params(length=0, labelsize=11)
    for label in colorbar.ax.get_yticklabels():
        label.set_fontweight("bold")
    fig.suptitle(safe_text_for_pillow(overall_title), fontsize=20, fontweight="bold")
    fig.tight_layout()
    fig.savefig(target, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return target


def save_per_year_plot(
    config: PipelineConfig | None,
    pair_id: str,
    month_id: str | int,
    season_year: int,
    maps: dict[str, np.ndarray],
    domain_mask: np.ndarray | None = None,
    force: bool = False,
) -> Path:
    cfg = config or load_pipeline_config()
    path = per_year_plot_path(cfg, pair_id, month_id, int(season_year))
    if path.exists() and not force:
        return path
    title, _ = _plot_year_title(cfg, month_id, int(season_year))
    return plot_ground_truth_raw_probability_model_prediction(
        maps["ground_truth"],
        maps["raw_probability"],
        maps["model_prediction"],
        path,
        overall_title=title,
        domain_mask=domain_mask,
        config=cfg,
    )


def build_contact_sheet_from_pngs(
    png_paths: list[str | Path],
    output_path: str | Path,
    title: str | None = None,
    columns: int = 2,
    thumb_width: int = 520,
) -> Path:
    from PIL import Image, ImageDraw

    paths = [Path(p) for p in png_paths if Path(p).exists()]
    target = Path(output_path)
    ensure_dir(target.parent)
    if not paths:
        raise FileNotFoundError(f"No PNG inputs found for contact sheet: {target}")
    font = load_unicode_font_or_default(20)
    title_h = 40 if title else 0
    thumbs = []
    for path in paths:
        with Image.open(path) as img:
            img = img.convert("RGB")
            scale = thumb_width / float(img.width)
            thumb_h = max(1, int(img.height * scale))
            thumbs.append(img.resize((thumb_width, thumb_h)))
    cols = max(1, int(columns))
    rows = int(math.ceil(len(thumbs) / cols))
    cell_h = max(img.height for img in thumbs)
    sheet = Image.new("RGB", (cols * thumb_width, title_h + rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((12, 10), safe_text_for_pillow(title), fill="black", font=font)
    for i, img in enumerate(thumbs):
        x = (i % cols) * thumb_width
        y = title_h + (i // cols) * cell_h
        sheet.paste(img, (x, y))
    sheet.save(target)
    return target


def _per_year_paths_for(config: PipelineConfig, pair_id: str, month_ids: list[str], years: list[int]) -> list[Path]:
    return [per_year_plot_path(config, pair_id, month_id, year) for month_id in month_ids for year in years]


def build_pair_contact_sheets(
    config: PipelineConfig | None,
    pair_id: str,
    plot_years: list[int] | tuple[int, ...],
    focus_years: list[int] | tuple[int, ...],
) -> list[Path]:
    cfg = config or load_pipeline_config()
    pair = cfg.get_pair_spec(pair_id)
    paths = contact_sheet_paths(cfg, pair_id, list(plot_years), list(focus_years))
    written: list[Path] = []
    for month_id in pair.months:
        written.append(
            build_contact_sheet_from_pngs(
                _per_year_paths_for(cfg, pair_id, [month_id], list(plot_years)),
                paths[f"{month_id}_all"],
                title=f"{month_id} {min(plot_years)}-{max(plot_years)}",
                columns=2,
            )
        )
        written.append(
            build_contact_sheet_from_pngs(
                _per_year_paths_for(cfg, pair_id, [month_id], list(focus_years)),
                paths[f"{month_id}_focus"],
                title=f"{month_id} {min(focus_years)}-{max(focus_years)}",
                columns=2,
            )
        )
    written.append(
        build_contact_sheet_from_pngs(
            _per_year_paths_for(cfg, pair_id, list(pair.months), list(plot_years)),
            paths["pair_all"],
            title=f"{pair_id} {min(plot_years)}-{max(plot_years)}",
            columns=2,
        )
    )
    written.append(
        build_contact_sheet_from_pngs(
            _per_year_paths_for(cfg, pair_id, list(pair.months), list(focus_years)),
            paths["pair_focus"],
            title=f"{pair_id} {min(focus_years)}-{max(focus_years)}",
            columns=2,
        )
    )
    return written


def build_all_month_contact_sheets(
    config: PipelineConfig | None,
    requested_pairs: list[str],
    plot_years: list[int] | tuple[int, ...],
    focus_years: list[int] | tuple[int, ...],
) -> list[Path]:
    cfg = config or load_pipeline_config()
    paths = all_month_contact_sheet_paths(cfg, list(plot_years), list(focus_years))
    pairs = [cfg.get_pair_spec(pair).pair_id for pair in requested_pairs]
    month_pairs = [(pair, month) for pair in pairs for month in cfg.get_pair_spec(pair).months]
    all_pngs = [per_year_plot_path(cfg, pair, month, year) for pair, month in month_pairs for year in plot_years]
    focus_pngs = [per_year_plot_path(cfg, pair, month, year) for pair, month in month_pairs for year in focus_years]
    return [
        build_contact_sheet_from_pngs(
            all_pngs,
            paths["all_months_all"],
            title=f"all months {min(plot_years)}-{max(plot_years)}",
            columns=3,
        ),
        build_contact_sheet_from_pngs(
            focus_pngs,
            paths["all_months_focus"],
            title=f"all months {min(focus_years)}-{max(focus_years)}",
            columns=3,
        ),
    ]


def validate_plot_outputs(
    config: PipelineConfig | None,
    pair_id: str,
    season_years: list[int] | tuple[int, ...],
    plot_years: list[int] | tuple[int, ...],
    focus_years: list[int] | tuple[int, ...],
    require_exists: bool = False,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    pair = cfg.get_pair_spec(pair_id)
    errors: list[str] = []
    warnings: list[str] = []
    rows = []
    expected_paths = []
    for year in plot_years:
        for month_id in pair.months:
            expected_paths.append(("per_year_plot", per_year_plot_path(cfg, pair_id, month_id, int(year))))
    for name, path in contact_sheet_paths(cfg, pair_id, list(plot_years), list(focus_years)).items():
        expected_paths.append((f"contact_sheet_{name}", path))
    for artifact, path in expected_paths:
        exists = path.exists()
        if not exists:
            message = f"missing {artifact}: {path}"
            if require_exists:
                errors.append(message)
            else:
                warnings.append(message)
        rows.append({"pair_id": pair_id, "artifact": artifact, "path": str(path), "exists": exists, "ok": exists or not require_exists})
    return {"pair_id": pair_id, "ok": not errors, "rows": rows, "errors": errors, "warnings": warnings}


def default_domain_mask_for_plotting(config: PipelineConfig | None = None) -> np.ndarray | None:
    return load_domain_mask_block4(config, require_exists=False)
