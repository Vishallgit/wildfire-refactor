from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

from wildfire_pipeline.config import PipelineConfig, load_pipeline_config
from wildfire_pipeline.domain_mask import load_domain_mask_block4


EXPECTED_POLICY = {
    "top_k_region1": 1000,
    "top_k_region2": 1000,
    "yellow_base_threshold": 0.05,
    "outside_threshold": 0.65,
    "region1": {"x_min": 0.02, "x_max": 0.58, "y_min": 0.24, "y_max": 0.75},
    "region2": {"x_min": 0.58, "x_max": 1.00, "y_min": 0.12, "y_max": 0.75},
}


def _grid(config: PipelineConfig) -> dict[str, int]:
    grid = config.global_config["grid"]
    block_h, block_w = [int(v) for v in grid["block_grid_shape"]]
    return {"block_h": block_h, "block_w": block_w, "total": int(grid["total_block4_cells"])}


def _policy_root(config: PipelineConfig) -> dict[str, Any]:
    payload = dict(config.global_config.get("final_selected_alert_policy", {}))
    if "default" in payload:
        return payload
    legacy_default = {
        key: copy.deepcopy(value)
        for key, value in payload.items()
        if key not in {"pair_overrides", "month_overrides"}
    }
    return {
        "default": legacy_default,
        "pair_overrides": payload.get("pair_overrides", {}),
        "month_overrides": payload.get("month_overrides", {}),
    }


def _deep_merge(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in dict(override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _normalize_policy_payload(payload: dict[str, Any]) -> dict[str, Any]:
    r1 = dict(payload.get("region_1_west_yellow", {}))
    r2 = dict(payload.get("region_2_east_yellow", {}))
    r3 = dict(payload.get("region_3_south_diagonal", {}))
    r4 = dict(payload.get("region_4_central_box", {}))
    outside = dict(payload.get("outside_yellow", {}))
    yellow_base_threshold = float(r1.get("min_score", 0.05))
    policy = {
        "policy_name": "final_selected_alert_policy",
        "YELLOW_BASE_THRESHOLD": yellow_base_threshold,
        "OUTSIDE_THRESHOLD": float(outside.get("min_score", 0.65)),
        "TOP_K_REGION1": int(r1.get("keep_top", 1000)),
        "TOP_K_REGION2": int(r2.get("keep_top", 1000)),
        "regions": {
            "region1_west_yellow": {
                "region_code": 1,
                "threshold": float(r1.get("min_score", yellow_base_threshold)),
                "top_k": int(r1.get("keep_top", 1000)),
                "x_min": float(r1.get("x_min", 0.02)),
                "x_max": float(r1.get("x_max", 0.58)),
                "y_min": float(r1.get("y_min", 0.24)),
                "y_max": float(r1.get("y_max", 0.75)),
            },
            "region2_east_yellow": {
                "region_code": 2,
                "threshold": float(r2.get("min_score", yellow_base_threshold)),
                "top_k": int(r2.get("keep_top", 1000)),
                "x_min": float(r2.get("x_min", 0.58)),
                "x_max": float(r2.get("x_max", 1.00)),
                "y_min": float(r2.get("y_min", 0.12)),
                "y_max": float(r2.get("y_max", 0.75)),
            },
            "outside_yellow": {
                "region_code": 3,
                "threshold": float(outside.get("min_score", 0.65)),
                "top_k": None,
            },
        },
        "tie_break": "score descending, then candidate_block_id ascending",
        "threshold_learning": "none; fixed final selected-alert policy from config",
    }
    if r3:
        policy["regions"]["region3_south_diagonal"] = {
            "region_code": 4,
            "threshold": float(r3.get("min_score", yellow_base_threshold)),
            "top_k": int(r3.get("keep_top", 1000)),
            "x_min": float(r3.get("x_min", 0.10)),
            "x_max": float(r3.get("x_max", 0.98)),
            "line_y_at_x_min": float(r3.get("line_y_at_x_min", 0.55)),
            "line_y_at_x_max": float(r3.get("line_y_at_x_max", 0.36)),
            "relation": str(r3.get("relation", "below")).lower(),
        }
    if r4:
        policy["regions"]["region4_central_box"] = {
            "region_code": 5,
            "threshold": float(r4.get("min_score", yellow_base_threshold)),
            "top_k": int(r4.get("keep_top", 1000)),
            "x_min": float(r4.get("x_min", 0.38)),
            "x_max": float(r4.get("x_max", 0.64)),
            "y_min": float(r4.get("y_min", 0.42)),
            "y_max": float(r4.get("y_max", 0.60)),
        }
    _validate_resolved_policy_values(policy)
    return policy


def _validate_resolved_policy_values(policy: dict[str, Any]) -> None:
    errors: list[str] = []
    for name, region in policy["regions"].items():
        if name == "outside_yellow":
            continue
        threshold = float(region["threshold"])
        top_k = int(region["top_k"])
        if not (0.0 <= threshold <= 1.0):
            errors.append(f"{name}.min_score must be between 0 and 1, got {threshold}")
        if top_k < 0:
            errors.append(f"{name}.keep_top must be >= 0, got {top_k}")
        if not (0.0 <= float(region["x_min"]) < float(region["x_max"]) <= 1.0):
            errors.append(f"{name} x geometry is invalid")
        if "line_y_at_x_min" in region:
            if not (0.0 <= float(region["line_y_at_x_min"]) <= 1.0):
                errors.append(f"{name}.line_y_at_x_min must be between 0 and 1")
            if not (0.0 <= float(region["line_y_at_x_max"]) <= 1.0):
                errors.append(f"{name}.line_y_at_x_max must be between 0 and 1")
            if str(region.get("relation", "below")).lower() not in {"below", "above"}:
                errors.append(f"{name}.relation must be below or above")
        elif not (0.0 <= float(region["y_min"]) < float(region["y_max"]) <= 1.0):
            errors.append(f"{name} y geometry is invalid")
    outside_threshold = float(policy["regions"]["outside_yellow"]["threshold"])
    if not (0.0 <= outside_threshold <= 1.0):
        errors.append(f"outside_yellow.min_score must be between 0 and 1, got {outside_threshold}")
    if errors:
        raise ValueError("; ".join(errors))


def resolve_final_selected_alert_policy(
    config: PipelineConfig | None = None,
    pair_id: str | None = None,
    month_id: str | int | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    root = _policy_root(cfg)
    payload = copy.deepcopy(root.get("default", {}))
    pair_key = cfg.get_pair_spec(pair_id).pair_id if pair_id else None
    month_key = cfg.get_month_spec(month_id).month_id if month_id is not None else None
    if pair_key:
        payload = _deep_merge(payload, dict(root.get("pair_overrides", {})).get(pair_key))
    if month_key:
        payload = _deep_merge(payload, dict(root.get("month_overrides", {})).get(month_key))
    policy = _normalize_policy_payload(payload)
    policy["resolved_pair_id"] = pair_key
    policy["resolved_month_id"] = month_key
    policy["resolution_order"] = "month override > pair override > default"
    return policy


def final_selected_alert_policy_from_config(config: PipelineConfig | None = None) -> dict[str, Any]:
    return resolve_final_selected_alert_policy(config, pair_id=None, month_id=None)


def _full_grid_region_mask(config: PipelineConfig, region: dict[str, float]) -> np.ndarray:
    grid = _grid(config)
    rows = np.arange(grid["block_h"], dtype=np.float32)[:, None]
    cols = np.arange(grid["block_w"], dtype=np.float32)[None, :]
    x = (cols + 0.5) / float(grid["block_w"])
    y = (rows + 0.5) / float(grid["block_h"])
    x_min = float(region["x_min"])
    x_max = float(region["x_max"])
    x_ok = (x >= x_min) & ((x < x_max) if x_max < 1.0 else (x <= x_max))
    if "line_y_at_x_min" in region:
        line_y = float(region["line_y_at_x_min"]) + ((x - x_min) / (x_max - x_min)) * (
            float(region["line_y_at_x_max"]) - float(region["line_y_at_x_min"])
        )
        if str(region.get("relation", "below")).lower() == "above":
            return x_ok & (y >= line_y)
        return x_ok & (y <= line_y)
    return (
        x_ok
        & (y >= float(region["y_min"]))
        & (y < float(region["y_max"]) if float(region["y_max"]) < 1.0 else y <= float(region["y_max"]))
    )


def _candidate_region_mask(
    config: PipelineConfig,
    candidate_block_row: np.ndarray,
    candidate_block_col: np.ndarray,
    region: dict[str, float],
) -> np.ndarray:
    grid = _grid(config)
    x = (np.asarray(candidate_block_col, dtype=np.float32) + 0.5) / float(grid["block_w"])
    y = (np.asarray(candidate_block_row, dtype=np.float32) + 0.5) / float(grid["block_h"])
    x_min = float(region["x_min"])
    x_max = float(region["x_max"])
    x_ok = (x >= x_min) & ((x < x_max) if x_max < 1.0 else (x <= x_max))
    if "line_y_at_x_min" in region:
        line_y = float(region["line_y_at_x_min"]) + ((x - x_min) / (x_max - x_min)) * (
            float(region["line_y_at_x_max"]) - float(region["line_y_at_x_min"])
        )
        if str(region.get("relation", "below")).lower() == "above":
            return x_ok & (y >= line_y)
        return x_ok & (y <= line_y)
    y_max = float(region["y_max"])
    y_ok = (y >= float(region["y_min"])) & ((y < y_max) if y_max < 1.0 else (y <= y_max))
    return x_ok & y_ok


def build_yellow_region_masks(
    config: PipelineConfig | None = None,
    pair_id: str | None = None,
    month_id: str | int | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    policy = resolve_final_selected_alert_policy(cfg, pair_id=pair_id, month_id=month_id)
    region_names = [name for name in policy["regions"] if name != "outside_yellow"]
    region_masks = {name: _full_grid_region_mask(cfg, policy["regions"][name]) for name in region_names}
    yellow = np.zeros(_grid(cfg)["total"], dtype=np.bool_).reshape(_grid(cfg)["block_h"], _grid(cfg)["block_w"])
    for mask in region_masks.values():
        yellow |= mask
    return {
        **region_masks,
        "yellow_region": yellow,
        "geometry": {
            name: {
                key: value
                for key, value in policy["regions"][name].items()
                if key not in {"region_code", "threshold", "top_k"}
            }
            for name in region_names
        },
    }


def select_top_k_above_threshold_in_region(
    scores: np.ndarray,
    candidate_block_id: np.ndarray,
    region_candidate_mask: np.ndarray,
    threshold: float,
    top_k: int,
) -> np.ndarray:
    score = np.asarray(scores, dtype=np.float32)
    block_id = np.asarray(candidate_block_id, dtype=np.int64)
    region_mask = np.asarray(region_candidate_mask, dtype=np.bool_)
    if score.ndim != 1 or block_id.shape != score.shape or region_mask.shape != score.shape:
        raise ValueError("scores, candidate_block_id, and region_candidate_mask must be 1D arrays with the same shape")
    selected = np.zeros(score.shape, dtype=np.bool_)
    if int(top_k) <= 0:
        return selected
    eligible = region_mask & np.isfinite(score) & (score >= np.float32(threshold))
    idx = np.flatnonzero(eligible)
    if idx.size == 0:
        return selected
    order = np.lexsort((block_id[idx], -score[idx].astype(np.float64)))
    keep = idx[order[: int(top_k)]]
    selected[keep] = True
    return selected


def apply_final_selected_alert_policy(
    scores: np.ndarray,
    candidate_block_id: np.ndarray,
    candidate_block_row: np.ndarray,
    candidate_block_col: np.ndarray,
    config: PipelineConfig | None = None,
    pair_id: str | None = None,
    month_id: str | int | None = None,
) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    score = np.asarray(scores, dtype=np.float32)
    block_id = np.asarray(candidate_block_id, dtype=np.int32)
    row = np.asarray(candidate_block_row, dtype=np.uint16)
    col = np.asarray(candidate_block_col, dtype=np.uint16)
    if score.ndim != 1 or block_id.shape != score.shape or row.shape != score.shape or col.shape != score.shape:
        raise ValueError("scores, candidate_block_id, candidate_block_row, and candidate_block_col must align")
    policy = resolve_final_selected_alert_policy(cfg, pair_id=pair_id, month_id=month_id)
    out_cfg = policy["regions"]["outside_yellow"]
    region_names = [name for name in policy["regions"] if name != "outside_yellow"]
    region_masks = {
        name: _candidate_region_mask(cfg, row, col, policy["regions"][name])
        for name in region_names
    }
    yellow_mask = np.zeros(score.shape, dtype=np.bool_)
    for mask in region_masks.values():
        yellow_mask |= mask
    selected_by_region: dict[str, np.ndarray] = {}
    selected = np.zeros(score.shape, dtype=np.bool_)
    for name in region_names:
        region = policy["regions"][name]
        selected_region = select_top_k_above_threshold_in_region(
            score,
            block_id,
            region_masks[name] & ~selected,
            float(region["threshold"]),
            int(region["top_k"]),
        )
        selected_by_region[name] = selected_region
        selected |= selected_region
    selected_outside = (~yellow_mask) & np.isfinite(score) & (score >= np.float32(out_cfg["threshold"]))
    selected |= selected_outside
    region_assignment = np.zeros(score.shape, dtype=np.int8)
    selected_region_name = np.full(score.shape, "", dtype="U32")
    threshold_used = np.full(score.shape, np.nan, dtype=np.float32)
    for name, selected_region in selected_by_region.items():
        region = policy["regions"][name]
        region_assignment[selected_region] = int(region["region_code"])
        selected_region_name[selected_region] = name
        threshold_used[selected_region] = np.float32(region["threshold"])
    region_assignment[selected_outside] = 3
    selected_region_name[selected_outside] = "outside_yellow"
    threshold_used[selected_outside] = np.float32(out_cfg["threshold"])
    counts = {
        "n_candidates": int(score.shape[0]),
        "outside_candidates": int((~yellow_mask).sum(dtype=np.uint64)),
        "outside_selected": int(selected_outside.sum(dtype=np.uint64)),
        "selected_total": int(selected.sum(dtype=np.uint64)),
    }
    for i, name in enumerate(region_names, start=1):
        counts[f"region{i}_candidates"] = int(region_masks[name].sum(dtype=np.uint64))
        counts[f"region{i}_selected"] = int(selected_by_region[name].sum(dtype=np.uint64))
        counts[f"{name}_candidates"] = counts[f"region{i}_candidates"]
        counts[f"{name}_selected"] = counts[f"region{i}_selected"]
    return {
        "selected_bool_candidate": selected.astype(np.bool_, copy=False),
        "region_assignment": region_assignment,
        "selected_region_name": selected_region_name,
        "selected_threshold_used": threshold_used,
        **{f"{name}_candidate_mask": mask for name, mask in region_masks.items()},
        "outside_candidate_mask": ~yellow_mask,
        "policy": policy,
        "counts": counts,
    }


def validate_final_policy_config(config: PipelineConfig | None = None) -> dict[str, Any]:
    cfg = config or load_pipeline_config()
    policy = resolve_final_selected_alert_policy(cfg)
    errors: list[str] = []
    warnings: list[str] = []
    r1 = policy["regions"]["region1_west_yellow"]
    r2 = policy["regions"]["region2_east_yellow"]
    outside = policy["regions"]["outside_yellow"]
    checks = {
        "TOP_K_REGION1": (policy["TOP_K_REGION1"], EXPECTED_POLICY["top_k_region1"]),
        "TOP_K_REGION2": (policy["TOP_K_REGION2"], EXPECTED_POLICY["top_k_region2"]),
        "YELLOW_BASE_THRESHOLD": (policy["YELLOW_BASE_THRESHOLD"], EXPECTED_POLICY["yellow_base_threshold"]),
        "OUTSIDE_THRESHOLD": (policy["OUTSIDE_THRESHOLD"], EXPECTED_POLICY["outside_threshold"]),
        "region1.x_min": (r1["x_min"], EXPECTED_POLICY["region1"]["x_min"]),
        "region1.x_max": (r1["x_max"], EXPECTED_POLICY["region1"]["x_max"]),
        "region1.y_min": (r1["y_min"], EXPECTED_POLICY["region1"]["y_min"]),
        "region1.y_max": (r1["y_max"], EXPECTED_POLICY["region1"]["y_max"]),
        "region2.x_min": (r2["x_min"], EXPECTED_POLICY["region2"]["x_min"]),
        "region2.x_max": (r2["x_max"], EXPECTED_POLICY["region2"]["x_max"]),
        "region2.y_min": (r2["y_min"], EXPECTED_POLICY["region2"]["y_min"]),
        "region2.y_max": (r2["y_max"], EXPECTED_POLICY["region2"]["y_max"]),
    }
    for name, (actual, expected) in checks.items():
        if isinstance(expected, float):
            if abs(float(actual) - expected) > 1e-9:
                errors.append(f"{name}={actual} != {expected}")
        elif int(actual) != int(expected):
            errors.append(f"{name}={actual} != {expected}")
    if float(r1["threshold"]) != float(r2["threshold"]):
        errors.append("region1 and region2 thresholds must match YELLOW_BASE_THRESHOLD")
    if float(outside["threshold"]) <= float(policy["YELLOW_BASE_THRESHOLD"]):
        warnings.append("outside threshold is not higher than yellow-region threshold")
    for name, region in [("region1", r1), ("region2", r2)]:
        if not (0.0 <= float(region["x_min"]) < float(region["x_max"]) <= 1.0):
            errors.append(f"{name} x geometry is invalid")
        if not (0.0 <= float(region["y_min"]) < float(region["y_max"]) <= 1.0):
            errors.append(f"{name} y geometry is invalid")
    root = _policy_root(cfg)
    for pair_id in dict(root.get("pair_overrides", {})):
        try:
            resolve_final_selected_alert_policy(cfg, pair_id=pair_id)
        except Exception as exc:
            errors.append(f"pair override {pair_id} invalid: {exc}")
    for month_id in dict(root.get("month_overrides", {})):
        try:
            month = cfg.get_month_spec(month_id)
            resolve_final_selected_alert_policy(cfg, pair_id=month.pair_id, month_id=month.month_id)
        except Exception as exc:
            errors.append(f"month override {month_id} invalid: {exc}")
    return {
        "ok": not errors,
        "configured_exact": not errors,
        "policy": policy,
        "errors": errors,
        "warnings": warnings,
    }


def final_policy_region_summary(
    config: PipelineConfig | None = None,
    pair_id: str | None = None,
    month_id: str | int | None = None,
) -> pd.DataFrame:
    cfg = config or load_pipeline_config()
    policy = resolve_final_selected_alert_policy(cfg, pair_id=pair_id, month_id=month_id)
    masks = build_yellow_region_masks(cfg, pair_id=pair_id, month_id=month_id)
    domain = load_domain_mask_block4(cfg, require_exists=False)
    domain_bool = np.asarray(domain, dtype=np.bool_) if domain is not None else None
    rows: list[dict[str, Any]] = []
    for region_name in [name for name in policy["regions"] if name != "outside_yellow"]:
        mask = masks[region_name]
        region = policy["regions"][region_name]
        row = {
            "region": region_name,
            "threshold": float(region["threshold"]),
            "top_k": region["top_k"],
            "x_min": float(region.get("x_min")) if region.get("x_min") is not None else None,
            "x_max": float(region.get("x_max")) if region.get("x_max") is not None else None,
            "y_min": float(region.get("y_min")) if region.get("y_min") is not None else None,
            "y_max": float(region.get("y_max")) if region.get("y_max") is not None else None,
            "line_y_at_x_min": float(region.get("line_y_at_x_min")) if region.get("line_y_at_x_min") is not None else None,
            "line_y_at_x_max": float(region.get("line_y_at_x_max")) if region.get("line_y_at_x_max") is not None else None,
            "relation": region.get("relation"),
            "n_blocks": int(mask.sum(dtype=np.uint64)),
            "n_domain_blocks": None if domain_bool is None else int((mask & domain_bool).sum(dtype=np.uint64)),
        }
        rows.append(row)
    yellow = masks["yellow_region"]
    outside = ~yellow
    out_cfg = policy["regions"]["outside_yellow"]
    rows.append(
        {
            "region": "outside_yellow",
            "threshold": float(out_cfg["threshold"]),
            "top_k": None,
            "x_min": None,
            "x_max": None,
            "y_min": None,
            "y_max": None,
            "n_blocks": int(outside.sum(dtype=np.uint64)),
            "n_domain_blocks": None if domain_bool is None else int((outside & domain_bool).sum(dtype=np.uint64)),
        }
    )
    return pd.DataFrame(rows)
