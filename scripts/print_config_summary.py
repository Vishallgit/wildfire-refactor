#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.final_policy import validate_final_policy_config  # noqa: E402
from wildfire_pipeline.model_store import PAIR_ORDER  # noqa: E402
from wildfire_pipeline.path_resolver import resolve_output_root  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print the wildfire refactor configuration summary.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _parse_args(argv)
    cfg = load_pipeline_config()
    grid = cfg.global_config["grid"]
    contract = cfg.global_config["feature_contract"]
    policy = validate_final_policy_config(cfg)
    print("Wildfire Refactor Config Summary")
    print("--------------------------------")
    print(f"Output root: {resolve_output_root(cfg)}")
    print(f"Raw data root: {cfg.global_config['paths']['raw_data_root']}")
    print(f"Raw grid shape: {grid['raw_grid_shape']}")
    print(f"Block scale: {grid['block_scale']}")
    print(f"Block grid shape: {grid['block_grid_shape']}")
    print(f"Total block4 cells: {grid['total_block4_cells']}")
    print(f"Raw static/history features: {contract['raw_static_history_features']}")
    print(f"Kept static/history features: {contract['kept_static_history_features']}")
    print(f"Raw dynamic features: {contract['raw_dynamic_features']}")
    print(f"Static block features: {contract['static_block_features']}")
    print(f"Dynamic block features: {contract['dynamic_block_features']}")
    print(f"Month category features: {contract['month_category_features']}")
    print(f"Final model features: {contract['final_model_features']}")
    print("Pairs:")
    for pair_id in PAIR_ORDER:
        pair = cfg.get_pair_spec(pair_id)
        cats = [cfg.get_month_spec(month).month_category for month in pair.months]
        print(f"  {pair_id}: {', '.join(pair.months)} month_category={cats}")
    print(f"Final selected-alert policy configured exactly: {policy['configured_exact']}")
    print("Pair model override support: pair_model_overrides")
    print("Final policy override support: month override > pair override > default")
    return 0 if policy["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
