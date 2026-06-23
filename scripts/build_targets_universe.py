#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.candidate_universe import (  # noqa: E402
    build_shared_prior_aso_candidate_universe,
    shared_candidate_universe_root,
)
from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.io_utils import atomic_write_json, ensure_dir  # noqa: E402
from wildfire_pipeline.path_resolver import resolve_output_root  # noqa: E402
from wildfire_pipeline.target_cube import (  # noqa: E402
    aso_cube_path,
    build_aso_cube,
    build_fireseason_cube,
    fireseason_cube_path,
    shared_target_root,
    validate_target_calendar_coverage,
)
from wildfire_pipeline.target_labels import build_month_label_sidecars, labels_root  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports" / "stage3"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or dry-run shared Stage 3 target/universe artifacts.")
    pair_group = parser.add_mutually_exclusive_group()
    pair_group.add_argument("--all-pairs", action="store_true")
    pair_group.add_argument("--pairs", nargs="+")
    parser.add_argument("--season-years", nargs=2, type=int, default=[2010, 2022])
    parser.add_argument("--build-fireseason-cube", action="store_true")
    parser.add_argument("--build-aso-cube", action="store_true")
    parser.add_argument("--build-candidate-universe", action="store_true")
    parser.add_argument("--build-labels", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--write-plan", action="store_true")
    return parser.parse_args(argv)


def _requested_pairs(args: argparse.Namespace, cfg) -> list[str]:
    if args.all_pairs or not args.pairs:
        return sorted(cfg.pairs)
    pairs = [p.lower() for p in args.pairs]
    for pair in pairs:
        cfg.get_pair_spec(pair)
    return pairs


def _plan(args: argparse.Namespace, cfg, pairs: list[str]) -> dict[str, object]:
    season_start, season_end = args.season_years
    return {
        "execute": bool(args.execute),
        "dry_run": not bool(args.execute),
        "output_root": str(resolve_output_root(cfg)),
        "warning": "Local output roots such as /home/ubuntu/model_outputs may be lost after Lambda restart; never write outputs under operational-seasonal.",
        "season_years": [int(season_start), int(season_end)],
        "pairs": pairs,
        "build_flags": {
            "fireseason_cube": bool(args.build_fireseason_cube),
            "aso_cube": bool(args.build_aso_cube),
            "candidate_universe": bool(args.build_candidate_universe),
            "labels": bool(args.build_labels),
        },
        "paths": {
            "shared_target_root": str(shared_target_root(cfg)),
            "fireseason_cube": str(fireseason_cube_path(cfg)),
            "aso_cube": str(aso_cube_path(cfg)),
            "shared_candidate_universe_root": str(shared_candidate_universe_root(cfg)),
            "labels_root": str(labels_root(cfg)),
        },
    }


def _check_dependencies(args: argparse.Namespace, cfg) -> list[str]:
    errors = []
    if args.build_candidate_universe and not args.build_aso_cube and not aso_cube_path(cfg).exists():
        errors.append("candidate universe requires existing ASO cube or --build-aso-cube")
    if args.build_labels:
        if not args.build_fireseason_cube and not fireseason_cube_path(cfg).exists():
            errors.append("labels require existing fireseason cube or --build-fireseason-cube")
        if not args.build_candidate_universe and not shared_candidate_universe_root(cfg).exists():
            errors.append("labels require existing shared candidate universe or --build-candidate-universe")
    return errors


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    execute = bool(args.execute)
    if args.dry_run:
        execute = False
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

    cfg = load_pipeline_config()
    pairs = _requested_pairs(args, cfg)
    validation = validate_target_calendar_coverage(cfg)
    if not validation["ok"]:
        print("Target calendar validation failed:")
        for error in validation["errors"]:
            print(f"  {error}")
        return 2

    dependency_errors = _check_dependencies(args, cfg)
    if dependency_errors:
        print("Dependency check failed:")
        for error in dependency_errors:
            print(f"  {error}")
        return 2

    plan = _plan(args, cfg, pairs)
    plan["execute"] = execute
    plan["dry_run"] = not execute
    plan["target_calendar_validation"] = validation

    ensure_dir(REPORT_DIR)
    if args.write_plan or not execute:
        atomic_write_json(REPORT_DIR / "build_targets_universe_dry_run_plan.json", plan)

    print("Stage 3 Build Targets/Universe Plan")
    print("-----------------------------------")
    print(f"Mode: {'EXECUTE' if execute else 'DRY-RUN'}")
    print(f"Output root: {plan['output_root']}")
    print(f"Pairs: {', '.join(pairs)}")
    print(f"Season years: {args.season_years[0]}..{args.season_years[1]}")
    print(f"Target calendar ok: {validation['ok']}")
    for key, value in plan["paths"].items():
        print(f"{key}: {value}")

    if not execute:
        print("Dry-run only: no large cubes, candidate bundles, or labels were written.")
        print(f"Plan written: {REPORT_DIR / 'build_targets_universe_dry_run_plan.json'}")
        return 0

    if args.build_fireseason_cube:
        print(build_fireseason_cube(cfg, force=args.force, execute=True, workers=args.workers))
    if args.build_aso_cube:
        print(build_aso_cube(cfg, force=args.force, execute=True, workers=args.workers))
    if args.build_candidate_universe:
        print(build_shared_prior_aso_candidate_universe(cfg, force=args.force, execute=True))
    if args.build_labels:
        print(build_month_label_sidecars(cfg, requested_pairs=pairs, force=args.force, execute=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
