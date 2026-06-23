#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.path_resolver import resolve_output_root  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dry-run cleanup for known incomplete pipeline temp files.")
    parser.add_argument("--run-id")
    parser.add_argument("--stage", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--only-temp", action="store_true")
    parser.add_argument("--only-building", action="store_true")
    parser.add_argument("--older-than-hours", type=float, default=24.0)
    return parser.parse_args(argv)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _candidate_roots(output_root: Path, args: argparse.Namespace) -> list[Path]:
    roots = [output_root]
    reports = PROJECT_ROOT / "reports"
    roots.append(reports)
    if args.run_id:
        roots = [output_root / "pipeline_runs" / args.run_id, reports]
    return [root for root in roots if root.exists()]


def _collect(root: Path, args: argparse.Namespace, cutoff: float) -> list[Path]:
    patterns = []
    if args.only_temp:
        patterns = [".*.tmp", ".*.tmp.*"]
    elif args.only_building:
        patterns = ["*.building"]
    else:
        patterns = ["*.building", ".*.tmp", ".*.tmp.*"]
    paths: list[Path] = []
    for pattern in patterns:
        for path in root.rglob(pattern):
            if path.is_file() and path.stat().st_mtime <= cutoff:
                paths.append(path)
    return sorted(set(paths))


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    execute = bool(args.execute) and not bool(args.dry_run)
    cfg = load_pipeline_config()
    output_root = resolve_output_root(cfg)
    allowed_roots = [output_root, PROJECT_ROOT / "reports"]
    cutoff = time.time() - float(args.older_than_hours) * 3600.0
    paths: list[Path] = []
    for root in _candidate_roots(output_root, args):
        paths.extend(_collect(root, args, cutoff))
    paths = sorted(set(paths))
    print("Incomplete Output Cleanup")
    print("-------------------------")
    print(f"Mode: {'EXECUTE' if execute else 'DRY-RUN'}")
    print(f"Output root: {output_root}")
    print(f"Older than hours: {args.older_than_hours}")
    print(f"Candidate paths: {len(paths)}")
    for path in paths:
        if not any(_is_within(path, root) for root in allowed_roots):
            print(f"Refusing path outside allowed roots: {path}")
            return 2
        print(path)
    if not execute:
        print("Dry-run only: no files deleted.")
        return 0
    for path in paths:
        path.unlink()
    print(f"Deleted files: {len(paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
