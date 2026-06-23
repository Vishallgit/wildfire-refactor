#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.candidate_universe import (  # noqa: E402
    shared_candidate_universe_root,
    validate_shared_candidate_universe,
)
from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.io_utils import atomic_write_csv, atomic_write_json, ensure_dir  # noqa: E402
from wildfire_pipeline.target_cube import (  # noqa: E402
    aso_cube_path,
    fireseason_cube_path,
    shared_target_root,
    validate_aso_cube_metadata,
    validate_fireseason_cube_metadata,
    validate_target_calendar_coverage,
)
from wildfire_pipeline.target_labels import labels_root, validate_month_label_sidecars  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports" / "stage3"


def _inventory_rows(cfg, pairs: list[str], require_exists: bool) -> list[dict[str, object]]:
    rows = []
    paths = {
        "shared_target_root": shared_target_root(cfg),
        "fireseason_cube": fireseason_cube_path(cfg),
        "aso_cube": aso_cube_path(cfg),
        "shared_candidate_universe_root": shared_candidate_universe_root(cfg),
        "labels_root": labels_root(cfg),
    }
    for name, path in paths.items():
        exists = path.exists()
        rows.append({"artifact_group": "shared", "pair_id": "", "name": name, "path": str(path), "exists": exists, "ok": exists or not require_exists})
    for pair_id in pairs:
        pair_root = labels_root(cfg) / f"pair_{pair_id}"
        rows.append({"artifact_group": "labels", "pair_id": pair_id, "name": "pair_label_root", "path": str(pair_root), "exists": pair_root.exists(), "ok": pair_root.exists() or not require_exists})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Stage 3 target/universe metadata.")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--require-built", action="store_true")
    parser.add_argument("--pairs", nargs="+", default=["augsep", "octnov", "decjan", "febmar", "aprmay", "junjul"])
    args = parser.parse_args(argv)

    cfg = load_pipeline_config()
    pairs = [p.lower() for p in args.pairs]
    for pair in pairs:
        cfg.get_pair_spec(pair)
    require_exists = bool(args.require_built)
    ensure_dir(REPORT_DIR)

    calendar = validate_target_calendar_coverage(cfg)
    fireseason_meta = validate_fireseason_cube_metadata(config=cfg, require_exists=require_exists)
    aso_meta = validate_aso_cube_metadata(config=cfg, require_exists=require_exists)
    universe = validate_shared_candidate_universe(cfg, require_exists=require_exists)
    labels = validate_month_label_sidecars(cfg, requested_pairs=pairs, require_exists=require_exists)
    inventory = _inventory_rows(cfg, pairs, require_exists)

    errors = []
    for section in [calendar, fireseason_meta, aso_meta, universe, labels]:
        if not section.get("ok", False):
            errors.extend(section.get("errors", ["unknown validation failure"]))

    summary = {
        "ok": not errors,
        "require_built": require_exists,
        "metadata_only": True,
        "pairs": pairs,
        "errors": errors,
        "target_calendar": calendar,
        "fireseason_cube_metadata": fireseason_meta,
        "aso_cube_metadata": aso_meta,
        "candidate_universe": universe,
        "labels": {"ok": labels["ok"], "warnings_count": len(labels.get("warnings", [])), "errors": labels.get("errors", [])},
        "expected_missing_before_execute": not require_exists,
    }
    atomic_write_json(REPORT_DIR / "stage3_validation_summary.json", summary)
    atomic_write_csv(pd.DataFrame(inventory), REPORT_DIR / "stage3_artifact_inventory.csv")

    print("Stage 3 Validation")
    print("------------------")
    print(f"Target calendar ok: {calendar['ok']}")
    print(f"Fireseason cube exists: {fireseason_meta['exists']} ok={fireseason_meta['ok']}")
    print(f"ASO cube exists: {aso_meta['exists']} ok={aso_meta['ok']}")
    print(f"Shared universe exists: {universe['exists']} ok={universe['ok']}")
    print(f"Label sidecars ok: {labels['ok']} warnings={len(labels.get('warnings', []))}")
    print(f"Require built: {require_exists}")
    print(f"Summary written: {REPORT_DIR / 'stage3_validation_summary.json'}")
    print(f"Inventory written: {REPORT_DIR / 'stage3_artifact_inventory.csv'}")
    if errors:
        print("Errors:")
        for error in errors:
            print(f"  {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
