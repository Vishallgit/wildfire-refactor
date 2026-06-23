#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.artifact_validation import validate_pair_artifact_inventory  # noqa: E402
from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.dynamic_catalog import build_dynamic_source_catalog, validate_dynamic_source_catalog  # noqa: E402
from wildfire_pipeline.io_utils import atomic_write_json, ensure_dir  # noqa: E402
from wildfire_pipeline.path_resolver import resolve_output_root  # noqa: E402
from wildfire_pipeline.schema_utils import validate_feature_contract  # noqa: E402
from wildfire_pipeline.static_catalog import build_static_source_catalog, validate_static_source_catalog  # noqa: E402
from wildfire_pipeline.target_calendar import validate_no_leakage  # noqa: E402


REPORT_DIR = PROJECT_ROOT / "reports" / "stage2"


def _validate_output_root_override(cfg) -> dict[str, object]:
    env_var = cfg.global_config["paths"].get("output_root_env_var", "WILDFIRE_OUTPUT_ROOT")
    original = os.environ.get(env_var)
    default_root = str(resolve_output_root(cfg))
    test_root = "/tmp/wildfire_stage2_output_root_probe"
    try:
        os.environ[env_var] = test_root
        override_root = str(resolve_output_root(cfg))
    finally:
        if original is None:
            os.environ.pop(env_var, None)
        else:
            os.environ[env_var] = original
    restored_root = str(resolve_output_root(cfg))
    return {
        "env_var": env_var,
        "default_root": default_root,
        "override_probe": test_root,
        "override_root": override_root,
        "restored_root": restored_root,
        "ok": override_root == test_root and restored_root == default_root,
    }


def main() -> int:
    cfg = load_pipeline_config()
    ensure_dir(REPORT_DIR)
    errors: list[str] = []
    warnings: list[str] = []

    feature_contract = validate_feature_contract(cfg)

    no_leakage_rows = []
    for month in cfg.months.values():
        for season_year in range(2010, 2023):
            result = validate_no_leakage(month, season_year)
            no_leakage_rows.append(result)
            if not result["ok"]:
                errors.append(f"no leakage failed: {result}")

    output_root_validation = _validate_output_root_override(cfg)
    if not output_root_validation["ok"]:
        errors.append(f"WILDFIRE_OUTPUT_ROOT override validation failed: {output_root_validation}")

    static_df = build_static_source_catalog(cfg)
    dynamic_df = build_dynamic_source_catalog(cfg)
    static_validation = validate_static_source_catalog(static_df, cfg)
    dynamic_validation = validate_dynamic_source_catalog(dynamic_df, cfg)
    if not static_validation["ok"]:
        errors.append(f"static catalog validation failed: {static_validation}")
    if not dynamic_validation["ok"]:
        errors.append(f"dynamic catalog validation failed: {dynamic_validation}")

    artifact_inventory = {}
    for pair_id in sorted(cfg.pairs):
        status = validate_pair_artifact_inventory(pair_id, require_exists=False, cfg=cfg)
        artifact_inventory[pair_id] = status
        warnings.extend(status.get("warnings", []))

    summary = {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "feature_contract": feature_contract,
        "months_count": len(cfg.months),
        "pairs_count": len(cfg.pairs),
        "no_leakage_rows": no_leakage_rows,
        "no_leakage_ok": not any(not row["ok"] for row in no_leakage_rows),
        "output_root_validation": output_root_validation,
        "static_validation": static_validation,
        "dynamic_validation": dynamic_validation,
        "artifact_inventory_require_exists_false": artifact_inventory,
        "missing_model_outputs_expected_before_rebuild": True,
    }
    atomic_write_json(REPORT_DIR / "stage2_validation_summary.json", summary)

    print("Stage 2 Validation")
    print("------------------")
    print(f"Feature contract ok: yes")
    print(f"Month specs: {len(cfg.months)}")
    print(f"Pair specs: {len(cfg.pairs)}")
    print(f"No-leakage rows: {len(no_leakage_rows)} ok={summary['no_leakage_ok']}")
    print(f"Output root env override ok: {output_root_validation['ok']}")
    print(f"Static catalog ok: {static_validation['ok']}")
    print(f"Dynamic catalog ok: {dynamic_validation['ok']}")
    print(f"Artifact inventory warnings: {len(warnings)} expected before rebuild")
    print(f"Summary written: {REPORT_DIR / 'stage2_validation_summary.json'}")
    if errors:
        print("Errors:")
        for error in errors:
            print(f"  {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
