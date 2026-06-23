#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_pipeline.config import load_pipeline_config  # noqa: E402
from wildfire_pipeline.path_resolver import resolve_output_root, validate_output_root_policy  # noqa: E402


def fmt_bytes(value: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{value} B"


def disk_usage_for(path: Path) -> shutil._ntuple_diskusage:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Stage 1 storage configuration.")
    parser.add_argument("--create", action="store_true", help="Create the chosen output root if it does not exist.")
    parser.add_argument(
        "--allow-ephemeral-output-root",
        action="store_true",
        help="Explicitly allow local Lambda instance output roots such as /home/ubuntu/model_outputs.",
    )
    parser.add_argument(
        "--require-persistent-output-root",
        action="store_true",
        help="Fail if the output root is local Lambda instance storage.",
    )
    args = parser.parse_args(argv)

    cfg = load_pipeline_config()
    paths_cfg = cfg.global_config["paths"]
    env_var = str(paths_cfg.get("output_root_env_var", "WILDFIRE_OUTPUT_ROOT"))
    env_value = os.environ.get(env_var)
    output_root = resolve_output_root(cfg)

    print("Storage Check")
    print("-------------")
    print(f"{env_var}: {env_value if env_value else '<unset>'}")
    print(f"Chosen output root: {output_root}")
    policy = validate_output_root_policy(
        output_root,
        allow_ephemeral=bool(args.allow_ephemeral_output_root),
        require_persistent=bool(args.require_persistent_output_root),
        config=cfg,
    )
    print(f"Storage type: {policy['storage_type']}")
    if policy["ok"]:
        print("Output root policy: allowed")
    else:
        print("Output root policy: blocked")
        for error in policy["errors"]:
            print(f"ERROR: {error}")
        print("Raw data root is read-only and must not receive outputs.")
        return 2
    for warning in policy["warnings"]:
        print(f"WARNING: {warning}")
    print("This is allowed.")
    if policy["storage_type"] == "local ephemeral":
        print("WARNING: outputs may be lost if Lambda instance is restarted or terminated.")
    print("Raw data root is read-only and must not receive outputs.")

    if args.create and not output_root.exists():
        output_root.mkdir(parents=True, exist_ok=True)
        print("Created output root: yes")
    else:
        print("Created output root: no")

    print(f"Output root exists: {output_root.exists()}")

    usage = disk_usage_for(output_root)
    print(f"Disk total: {fmt_bytes(usage.total)}")
    print(f"Disk free: {fmt_bytes(usage.free)}")

    print("")
    print("Raw Data Roots")
    print("--------------")
    for key in ["raw_data_root", "raw_data_symlink"]:
        path = Path(str(paths_cfg[key]))
        details = [f"{path}", f"exists={path.exists()}"]
        if path.is_symlink():
            details.append(f"symlink_target={os.readlink(path)}")
        print(f"{key}: " + ", ".join(details))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
