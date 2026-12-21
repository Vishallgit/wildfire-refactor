"""Merge Step 9 regional alerts and apply the released national block filters."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

from regional_inputs import (
    ROOT,
    manifest,
    october_matrices,
    october_mode,
    regional,
    saved_panel,
)
from forecast_inputs import ForecastRuns, campaign, regions, select_months
from definitions import month_name
from selection import block_ids, digest, read
from policy_context import write
from policy_package import checksum
from merge import id_hash, merge
from national import select


def recipe_path(month, version):
    return ROOT / "policies" / ("10_v1.json" if version == "v1" else f"{month:02}.json")


def verify_package():
    table = read(ROOT / "policies/package.json")
    required = {
        "policies/reference.json",
        "policies/10_v1.json",
        "national.py",
        "october/__init__.py",
        "december/__init__.py",
    }
    required.update(f"policies/{m:02}.json" for m in range(1, 13))
    if not required.issubset(table):
        raise ValueError("Incomplete national policy manifest")
    for name, expected in table.items():
        if checksum(ROOT / name) != expected:
            raise ValueError(f"National policy package changed at {name}")
    for m in range(1, 13):
        if read(recipe_path(m, None))["month"] != m:
            raise ValueError(f"Wrong national policy month {m}")
    return len(table)


def verify_release(month, year, version, union, filtered=None, intermediate=None):
    """Consult only hashes, after selection. Never retrieve predictions from a reference."""
    table = read(ROOT / "policies/reference.json")
    key = f"{month:02}-{year}" + (f"-{version}" if version else "")
    if key not in table:
        raise ValueError(f"No saved national comparison for {key}")
    a, b = table[key]
    if id_hash(union.ids) != a:
        raise ValueError(f"Step 10A union differs from {key}")
    if intermediate is not None and id_hash(intermediate) != table[f"10-{year}-v2"][1]:
        raise ValueError(f"October V2 quota selection differs in {year}")
    if filtered is not None and id_hash(filtered) != b:
        raise ValueError(f"Step 10B selection differs from {key}")
    return key


def save_alerts(folder, name, month, year, union, ids):
    ids = block_ids(ids)
    if not np.all(ids[1:] > ids[:-1]) or not np.isin(ids, union.ids).all():
        raise ValueError("Expected a sorted subset of the national union")
    union.csv(folder / f"{name}.csv", month, year, ids)
    np.save(folder / f"{name}.npy", ids, allow_pickle=False)
    return {"count": len(ids), "ids_sha256": id_hash(ids)}


def process(args, month, doc, runs, work):
    year = args.year
    version = october_mode(doc, year, args.october_version) if month == 10 else None
    archive = None
    if args.archive_run:
        archive = args.archive_run
    elif args.model_outputs:
        archive = campaign(args.model_outputs, month, year)
    branches, forecasts = regional(
        args.policies_dir, doc, month, year, runs=runs, archive=archive
    )
    union = merge(branches)
    folder = work / month_name(month)
    folder.mkdir()
    result = dict(
        year=year,
        month=month,
        regions=len(branches),
        version=version,
        stage="10A" if args.union_only else "10B",
        counts=union.counts(),
        union=save_alerts(folder, "union", month, year, union, union.ids),
    )
    filtered = intermediate = None
    if not args.union_only:
        recipe = recipe_path(month, version)
        result["policy_sha256"] = checksum(recipe)
        if month == 12:
            import december

            filtered, trace = december.select(branches, forecasts)
        else:
            if args.panel:
                x = saved_panel(args.panel, union, month, year)
                result["panel_sha256"] = digest(args.panel)
            else:
                from features import build

                x = build(month, year, branches, forecasts, args.features_dir)
            if not np.array_equal(x[:, 7], union.model & union.policy):
                raise ValueError(
                    "Panel agreement column differs from branch membership"
                )
            filtered, trace = select(month, union.ids, union.policy, x, read(recipe))
            if args.save_panels:
                np.savez_compressed(
                    folder / "panel.npz",
                    ids=union.ids,
                    policy=union.policy,
                    X=x,
                    year=year,
                    month=month,
                )
            if version == "v6":
                import october

                intermediate = filtered.copy()
                result["v2"] = save_alerts(
                    folder, "v2", month, year, union, intermediate
                )
                filtered, trace["amendments"] = october.adjust(
                    year,
                    intermediate,
                    {int(k): v for k, v in branches.items()},
                    october_matrices(args.policies_dir, doc),
                )
        result["decision"] = trace
        result["filtered"] = save_alerts(
            folder, "filtered", month, year, union, filtered
        )
    result["verified_against"] = (
        verify_release(month, year, version, union, filtered, intermediate)
        if args.compare
        else None
    )
    result["files"] = {f.name: digest(f) for f in sorted(folder.iterdir())}
    write(folder / "summary.json", result)
    print(
        f"{folder.name}  {len(union.ids)} unique"
        + (f"  {len(filtered)} kept" if filtered is not None else "")
        + ("  matched" if args.compare else ""),
        flush=True,
    )
    return dict(
        summary_sha256=digest(folder / "summary.json"),
        regions=len(branches),
        union=len(union.ids),
        filtered=None if filtered is None else len(filtered),
    )


def execute(args):
    if not __debug__:
        raise ValueError("Use Python with assertions enabled")
    size = verify_package()
    if args.check_assets:
        from policy_package import verify_files

        verify_files(range(1, 13))
        total = sum(len(regions(m)) for m in range(1, 13))
        print(
            f"Verified {size} national files and Step 9 for all 12 months ({total} regions)"
        )
        return
    if not args.policies_dir or not args.year or not 2021 <= args.year <= 9999:
        raise ValueError(
            "Supply --policies-dir and a forecast --year from 2021 onwards"
        )
    if args.october_version != "auto" and 10 not in args.months:
        raise ValueError("Select October to specify an October version")
    paired = bool(args.activity_dir and args.spatial_dir)
    if bool(args.activity_dir) != bool(args.spatial_dir):
        raise ValueError("Use --activity-dir and --spatial-dir together")
    sources = sum(map(bool, [paired, args.archive_run, args.model_outputs, args.panel]))
    if args.union_only:
        if sources or args.features_dir or args.save_panels:
            raise ValueError("Use only Step 9 results for --union-only")
    elif sources != 1:
        raise ValueError(
            "Choose one source: Step 7 and 8 runs, a forecast archive or a panel"
        )
    if args.panel and (
        not args.compare
        or len(args.months) != 1
        or 12 in args.months
        or args.features_dir
    ):
        raise ValueError(
            "Use a saved panel only with --compare for one January–November issue"
        )
    if args.archive_run and len(args.months) != 1:
        raise ValueError("Use a single month with --archive-run")
    inputs = [
        args.policies_dir,
        args.activity_dir,
        args.spatial_dir,
        args.features_dir,
        args.archive_run,
        args.model_outputs,
        args.panel,
    ]
    out = args.output_dir.resolve()
    if any(out.is_relative_to(p.resolve()) for p in inputs if p is not None):
        raise ValueError("Keep national results outside all input directories")
    doc = manifest(args.policies_dir, args.year)
    runs = (
        ForecastRuns(
            args.activity_dir, args.spatial_dir, args.year, features_dir=args.features_dir
        )
        if paired else None
    )
    # Older Step 9 runs and archive replays do not record a Step 5 identity.
    # Keep their existing per-region forecast checks.
    source = doc.get("features_manifest_sha256")
    if runs is not None and source is not None and runs.features_manifest_sha256 != source:
        raise ValueError("Step 9 used a different Step 5 extraction. Check the policy and model runs.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    final = out / f"national_{args.year}_{stamp}"
    work = final.with_suffix(".partial")
    work.mkdir(parents=True)
    results = {month_name(m): process(args, m, doc, runs, work) for m in args.months}
    count = sum(v["regions"] for v in results.values())
    if len(args.months) == 12 and count != 383:
        raise ValueError("Incomplete annual run")
    write(
        work / "manifest.json",
        dict(
            status="COMPLETE",
            format="wildfire-national-v1",
            year=args.year,
            stage="10A" if args.union_only else "10B",
            months=results,
            regions=count,
            regional_manifest_sha256=digest(args.policies_dir / "manifest.json"),
            features_manifest_sha256=runs.features_manifest_sha256 if paired else source,
            package_sha256=checksum(ROOT / "policies/package.json"),
            reference_comparison=args.compare,
            land_mask_applied=False,
            finished_utc=datetime.now(timezone.utc).isoformat(),
        ),
    )
    work.rename(final)
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", type=select_months, dest="months", default="all")
    parser.add_argument("--year", type=int)
    for option, description in (
        (
            "policies-dir",
            "Completed Step 9 run, including every region of each chosen month",
        ),
        ("activity-dir", "Step 7 run used in Step 9"),
        ("spatial-dir", "Matching Step 8 run"),
        ("features-dir", "Step 5 forecast or combined run with the matching grid"),
        ("panel", "Saved national input matrix for a single reference replay"),
        ("archive-run", "Original paired forecasts for a single month, on local disk"),
        (
            "model-outputs",
            "Local archive root, with the same layout as Step 9 archive mode",
        ),
    ):
        parser.add_argument("--" + option, type=Path, help=description)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/national"))
    parser.add_argument(
        "--october-version",
        choices=("auto", "v1", "v2", "v6"),
        default="auto",
        help="Default V6 for 2021–25, V2 for new October issues",
    )
    parser.add_argument("--union-only", action="store_true", help="Stop after Step 10A")
    parser.add_argument(
        "--save-panels", action="store_true", help="Save January–November ranks"
    )
    parser.add_argument(
        "--compare", action="store_true", help="Require exact saved ID matches"
    )
    parser.add_argument(
        "--check-assets", action="store_true", help="Check the offline package"
    )
    try:
        output = execute(parser.parse_args(argv))
    except (
        ValueError,
        RuntimeError,
        OSError,
        KeyError,
        ImportError,
        TypeError,
        ArithmeticError,
        IndexError,
        AssertionError,
        BadZipFile,
        EOFError,
    ) as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 1
    if output:
        print(f"COMPLETE  {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
