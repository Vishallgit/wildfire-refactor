"""Apply the fixed regional policies to matching activity and spatial forecasts."""

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
from compare_release import reference_hashes, verify
from forecast_inputs import (
    STEP,
    ForecastRuns,
    campaign,
    frozen,
    production,
    regions,
    select_months,
)
from issue_settings import validate
from policy_context import seasonal, write
from selection import block_ids, check_file, combine, digest, direct, read


def december(region, value, year, settings, archive, features, fit):
    from december_policy import (
        archive_directory,
        load_features,
        required_features,
        select,
    )

    label, ranked = region.label, value.ranking
    pool = ranked.candidates
    if not required_features(label):
        columns = {}
    elif archive:
        directory = archive_directory(archive, label)
        columns = load_features(directory / "POLICY_FEATURES.npz", pool)
    else:
        if features is None or fit is None:
            raise ValueError("December policies require --features-dir and --fit-dir")
        check_file(fit / region.folder / "FIT_RECEIPT.json", value.fit_sha)
        from december_features import build

        columns = build(features, fit, label, year, pool, full_ids=ranked.ids)
    stop = settings.get("region24_stop") if label == "24" else None
    if stop is not None and (
        settings.get("year") != year or not settings.get("approval_reference")
    ):
        raise ValueError("Use a year-specific, approved December region 24 stop")
    chosen = select(
        label,
        year,
        pool,
        columns,
        full_ids=ranked.ids,
        logits=ranked.logits,
        approved_stop=stop,
    )
    return ranked.original, chosen


def export(folder, r, year, value, branches, method, refs, settings):
    """Keep ranked branch IDs and write an auditable union with both membership flags."""
    ranked = value.ranking
    folder.mkdir(parents=True, exist_ok=False)
    snapshot = {"original": ranked.original, "candidates": ranked.candidates}
    if branches is not None:
        model, policy = branches
        policy = block_ids(policy)
        union = combine(ranked, model, policy, r.month, r.label)
        if refs is not None:
            verify(refs, r.label, model, policy)
        snapshot.update(policy=policy, combined=union)
    np.savez_compressed(folder / "selections.npz", **snapshot)
    files = ["selections.npz"]
    # Canonical block centres, even for a partial geographic fragment.
    positions = np.argsort(ranked.ids)
    ranks = np.empty(len(positions), np.int64)
    ranks[ranked.order] = np.arange(1, len(positions) + 1)
    for key in ("original", "candidates", "policy", "combined"):
        if key not in snapshot:
            continue
        ids = snapshot[key]
        indexes = positions[np.searchsorted(ranked.ids[positions], ids)]
        name = key + ".csv"
        files.append(name)
        with (folder / name).open("x", encoding="utf-8", newline="") as stream:
            out = csv.writer(stream)
            header = [
                "year",
                "month",
                "region",
                "global_block_id",
                "latitude",
                "longitude",
                "spatial_logit",
                "spatial_rank",
            ]
            if key == "combined":
                header.extend(["original_model", "regional_policy"])
                original = np.isin(ids, ranked.original)
                selected = np.isin(ids, policy)
            out.writerow(header)
            for j, (bid, k) in enumerate(zip(ids, indexes)):
                row, col = divmod(int(bid), 2250)
                record = [
                    year,
                    r.month,
                    r.label,
                    bid,
                    f"{-44 + (row * 4 + 1.5) * 0.005:.4f}",
                    f"{110 + (col * 4 + 1.5) * 0.005:.4f}",
                    float(ranked.logits[k]),
                    ranks[k],
                ]
                if key == "combined":
                    record.extend([int(original[j]), int(selected[j])])
                out.writerow(record)
    counts = {k: len(v) for k, v in snapshot.items()}
    if branches is not None:
        counts["overlap"] = len(ranked.original) + len(policy) - len(union)
    report = dict(
        year=year,
        month=r.month,
        region=r.label,
        region_index=r.index,
        map_sha256=r.map_hash,
        geographic_blocks=len(ranked.ids),
        activity_mean=ranked.mean,
        multiplier=ranked.multiplier,
        engine=method,
        counts=counts,
        forecast_sha256=value.fingerprint,
        settings=settings,
        reference_match=True if refs is not None else None,
        files={name: digest(folder / name) for name in files},
    )
    write(folder / "selection_summary.json", report)
    return dict(
        label=r.label,
        counts=counts,
        summary_sha256=digest(folder / "selection_summary.json"),
    )


def _resolve(path):
    return Path(path).expanduser().resolve() if path is not None else None


def run_month(args, month, runs, options, work):
    selected = regions(month, args.region)
    joint = month in (9, 10, 11) and not args.candidates_only
    scope = regions(month) if joint else selected
    year = args.year
    settings = options.get("settings", {})
    if args.check_assets:
        from policy_package import check_month

        check_month(month, scope)
        print(f"{month:02}  {len(scope)} policies checked")
        return {}
    if not args.candidates_only:
        from policy_package import check_month

        check_month(month, scope)
    archive = None
    if args.archive:
        archive = _resolve(options.get("run")) or campaign(
            args.model_outputs, month, year
        )
        if not archive.is_dir():
            raise FileNotFoundError(f"Missing archived forecast inputs {archive}")
    elif "run" in options:
        raise ValueError("The run override is only used in archive mode")

    def get(r):
        return frozen(archive, year, r, settings) if archive else runs.load(r, settings)

    def master_for(r, value, temp, extra=None):
        if not args.features_dir or not args.targets_dir:
            raise ValueError(
                "This policy needs --targets-dir and --features-dir from Steps 4 and 5"
            )
        from build_master import build

        master = temp / r.folder.name
        build(
            args.features_dir,
            args.targets_dir,
            month,
            r.label,
            year,
            value.ranking.ids,
            None,
            master,
            extra,
        )
        return master

    def regional(r, value):
        rank = value.ranking
        chosen = direct(month, r.label, year, rank)
        if chosen is not None:
            return (rank.original, chosen), "rank_rule"
        if month <= 3:
            import portable_early as module
        elif month <= 5:
            import portable_spring as module
        else:
            import portable_winter as module
        if archive and not args.features_dir and month in (4, 5, 6, 7, 8):
            result = module.archived(
                month, r.label, year, rank, production(args.model_outputs, month)
            )
            return (rank.original, result), "archived_predictors"
        if month <= 3:
            result = module.without_master(month, r.label, year, rank)
            if result is not None:
                return (rank.original, result), "score_rule"
        if (
            (month == 6 and r.index in (8, 12))
            or (month == 4 and r.index == 13)
            or (month == 5 and r.index in (5, 15, 16, 22, 24, 29))
        ):
            return (
                rank.original,
                module.select(month, r.label, year, rank, None, None, settings),
            ), "score_rule"
        if archive and not args.features_dir:
            raise FileNotFoundError(
                f"{r.folder} needs rebuilt forecast-time predictors. Supply Steps 4–6."
            )
        with TemporaryDirectory(dir=args.scratch_dir) as scratch:
            temp = Path(scratch)
            master = master_for(r, value, temp)
            stats = None
            if month == 1 or (month == 3 and r.index == 1):
                if archive:
                    stats = (
                        r.pair(archive, year) / "C/fits" / str(year) / "preprocessing"
                    )
                else:
                    if not args.fit_dir:
                        raise ValueError(
                            "Supply the matching Step 6 spatial fit using --fit-dir"
                        )
                    stats = temp / "statistics"
                    seasonal(args.fit_dir, r, year, value, stats)
            issue = settings
            if month == 6 and args.save_june_run:
                issue = dict(settings, save_context=str(args.save_june_run))
            result = module.select(month, r.label, year, rank, master, stats, issue)
        return (rank.original, result), "standalone"

    results = {}
    if joint:
        import portable_autumn

        with TemporaryDirectory(dir=args.scratch_dir) as tmp:
            temp = Path(tmp)
            extra = None
            if month in (10, 11) and (not archive or args.features_dir):
                from additional_history import prepare

                extra = prepare(args.data_dir, temp, month, year)
            values = {r.index: get(r) for r in scope}
            revised = month == 10 and args.october_version == "v2"
            matrices = {} if revised and year <= 2025 and args.region is None else None
            revision = dict(october_v2=revised, october_matrices=matrices)
            if archive and not args.features_dir:
                branches = portable_autumn.archived(
                    month,
                    year,
                    {i: v.ranking for i, v in values.items()},
                    production(args.model_outputs, month),
                    **revision,
                )
            else:
                context = {}
                for r in scope:
                    print(f"Preparing {r.folder}", flush=True)
                    value = values[r.index]
                    context[r.index] = dict(
                        ranking=value.ranking, master=master_for(r, value, temp, extra)
                    )
                branches = portable_autumn.select(
                    month, year, context, settings, **revision
                )
            if matrices is not None:
                for index in (3, 4):
                    columns = matrices[index]
                    if set(columns) != {"ids", "X", "names"} or any(
                        np.asarray(a).dtype.hasobject for a in columns.values()
                    ):
                        raise ValueError("Invalid October correction inputs")
                    np.savez_compressed(work / f"october_R{index:02}.npz", **columns)
    for r in selected:
        print(f"{r.folder}  region {r.label}", flush=True)
        value = values[r.index] if joint else get(r)
        if args.candidates_only:
            pair, method = None, "candidates_only"
        elif joint:
            pair, method = branches[r.label], "standalone_month"
        elif month == 12:
            pair = december(
                r, value, year, settings, archive, args.features_dir, args.fit_dir
            )
            method = "compiled_december"
        else:
            pair, method = regional(r, value)
        refs = (
            reference_hashes(month, year, october_v2=args.october_version == "v2")
            if args.compare
            else None
        )
        results[r.folder.as_posix()] = export(
            work / r.folder, r, year, value, pair, method, refs, settings
        )
    return results


def execute(args):
    for key in (
        "output_dir",
        "model_outputs",
        "features_dir",
        "fit_dir",
        "targets_dir",
        "data_dir",
        "scratch_dir",
        "activity_dir",
        "spatial_dir",
        "save_june_run",
    ):
        setattr(args, key, _resolve(getattr(args, key)))
    if not __debug__:
        raise ValueError("Run with Python assertions enabled")
    if args.october_version == "v1" and (
        10 not in args.months or (args.year is not None and args.year > 2025)
    ):
        raise ValueError("October V1 is available for historical replay only")
    if args.region is not None and len(args.months) != 1:
        raise ValueError("Choose one month when using --region")
    if args.compare and (args.candidates_only or args.check_assets):
        raise ValueError("--compare requires a full selection")
    if args.archive and (args.activity_dir or args.spatial_dir):
        raise ValueError("Choose one forecast source")
    if args.save_june_run and (
        args.archive
        or args.candidates_only
        or args.check_assets
        or 6 not in args.months
    ):
        raise ValueError("--save-june-run is only for new June issues")
    if args.archive and not args.model_outputs:
        raise ValueError("Supply --model-outputs for the external release tree")
    if args.model_outputs and not (args.archive or args.check_assets):
        raise ValueError("Use --model-outputs only for optional archive input")
    config = read(args.config) if args.config else {}
    if not isinstance(config, dict):
        raise ValueError("Expected a settings object")
    if not args.candidates_only:
        from policy_package import verify_files

        verify_files(args.months)
    if args.check_assets:
        for m in args.months:
            run_month(args, m, None, {}, None)
        return None
    if not args.year or not 2021 <= args.year <= 9999:
        raise ValueError("Supply the forecast --year (2021 or later)")
    if not args.archive and not (args.activity_dir and args.spatial_dir):
        raise ValueError("Supply --activity-dir and --spatial-dir, or use --archive")
    if config and config.get("year") != args.year:
        raise ValueError("Policy settings must match the forecast year")
    options = config.get("months", {})
    if not isinstance(options, dict) or set(options) - {str(m) for m in range(1, 13)}:
        raise ValueError("Use month keys 1 to 12 in the settings file")
    if any(not isinstance(item, dict) for item in options.values()):
        raise ValueError("Each month needs a settings object")
    for m in args.months:
        if args.archive and m == 6 and args.year <= 2025:
            continue
        validate(
            m, args.region, args.year, options.get(str(m), {}), args.candidates_only
        )
    runs = (
        None
        if args.archive
        else ForecastRuns(
            args.activity_dir, args.spatial_dir, args.year, features_dir=args.features_dir
        )
    )
    inputs = [
        args.activity_dir,
        args.spatial_dir,
        args.features_dir,
        args.fit_dir,
        args.targets_dir,
        args.model_outputs,
        args.data_dir,
    ]
    inputs.extend(
        _resolve(entry.get("run")) for entry in config.get("months", {}).values()
    )
    if any(args.output_dir.is_relative_to(p) for p in inputs if p is not None):
        raise ValueError("Keep policy outputs outside all input directories")
    if args.save_june_run:
        if any(args.save_june_run.is_relative_to(p) for p in inputs if p is not None):
            raise ValueError("Keep the new June campaign outside all inputs")
        args.save_june_run.mkdir(parents=True, exist_ok=False)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    kind = "candidates" if args.candidates_only else "policies"
    final = args.output_dir / f"{kind}_{args.year}_{stamp}"
    work = final.with_suffix(".partial")
    work.mkdir(parents=True)
    print(f"Working directory  {work}", flush=True)
    results = {}
    for month in args.months:
        options = config.get("months", {}).get(str(month), {})
        results.update(run_month(args, month, runs, options, work))
    if len(args.months) == 12 and len(results) != 383:
        raise ValueError("Incomplete annual selection")
    write(
        work / "manifest.json",
        dict(
            status="COMPLETE",
            format="wildfire-regional-v1",
            stage=kind,
            features_manifest_sha256=runs.features_manifest_sha256 if runs else None,
            year=args.year,
            october_version=args.october_version if 10 in args.months else None,
            october_inputs={
                p.name: digest(p) for p in sorted(work.glob("october_R*.npz"))
            },
            package_sha256=digest(STEP / "policies/package.json"),
            regions=results,
            reference_comparison=args.compare,
            registry_sha256=digest(STEP / "policies/registry.json"),
            finished_utc=datetime.now(timezone.utc).isoformat(),
        ),
    )
    work.rename(final)
    return final


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--month", type=select_months, dest="months", required=True)
    p.add_argument(
        "--year", type=int, help="Target year, omitted only for --check-assets"
    )
    p.add_argument("--region", help="Exact external label. Omit for the full month.")
    p.add_argument(
        "--october-version",
        choices=("v1", "v2"),
        default="v2",
        help="Use the revised production Region 3, or v1 for older October replays",
    )
    for name, help_text in (
        ("model-outputs", "Optional data root for --archive only"),
        ("activity-dir", "Step 7 forecast or combined run"),
        ("spatial-dir", "Step 8 forecast or combined run"),
        (
            "features-dir",
            "Step 5 combined extraction (December also accepts forecast only)",
        ),
        ("targets-dir", "Step 4 historical target run for recurrence features"),
        (
            "data-dir",
            "Step 4 input_data root for October and November recurrence history",
        ),
        ("fit-dir", "Step 6 spatial or combined fit"),
        (
            "config",
            "Annual JSON with monthly settings and optional archive directories",
        ),
        ("save-june-run", "New permanent directory for June 13–17 scoring matrices"),
        (
            "scratch-dir",
            "Existing local scratch directory for temporary regional inputs",
        ),
    ):
        p.add_argument("--" + name, type=Path, help=help_text)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/regional_policies"))
    p.add_argument(
        "--archive",
        action="store_true",
        help="Run on the original pre-outcome forecast files",
    )
    p.add_argument(
        "--check-assets", action="store_true", help="Verify policy identities only"
    )
    p.add_argument(
        "--compare",
        action="store_true",
        help="Compare both sets of IDs with published alerts",
    )
    p.add_argument(
        "--candidates-only",
        action="store_true",
        help="Stop after original and expanded lists",
    )
    try:
        output = execute(p.parse_args(argv))
    except KeyboardInterrupt:
        return 130
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        OSError,
        RuntimeError,
        ImportError,
        AssertionError,
        ArithmeticError,
        BadZipFile,
    ) as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 1
    if output is not None:
        print(f"COMPLETE  {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
