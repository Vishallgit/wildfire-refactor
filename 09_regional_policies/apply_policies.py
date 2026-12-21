"""Apply final regional selection rules without calibrating a policy or fitting a model."""

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from compare_release import reference_hashes, verify
from forecast_inputs import (STEP, ForecastRuns, campaign, frozen, production,
                             regions, select_months, verify_release)
from policy_context import prepare, write
from issue_settings import validate
from selection import block_ids, check_file, combine, digest, direct, read


def worker(job):
    """Keep the legacy module names and per-process outcome guards isolated."""
    cmd = [sys.executable, "-B", str(STEP / "runtime_worker.py")]
    call = subprocess.run(cmd, input=json.dumps(job, default=str, allow_nan=False).encode(),
                          stdout=subprocess.PIPE)
    if call.returncode:
        raise RuntimeError(f"Released selector failed for month {job['month']} (exit {call.returncode})")
    with np.load(io.BytesIO(call.stdout), allow_pickle=False) as results:
        labels = [name[:-2] for name in results.files if name.endswith("_0")]
        return {label: (results[label + "_0"], results[label + "_1"]) for label in labels}


def december(region, value, year, settings, archive, features, fit):
    from december_policy import archive_directory, load_features, required_features, select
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
    if stop is not None and (settings.get("year") != year or not settings.get("approval_reference")):
        raise ValueError("Use a year-specific, approved December region 24 stop")
    chosen = select(label, year, pool, columns, full_ids=ranked.ids,
                    logits=ranked.logits, approved_stop=stop)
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
            header = ["year", "month", "region", "global_block_id", "latitude", "longitude",
                      "spatial_logit", "spatial_rank"]
            if key == "combined":
                header.extend(["original_model", "regional_policy"])
                original = np.isin(ids, ranked.original)
                selected = np.isin(ids, policy)
            out.writerow(header)
            for j, (bid, k) in enumerate(zip(ids, indexes)):
                row, col = divmod(int(bid), 2250)
                record = [year, r.month, r.label, bid, f"{-44 + (row*4+1.5)*.005:.4f}",
                          f"{110 + (col*4+1.5)*.005:.4f}", float(ranked.logits[k]), ranks[k]]
                if key == "combined":
                    record.extend([int(original[j]), int(selected[j])])
                out.writerow(record)
    counts = {k: len(v) for k, v in snapshot.items()}
    if branches is not None:
        counts["overlap"] = len(ranked.original) + len(policy) - len(union)
    report = dict(year=year, month=r.month, region=r.label, region_index=r.index,
                  map_sha256=r.map_hash, geographic_blocks=len(ranked.ids),
                  activity_mean=ranked.mean, multiplier=ranked.multiplier, engine=method,
                  counts=counts, forecast_sha256=value.fingerprint, settings=settings,
                  reference_match=True if refs is not None else None,
                  files={name: digest(folder / name) for name in files})
    write(folder / "selection_summary.json", report)
    return dict(label=r.label, counts=counts, summary_sha256=digest(folder / "selection_summary.json"))


def _resolve(path):
    return Path(path).expanduser().resolve() if path is not None else None


def run_month(args, month, runs, options, work):
    selected = regions(month, args.region)
    scope = regions(month) if month in (9, 10, 11) and not args.candidates_only else selected
    year, models = args.year, args.model_outputs
    settings = options.get("settings", {})
    if not isinstance(settings, dict):
        raise ValueError("Expected monthly settings as an object")
    native = _resolve(options.get("run"))
    archive = None
    if args.archive:
        archive = native or campaign(models, month, year)
        if not archive.is_dir():
            raise FileNotFoundError(f"Missing original forecast directory {archive}")
        if month == 5 and year <= 2025:
            settings = {"may_mode": "replay", **settings}
    if args.check_assets:
        verify_release(models, month, scope)
        print(f"{month:02}  {len(scope)} policy identities verified", flush=True)
        return {}

    def get(r):
        return frozen(archive, year, r, settings) if archive else runs.load(r, settings)

    release = None
    if not args.candidates_only and month != 12 and (models is not None or month >= 9):
        verify_release(models, month, scope)
        release = production(models, month)
    if month == 12:
        verify_release(None, month, scope)

    def stage(r, value, temp, extra=None):
        if archive:
            return value.fingerprint
        if release is None:
            raise ValueError("This selector needs the production policy assets under --model-outputs")
        return prepare(temp, release, r, year, value, native=native, features=args.features_dir,
                       fit=args.fit_dir, targets=args.targets_dir, extra=extra, settings=settings)

    results, joint = {}, None
    if month in (9, 10, 11) and not args.candidates_only:
        # Dependencies cross region boundaries. Preserve the released execution order
        # even if the user requested only one region's exported results.
        if not archive and year <= 2025:
            raise ValueError("Use --archive for the immutable September–November historical releases")
        with TemporaryDirectory(dir=args.scratch_dir) as tmp:
            temp = Path(tmp).resolve()
            pins, identities = {}, {}
            extra = None
            if month in (10, 11) and not (archive or native):
                if args.data_dir is None:
                    raise ValueError("Supply --data-dir for the additional pre-forecast fire history")
                from additional_history import prepare as history
                extra = history(args.data_dir, temp, month, year)
            for r in scope:
                value = get(r)
                pins[r.index] = stage(r, value, temp, extra)
                identities[r.label] = value.fingerprint
            joint = worker(dict(root=release, run=archive or temp, month=month, year=year,
                                pins=pins, settings=settings))
    refs = None
    for r in selected:
        print(f"{r.folder}  region {r.label}", flush=True)
        value = get(r)
        ranked = value.ranking
        if args.candidates_only:
            branches, method = None, "candidates_only"
        elif joint is not None:
            if identities[r.label] != value.fingerprint:
                raise ValueError("Forecast changed during monthly policy selection")
            branches, method = joint[r.label], "monthly_release"
        elif month == 12:
            branches = december(r, value, year, settings, archive, args.features_dir, args.fit_dir)
            method = "compiled_december"
        else:
            chosen = direct(month, r.label, year, ranked)
            if chosen is not None:
                branches, method = (ranked.original, chosen), "released_rank_rule"
            else:
                keep = month == 6 and r.index in range(13, 18) and args.save_june_run and not archive
                context = nullcontext(args.save_june_run) if keep else TemporaryDirectory(dir=args.scratch_dir)
                with context as tmp:
                    temp = Path(tmp).resolve()
                    pin = stage(r, value, temp)
                    branches = worker(dict(root=release, run=archive or temp, month=month, year=year,
                                           region=r.index, label=r.label, pin=pin,
                                           settings=settings))[r.label]
                method = "regional_release"
        if args.compare and refs is None:
            refs = reference_hashes(models, archive, month, year)
        results[r.folder.as_posix()] = export(work / r.folder, r, year, value,
                                               branches, method, refs, settings)
    return results


def execute(args):
    for key in ("output_dir", "model_outputs", "features_dir", "fit_dir", "targets_dir", "data_dir",
                "scratch_dir", "activity_dir", "spatial_dir", "save_june_run"):
        setattr(args, key, _resolve(getattr(args, key)))
    if not __debug__:
        raise ValueError("Run with Python assertions enabled")
    if args.region is not None and len(args.months) != 1:
        raise ValueError("Choose one month when using --region")
    if args.compare and (not args.archive or args.candidates_only or args.check_assets):
        raise ValueError("--compare requires a full --archive selection")
    if args.archive and (args.activity_dir or args.spatial_dir):
        raise ValueError("Choose one forecast source")
    if args.save_june_run and (args.archive or args.candidates_only or args.check_assets or 6 not in args.months):
        raise ValueError("--save-june-run is only for new June issues")
    if (args.archive or args.check_assets) and not args.model_outputs:
        raise ValueError("Supply --model-outputs for the external release tree")
    config = read(args.config) if args.config else {}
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
        if args.archive and m == 6:
            continue  # Native rolling history is referenced by the original receipt.
        validate(m, args.region, args.year, args.model_outputs, options.get(str(m), {}),
                 args.candidates_only)
    runs = None if args.archive else ForecastRuns(args.activity_dir, args.spatial_dir, args.year)
    inputs = [args.activity_dir, args.spatial_dir, args.features_dir, args.fit_dir,
              args.targets_dir, args.model_outputs, args.data_dir]
    inputs.extend(_resolve(entry.get("run")) for entry in config.get("months", {}).values())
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
    write(work / "manifest.json", dict(status="COMPLETE", format="wildfire-regional-v1",
          stage=kind, year=args.year, regions=results, reference_comparison=args.compare,
          registry_sha256=digest(STEP / "policies/registry.json"),
          finished_utc=datetime.now(timezone.utc).isoformat()))
    work.rename(final)
    return final


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--month", type=select_months, dest="months", required=True)
    p.add_argument("--year", type=int, help="Target year, omitted only for --check-assets")
    p.add_argument("--region", help="Exact external label. Omit for the full month.")
    for name, help_text in (
        ("model-outputs", "Trusted mounted model_outputs containing the final monthly releases"),
        ("activity-dir", "Step 7 forecast or combined run"),
        ("spatial-dir", "Step 8 forecast or combined run"),
        ("features-dir", "Step 5 combined extraction (December also accepts forecast only)"),
        ("targets-dir", "Step 4 historical target run for recurrence features"),
        ("data-dir", "Step 4 input_data root for October and November recurrence history"),
        ("fit-dir", "Step 6 spatial or combined fit"),
        ("config", "Annual JSON with monthly settings and optional campaign directories"),
        ("save-june-run", "New permanent directory for June 13–17 rolling policy inputs"),
        ("scratch-dir", "Existing local scratch directory for temporary regional inputs")):
        p.add_argument("--" + name, type=Path, help=help_text)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/regional_policies"))
    p.add_argument("--archive", action="store_true", help="Run on the original pre-outcome forecast files")
    p.add_argument("--check-assets", action="store_true", help="Verify policy identities only")
    p.add_argument("--compare", action="store_true", help="Compare both sets of IDs with published alerts")
    p.add_argument("--candidates-only", action="store_true", help="Stop after original and expanded lists")
    try:
        output = execute(p.parse_args(argv))
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, IndexError, TypeError, OSError, RuntimeError, ImportError,
            AssertionError, ArithmeticError, BadZipFile) as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 1
    if output is not None:
        print(f"COMPLETE  {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
