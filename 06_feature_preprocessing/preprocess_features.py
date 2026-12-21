"""Fit regional normalisers and apply them to the 12 monthly wildfire models."""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys
from zipfile import BadZipFile

try:
    import numpy as np
    from preprocessing_inputs import (FeatureRun, completed, digest, read_json, select_months,
                                      source_dates, windows, write_json)
    from feature_integrity import feature_hashes, file_state
    from activity_preprocessing import ActivityIndex
    from spatial_preprocessing import BYTES_PER_BLOCK, fit_spatial, spatial_transform
except ImportError as exc:
    sys.exit(f"{exc}\nKeep Steps 1–6 together and install 06_feature_preprocessing/requirements.txt")


FORMAT = "wildfire-regional-preprocessing-v1"


def _activity(run, regions, workflow):
    if workflow == "spatial":
        return nullcontext(None)
    return ActivityIndex(run.root, {(r.month, r.label) for r in regions}, run.names["monthly"],
                         run.names["numeric_static"], run.names["categorical_static"])


def _start(parent, inputs, kind, year):
    parent = Path(parent).expanduser().resolve()
    if any(parent.is_relative_to(p) for p in inputs):
        raise ValueError("Choose an output directory outside the input and fit runs")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    final = parent / f"{kind}_{year}_{stamp}"
    work = final.with_suffix(".partial")
    work.mkdir(parents=True, exist_ok=False)
    print(f"Preparing {work}", flush=True)
    return work, final


def _complete(run, work, final, report):
    if digest(run.root / "manifest.json") != run.source_hash:
        raise ValueError("Step 5 manifest changed during processing")
    report.update(status="COMPLETE", features_manifest_sha256=run.source_hash,
                  finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(work / "manifest.json", report)
    work.rename(final)
    return final


def fit(features_dir, output_dir, months, *, region=None, workflow="both",
        batch_size=1024, plan_only=False):
    """Fit on the union of the training windows for each model month."""
    run = FeatureRun(features_dir)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Use a positive batch size")
    calendars = {m: run.training(m) for m in months}
    regions = run.select(months, region, workflow)
    size = sum(r.size for r in regions) * BYTES_PER_BLOCK if workflow != "activity" else 0
    print(f"{len(regions)} regions, {size / 1e9:.3f} GB of seasonal layers before compression")
    for m, dates in calendars.items():
        print(f"Month {m:02d}  {dates[0]} through {dates[-1]}  {len(dates)} distinct training months")
    if plan_only:
        print("Plan only. No predictor values read or output files created.")
        return None

    before = file_state(run.root, run.manifest, workflow)
    checksums = feature_hashes(run.root, run.manifest, workflow)
    work, final = _start(output_dir, [run.root], "fit", run.year)
    report = dict(format=FORMAT, forecast_year=run.year, workflow=workflow, fields=run.names,
                  feature_sha256=checksums, uncompressed_seasonal_bytes=size, regions={})
    with _activity(run, regions, workflow) as summaries:
        for i, r in enumerate(regions, 1):
            print(f"Fitting {i}/{len(regions)}  {r.folder}  label {r.label}", flush=True)
            directory = work / r.folder
            directory.mkdir(parents=True)
            dates = calendars[r.month]
            receipt = dict(format=FORMAT, region=r.identity, source_months=dates, workflow=workflow)
            if summaries is not None:
                summaries.fit(r.month, r.label, dates, directory)
            if workflow != "activity":
                receipt["spatial"] = fit_spatial(run, r, dates, directory, batch_size)
            receipt["files"] = {p.name: digest(p) for p in sorted(directory.iterdir())}
            record = directory / "FIT_RECEIPT.json"
            write_json(record, receipt)
            report["regions"][r.folder.as_posix()] = digest(record)
    if file_state(run.root, run.manifest, workflow) != before:
        raise ValueError("Step 5 feature files changed during fit")
    return _complete(run, work, final, report)


class FrozenFit:
    """Check the fit identity and all saved parameters before applying a region."""

    def __init__(self, directory, run):
        self.root, meta = completed(directory)
        self.sha = digest(self.root / "manifest.json")
        if (meta.get("format") != FORMAT or meta["forecast_year"] != run.year
                or meta["fields"] != run.names):
            raise ValueError("Fit year or predictor register differs from Step 5")
        self.workflow = meta["workflow"]
        self.regions = meta["regions"]
        self.source_hash = meta["features_manifest_sha256"]
        self.feature_sha256 = meta.get("feature_sha256")

    def verify_features(self, run, workflow, *, training=False, plan_only=False):
        """Bind training to the fit, while allowing a distinct forecast extraction."""
        same_source = self.source_hash == run.source_hash
        if training and not same_source:
            raise ValueError("Train with the same Step 5 extraction used to fit Step 6")
        if training and not isinstance(self.feature_sha256, dict):
            raise ValueError("Missing feature checksums. Refit Step 6 with trusted Step 5 files before training")
        if plan_only:
            return
        expected = self.feature_sha256 if same_source else None
        if expected is not None and not isinstance(expected, dict):
            raise ValueError("Invalid Step 6 feature checksums")
        return feature_hashes(run.root, run.manifest, workflow, fitted=expected)

    def verify(self, r, *, activity_only=False, spatial_only=False):
        """Verify one workflow independently when consuming a combined fit."""
        if activity_only and spatial_only:
            raise ValueError("Select one workflow or verify the whole fit")
        if activity_only and self.workflow == "spatial":
            raise ValueError("An activity or combined Step 6 fit is required")
        if spatial_only and self.workflow == "activity":
            raise ValueError("A spatial or combined Step 6 fit is required")
        folder = self.root / r.folder
        path = folder / "FIT_RECEIPT.json"
        if self.regions.get(r.folder.as_posix()) is None:
            raise ValueError(f"Fit has no record for {r.folder}")
        if digest(path) != self.regions[r.folder.as_posix()]:
            raise ValueError(f"Changed fit receipt for {r.folder}")
        receipt = read_json(path)
        dates = source_dates(windows(r.month, r.identity["forecast_year"], "train"))
        identity = receipt["region"].copy()
        if spatial_only and self.workflow == "both" and "initial_sha256" not in r.identity:
            # A spatial-only Step 5 selection has no activity support, even
            # when Step 6 fitted both models using the same regional geometry.
            identity.pop("initial_sha256")
        if (receipt["format"] != FORMAT or identity != r.identity
                or receipt["source_months"] != dates or receipt["workflow"] != self.workflow):
            raise ValueError(f"Incompatible map, membership, support or training dates in {r.folder}")
        required = set()
        if self.workflow != "spatial":
            required.update(("PREPROCESSING_RECEIPT.json", "preprocessing.npz"))
        if self.workflow != "activity":
            required.update(("absolute_mean.npy", "absolute_scale.npy", "numeric_mean.npy",
                             "numeric_scale.npy", "seasonal.nc", "regional_statistics.npy"))
        if set(receipt["files"]) != required:
            raise ValueError(f"Incomplete fit for {r.folder}")
        activity_files = {"PREPROCESSING_RECEIPT.json", "preprocessing.npz"}
        if activity_only:
            required = activity_files
        elif spatial_only:
            required -= activity_files
        for name in required:
            if digest(folder / name) != receipt["files"][name]:
                raise ValueError(f"Changed fitted file {r.folder / name}")
        return receipt


@dataclass
class PreparedRegion:
    """Optional activity arrays and an on-demand spatial reader for one target."""

    activity: dict | None
    spatial: object | None
    months: list[int]
    target: int


@contextmanager
def _open(run, frozen, r, year, summaries):
    dates = run.window(r.month, year)
    receipt = frozen.verify(r)
    folder = frozen.root / r.folder
    activity = None
    if summaries is not None:
        activity = summaries.transform(r.month, r.label, dates, folder)
    spatial = (spatial_transform(run, r, year, folder, receipt)
               if frozen.workflow != "activity" else nullcontext(None))
    with spatial as reader:
        yield PreparedRegion(activity, reader, dates, year * 100 + r.month)


@contextmanager
def prepared_region(features_dir, fit_dir, month, label, target_year=None):
    """Open one region for repeated model-ready batches without writing extra datasets."""
    run = FeatureRun(features_dir)
    frozen = FrozenFit(fit_dir, run)
    year = run.year if target_year is None else target_year
    run.window(month, year)
    if not isinstance(label, str) or not label:
        raise ValueError("Provide one external region label as a string")
    r, = run.select([month], label, frozen.workflow)
    with _activity(run, [r], frozen.workflow) as summaries:
        with _open(run, frozen, r, year, summaries) as ready:
            yield ready


def transform(features_dir, fit_dir, output_dir, months, *, region=None, target_year=None,
              batch_size=1024, export_batches=False):
    """Check every transformed batch. Only materialise the large spatial tensors on request."""
    run = FeatureRun(features_dir)
    frozen = FrozenFit(fit_dir, run)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Use a positive batch size")
    year = run.year if target_year is None else target_year
    for m in months:
        run.window(m, year)
    regions = run.select(months, region, frozen.workflow)
    if export_batches and frozen.workflow == "activity":
        raise ValueError("A spatial fit is required to export spatial batches")
    frozen.verify_features(run, frozen.workflow)
    work, final = _start(output_dir, [run.root, frozen.root], "transform", year)
    report = dict(forecast_year=run.year, target_year=year, workflow=frozen.workflow,
                  fit_manifest_sha256=frozen.sha, export_batches=export_batches, regions={})
    with _activity(run, regions, frozen.workflow) as summaries:
        for i, r in enumerate(regions, 1):
            print(f"Transforming {i}/{len(regions)}  {r.folder}  label {r.label}", flush=True)
            folder = work / r.folder
            folder.mkdir(parents=True)
            with _open(run, frozen, r, year, summaries) as data:
                row = dict(label=r.label, target=data.target, months=data.months)
                if data.activity is not None:
                    np.savez_compressed(folder / "activity.npz", **data.activity,
                                        months=data.months, target=data.target,
                                        calendar=np.array(data.months) % 100 - 1,
                                        target_index=r.month - 1)
                    row["activity_shape"] = list(data.activity["activity"].shape)
                if data.spatial is not None:
                    count = members = observations = 0
                    for start in range(0, r.size, batch_size):
                        stop = min(r.size, start + batch_size)
                        batch = data.spatial.batch(start, stop)
                        members += int(batch["member"].sum())
                        observations += int(batch["valid"].sum())
                        count += len(batch["global_block_id"])
                        if export_batches:
                            np.savez_compressed(folder / f"spatial_{start:08d}.npz", **batch)
                        del batch
                    if count != r.size:
                        raise ValueError("Incomplete spatial transformation")
                    row.update(fragments=count, member_cells=members, valid_monthly_values=observations)
                report["regions"][r.folder.as_posix()] = row
    if digest(frozen.root / "manifest.json") != frozen.sha:
        raise ValueError("Fit manifest changed during transformation")
    return _complete(run, work, final, report)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit", help="Estimate regional statistics using training dates only")
    apply = commands.add_parser("transform", help="Apply one completed fit to a target year")
    for parser in (train, apply):
        parser.add_argument("--features-dir", type=Path, required=True, help="Completed Step 5 run")
        parser.add_argument("--month", dest="months", type=select_months, required=True,
                            help="Month name, abbreviation, number or all")
        parser.add_argument("--region", help="One exact region label within a single month")
        parser.add_argument("--batch-size", type=int, default=1024, help="Regional fragments per batch")
        parser.add_argument("--output-dir", type=Path, default=Path("outputs/preprocessing"))
    train.add_argument("--workflow", choices=("both", "spatial", "activity"), default="both")
    train.add_argument("--plan-only", action="store_true", help="Check dates and estimate layer size")
    apply.add_argument("--fit-dir", type=Path, required=True, help="Completed Step 6 fit")
    apply.add_argument("--target-year", type=int, help="Historical training year or default forecast year")
    apply.add_argument("--export-batches", action="store_true",
                       help="Also save spatial arrays. This can require substantial storage")
    args = vars(cli.parse_args(argv))
    command = args.pop("command")
    if args["batch_size"] < 1 or (args["region"] is not None and len(args["months"]) != 1):
        cli.error("Use a positive batch size and choose one month when specifying a region")
    try:
        result = (fit if command == "fit" else transform)(**args)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, ArithmeticError,
            EOFError, BadZipFile) as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 1
    if result is not None:
        print(f"COMPLETE  {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
