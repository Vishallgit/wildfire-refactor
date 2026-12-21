"""Train one regional activity model, a month or all 383 month-region pairs."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import pickle
import sys
from zipfile import BadZipFile

try:
    import numpy as np
    import scipy
    import torch
    from activity_inputs import Inputs, digest, read_json, select_months
    from checkpoint_manager import fingerprint, save_json, save_rows
    from training_engine import RECIPE, train
    from evaluation import checked_record, forecast, summary_row
except ImportError as exc:
    sys.exit(f"{exc}\nKeep Steps 1–7 together and install 07_activity_model/requirements.txt")


FORMAT = "wildfire-activity-v1"
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, ArithmeticError,
          EOFError, BadZipFile, pickle.UnpicklingError)


def begin(parent, sources, kind, year):
    parent = Path(parent).expanduser().resolve()
    if any(parent.is_relative_to(p) for p in sources):
        raise ValueError("Use an output directory outside all input runs")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    final = parent / f"{kind}_{year}_{stamp}"
    work = final.with_suffix(".partial")
    work.mkdir(parents=True, exist_ok=False)
    return work, final


def complete(work, final, inputs, report, forecasts):
    inputs.check_unchanged()
    if forecasts:
        save_rows(work / "activity_forecasts.csv", forecasts)
    report.update(status="COMPLETE", finished_utc=datetime.now(timezone.utc).isoformat())
    save_json(work / "manifest.json", report)
    work.rename(final)
    return final


def _resume(directory, plan, inputs):
    work = Path(directory).expanduser().resolve()
    if (work.suffix != ".partial" or not work.name.startswith(f"activity_{inputs.year}_")
            or work.with_suffix("").exists() or any(work.is_relative_to(p) for p in inputs.paths)
            or read_json(work / "RUN.json") != plan):
        raise ValueError("Resume requires the same incomplete activity run, inputs and selection")
    return work, work.with_suffix("")


def _fit(folder, data, batch, plan):
    folder.mkdir(parents=True, exist_ok=True)
    labels = batch.labels
    identity = fingerprint([plan, data.binding, batch.identity()])
    if (folder / "FITTED.json").exists():
        return checked_record(folder, data, identity)
    if (folder / "TRAINING_INDEX_RECEIPT.json").exists():
        if read_json(folder / "TRAINING_INDEX_RECEIPT.json")["identity"] != identity:
            raise ValueError(f"Training inputs changed for {data.region.folder}")
    training_end = (data.parent.year - 1) * 100 + data.region.month
    index = dict(identity=identity, forecast_vintage=data.parent.year, N=labels.N,
                 target_months=sorted(labels.targets + labels.excluded),
                 consumed_exact_count_months=labels.targets, excluded_incomplete_count_months=labels.excluded,
                 support_sha256=labels.support_sha256, one_record_per_target_month=True, equal_weight=True)
    save_json(folder / "TRAINING_INDEX_RECEIPT.json", index)
    save_rows(folder / "training_count_support.csv", labels.rows)
    stats = train(folder, batch, identity)
    record = dict(status="ACTIVITY_MODEL_FITTED", binding=data.binding, identity=identity,
                  training_end=training_end, last_observed_target=labels.targets[-1], N=labels.N,
                  weights_sha256=digest(folder / "activity.pt"), **stats)
    save_json(folder / "FITTED.json", record)
    return record


def train_activity(targets_dir, features_dir, fit_dir, months, *, region=None, plan_only=False,
                   output_dir=Path("outputs/activity"), resume_dir=None):
    inputs = Inputs(features_dir, fit_dir, months, region, targets_dir)
    plan = dict(format=FORMAT, forecast_year=inputs.year, recipe=RECIPE, input_hashes=inputs.source,
                versions=dict(numpy=np.__version__, scipy=scipy.__version__, torch=str(torch.__version__)),
                selections=[r.folder.as_posix() for r in inputs.regions])
    records, forecasts = {}, []
    if not plan_only:
        if resume_dir is None:
            work, final = begin(output_dir, inputs.paths, "activity", inputs.year)
            save_json(work / "RUN.json", plan)
        else:
            work, final = _resume(resume_dir, plan, inputs)
        print(f"Working directory  {work}", flush=True)
    for i, r in enumerate(inputs.regions, 1):
        data = inputs.region(r)
        batch = data.training()
        print(f"{i}/{len(inputs.regions)}  {r.folder}  label {r.label}  "
              f"{len(batch.labels.targets)} complete years, {len(batch.labels.excluded)} excluded, "
              f"{batch.labels.N:,} supported blocks", flush=True)
        if plan_only:
            if inputs.run.mode == "both":
                data.window(inputs.year)
            continue
        folder = work / r.folder
        record = _fit(folder, data, batch, plan)
        entry = dict(label=r.label, fitted_sha256=digest(folder / "FITTED.json"))
        if inputs.run.mode == "both":
            result = forecast(folder, data, record)
            save_json(folder / "FORECAST.json", result)
            entry["forecast_sha256"] = digest(folder / "FORECAST.json")
            forecasts.append(summary_row(result))
        records[r.folder.as_posix()] = entry
    if plan_only:
        inputs.check_unchanged()
        print("Plan verified. No models trained or outputs created.")
        return None
    return complete(work, final, inputs, dict(**plan, regions=records), forecasts)


def common_options(parser):
    parser.add_argument("--features-dir", required=True, type=Path, help="Step 5 run")
    parser.add_argument("--fit-dir", required=True, type=Path, help="Step 6 activity or combined fit")
    parser.add_argument("--month", dest="months", type=select_months, required=True,
                        help="Month name, abbreviation, number or all")
    parser.add_argument("--region", help="One exact label such as 10.0 or 10.1 in December")


def run_command(parser, function, argv):
    options = vars(parser.parse_args(argv))
    if options["region"] is not None and len(options["months"]) != 1:
        parser.error("Choose one month when specifying a region")
    try:
        result = function(**options)
    except KeyboardInterrupt:
        if "model_dir" in options:
            message = "Run prediction again to create a fresh forecast directory."
        elif options.get("plan_only"):
            message = "Run the plan again."
        else:
            message = "A partial training directory can be resumed."
        print(f"Interrupted. {message}", file=sys.stderr)
        return 130
    except ERRORS as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 1
    if result is not None:
        print(f"COMPLETE  {result}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument("--targets-dir", required=True, type=Path, help="Step 4 historical run")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output-dir", type=Path, default=Path("outputs/activity"))
    group.add_argument("--resume-dir", type=Path, help="Interrupted activity_*.partial directory")
    group.add_argument("--plan-only", action="store_true", help="Check inputs and list training examples")
    return run_command(parser, train_activity, argv)


if __name__ == "__main__":
    sys.exit(main())
