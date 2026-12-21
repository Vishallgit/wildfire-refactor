"""Train independent spatial models for one region, a month or the full year."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import pickle
import sys
from zipfile import BadZipFile

try:
    import numpy as np
    import torch
    from spatial_inputs import Inputs, digest, read_json, select_months
    from spatial_training import RECIPE, TrainingIndex, configure, train
    from checkpoint_manager import fingerprint, load_checkpoint, save_json, tensor_hash
    from spatial_transformer import BlockFireModel
    from spatial_prediction import FINAL, FLAGS, checked_record, forecast
except ImportError as exc:
    sys.exit(f"{exc}\nKeep Steps 1–8 together and install 08_spatial_model/requirements.txt")


FORMAT = "wildfire-spatial-v1"
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, ArithmeticError,
          EOFError, BadZipFile, pickle.UnpicklingError)


def start(inputs, kind, plan, output_dir, resume_dir, scratch_dir, extra=()):
    roots = inputs.paths + list(extra)
    if scratch_dir is not None:
        scratch = Path(scratch_dir).expanduser().resolve()
        if not scratch.is_dir() or any(scratch.is_relative_to(p) for p in roots):
            raise ValueError("Choose an existing scratch directory outside the input runs")
    else:
        scratch = None
    prefix = f"{kind}_{inputs.year}_"
    if resume_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        work = Path(output_dir).expanduser().resolve() / (prefix + stamp + ".partial")
    else:
        work = Path(resume_dir).expanduser().resolve()
    if any(work.is_relative_to(p) for p in roots) or work.with_suffix("").exists():
        raise ValueError("Choose a new output location outside all source runs")
    if resume_dir is None:
        work.mkdir(parents=True, exist_ok=False)
        save_json(work / "RUN.json", plan)
    elif (work.suffix != ".partial" or not work.name.startswith(prefix)
          or read_json(work / "RUN.json") != plan):
        raise ValueError("Resume needs the same incomplete run, input files, settings and selection")
    print(f"Working directory  {work}", flush=True)
    return work, scratch


def complete(work, inputs, plan, records):
    inputs.check_unchanged()
    final = work.with_suffix("")
    report = dict(**plan, regions=records, finished_utc=datetime.now(timezone.utc).isoformat(),
                  status="COMPLETE")
    save_json(work / "manifest.json", report)
    work.rename(final)
    return final


def run_plan(inputs, device):
    return dict(forecast_year=inputs.year, inputs=inputs.source, device=device,
                precision="BF16 mixed, FP32 logits" if device == "cuda" else "FP32",
                versions=dict(torch=str(torch.__version__), numpy=np.__version__),
                selections=[r.folder.as_posix() for r in inputs.regions])


def fit_region(folder, data, index, identity, device):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "TRAINING_INDEX_RECEIPT.json"
    if path.exists() and read_json(path)["identity"] != identity:
        raise ValueError(f"Training observations or inputs changed for {data.region.folder}")
    save_json(path, dict(identity=identity, **index.receipt))
    stats = train(folder, data, index, identity, device)
    # Verify that the saved forecast checkpoint contains the exact final tensors.
    check = BlockFireModel(data.vocab_sizes)
    checkpoint = load_checkpoint(folder / FINAL, identity)
    check.load_state_dict(checkpoint["model"])
    if tensor_hash(check) != stats["final_sha256"] or checkpoint["pass_number"] != stats["passes"]:
        raise ValueError("Final checkpoint verification failed")
    record = dict(status="SPATIAL_MODEL_FITTED", identity=identity, binding=data.binding,
                  checkpoint=FINAL, weights_sha256=digest(folder / FINAL), **stats)
    save_json(folder / "FITTED.json", record)
    return record


def completed_forecast(folder, data, record):
    path = folder / "RAW_FORECAST_FROZEN.json"
    if not path.exists():
        return None
    result = read_json(path)
    if result["binding"] != data.binding or result["weights_sha256"] != record["weights_sha256"]:
        raise ValueError("Previously completed spatial forecast changed")
    for name in ("raw_logits", "global_block_id", *FLAGS):
        if digest(folder / f"{name}.npy") != result["files"][f"{name}.npy"]:
            raise ValueError(f"Previously completed forecast has changed in {folder}")
    return digest(path)


def train_spatial(targets_dir, features_dir, fit_dir, months, *, region=None, plan_only=False,
                  device="cuda", output_dir=Path("outputs/spatial"), resume_dir=None,
                  scratch_dir=None):
    inputs = Inputs(features_dir, fit_dir, months, region, targets_dir, plan_only=plan_only)
    plan = dict(**run_plan(inputs, device), format=FORMAT, recipe=RECIPE)
    if not plan_only:
        configure(device)
        work, scratch = start(inputs, "spatial", plan, output_dir, resume_dir, scratch_dir)
    records = {}
    peak = 0
    for i, r in enumerate(inputs.regions, 1):
        data = inputs.region(r)
        index = TrainingIndex(data)
        peak = max(peak, data.cache_bytes)
        print(f"{i}/{len(inputs.regions)}  {r.folder}  label {r.label}  {r.size:,} blocks  "
              f"{index.population:,} supervised examples  {len(index.graph.cores):,} tiles  "
              f"{data.cache_bytes / 1e9:.3f} GB scratch", flush=True)
        if plan_only:
            continue
        folder = work / r.folder
        identity = fingerprint([plan, data.binding, index.receipt])
        fitted = folder / "FITTED.json"
        record = checked_record(folder, data, identity) if fitted.exists() else None
        predict = inputs.run.mode == "both"
        frozen = completed_forecast(folder, data, record) if predict and record else None
        if record is None or (predict and not frozen):
            with data.cache(scratch):
                if record is None:
                    record = fit_region(folder, data, index, identity, device)
                if predict:
                    frozen = forecast(folder, folder, data, record, device)
        entry = dict(label=r.label, fitted_sha256=digest(fitted))
        if predict:
            entry["forecast_sha256"] = frozen
        records[r.folder.as_posix()] = entry
    if plan_only:
        inputs.check_unchanged()
        print(f"Plan verified. Peak scratch {peak / 1e9:.3f} GB. No models trained or outputs created.")
        return None
    return complete(work, inputs, plan, records)


def common_options(parser):
    parser.add_argument("--features-dir", required=True, type=Path, help="Step 5 extraction")
    parser.add_argument("--fit-dir", required=True, type=Path, help="Step 6 spatial or combined fit")
    parser.add_argument("--month", dest="months", required=True, type=select_months,
                        help="Month number, abbreviation, full name or all")
    parser.add_argument("--region", help="Exact region label, for example December 10.0")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="CUDA with BF16 for production, CPU for small tests")
    parser.add_argument("--scratch-dir", type=Path, help="Local temporary disk, defaults to system temp")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output-dir", type=Path, default=Path("outputs/spatial"))
    group.add_argument("--resume-dir", type=Path, help="Previous incomplete .partial folder")


def run_command(parser, function, argv):
    options = vars(parser.parse_args(argv))
    if options["region"] is not None and len(options["months"]) != 1:
        parser.error("Choose one month when specifying a region")
    if options.get("plan_only") and options["resume_dir"]:
        parser.error("--plan-only and --resume-dir cannot be combined")
    try:
        result = function(**options)
    except KeyboardInterrupt:
        print("Interrupted. Resume from the last completed checkpoint.", file=sys.stderr)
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
    parser.add_argument("--targets-dir", required=True, type=Path, help="Step 4 historical targets")
    parser.add_argument("--plan-only", action="store_true", help="Check inputs without training")
    return run_command(parser, train_spatial, argv)


if __name__ == "__main__":
    sys.exit(main())
