"""Apply trained regional spatial weights to a forecast window without fire targets."""

import argparse
from pathlib import Path
import sys

from train_spatial import (FORMAT, common_options, complete, completed_forecast, run_command,
                           run_plan, start)
from preprocessing_inputs import completed
from spatial_inputs import Inputs, digest
from spatial_prediction import checked_record, forecast
from spatial_training import configure


def predict_spatial(features_dir, fit_dir, model_dir, months, *, region=None,
                    device="cuda", output_dir=Path("outputs/spatial"), resume_dir=None,
                    scratch_dir=None):
    root, trained = completed(model_dir)
    inputs = Inputs(features_dir, fit_dir, months, region)
    if trained.get("format") != FORMAT or trained["forecast_year"] != inputs.year:
        raise ValueError("Use a completed Step 8 training run for this forecast year")
    configure(device)
    plan = dict(**run_plan(inputs, device), format="wildfire-spatial-forecast-v1",
                training_manifest_sha256=digest(root / "manifest.json"))
    work, scratch = start(inputs, "forecast", plan, output_dir, resume_dir, scratch_dir, [root])
    records = {}
    for i, r in enumerate(inputs.regions, 1):
        key = r.folder.as_posix()
        print(f"Predicting {i}/{len(inputs.regions)}  {key}  label {r.label}", flush=True)
        entry = trained["regions"].get(key)
        folder = root / r.folder
        if (not entry or entry["label"] != r.label
                or digest(folder / "FITTED.json") != entry["fitted_sha256"]):
            raise ValueError(f"Missing or changed trained model for {key}")
        data = inputs.region(r)
        record = checked_record(folder, data)
        output = work / r.folder
        frozen = completed_forecast(output, data, record)
        if not frozen:
            with data.cache(scratch):
                frozen = forecast(folder, output, data, record, device)
        records[key] = dict(label=r.label, forecast_sha256=frozen)
    return complete(work, inputs, plan, records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument("--model-dir", required=True, type=Path, help="Completed Step 8 training run")
    return run_command(parser, predict_spatial, argv)


if __name__ == "__main__":
    sys.exit(main())
