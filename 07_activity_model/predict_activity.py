"""Issue activity forecasts with saved Step 7 models and no fire target input."""

import argparse
from pathlib import Path
import sys

from train_activity import FORMAT, begin, common_options, complete, run_command
from activity_inputs import Inputs, digest
from preprocessing_inputs import completed
from checkpoint_manager import save_json
from evaluation import checked_record, forecast, summary_row


def predict_activity(features_dir, fit_dir, model_dir, months, *, region=None,
                     output_dir=Path("outputs/activity")):
    root, metadata = completed(model_dir)
    inputs = Inputs(features_dir, fit_dir, months, region)
    if metadata.get("format") != FORMAT or metadata["forecast_year"] != inputs.year:
        raise ValueError("Use the completed activity training run for this forecast year")
    work, final = begin(output_dir, inputs.paths + [root], "forecast", inputs.year)
    print(f"Working directory  {work}", flush=True)
    records, forecasts = {}, []
    for i, r in enumerate(inputs.regions, 1):
        key = r.folder.as_posix()
        print(f"Predicting {i}/{len(inputs.regions)}  {key}  label {r.label}", flush=True)
        entry = metadata["regions"].get(key)
        folder = root / r.folder
        if (not entry or entry["label"] != r.label
                or digest(folder / "FITTED.json") != entry["fitted_sha256"]):
            raise ValueError(f"Missing or changed regional fit for {key}")
        data = inputs.region(r)
        result = forecast(folder, data, checked_record(folder, data))
        output = work / r.folder / "FORECAST.json"
        output.parent.mkdir(parents=True)
        save_json(output, result)
        records[key] = dict(label=r.label, forecast_sha256=digest(output))
        forecasts.append(summary_row(result))
    report = dict(forecast_year=inputs.year, regions=records, input_hashes=inputs.source,
                  training_manifest_sha256=digest(root / "manifest.json"))
    return complete(work, final, inputs, report, forecasts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    common_options(parser)
    parser.add_argument("--model-dir", type=Path, required=True, help="Completed Step 7 training run")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/activity"))
    return run_command(parser, predict_activity, argv)


if __name__ == "__main__":
    sys.exit(main())
