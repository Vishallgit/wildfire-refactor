# Step 5 · Extract predictors for the monthly models

This step takes the 34 registered NetCDF predictors and produces two inputs for later modelling.

* **Spatial inputs** keep the individual native cells, their locations within each 4 × 4 block, their validity masks and the order of the 24 predictor months.
* **Activity inputs** describe each region using area-weighted statistics and categorical composition. The standard run reports both the whole region and the fixed observation coverage from Step 4.

A single run shares raw values across overlapping dates, regional fragments and model months. The script leaves source files unchanged. Model fitting, imputation, seasonal anomalies, standardisation and prediction are outside this step.

## 1. Prepare the inputs

Use Python 3.10 or later and run the commands from the repository root. There is no GPU requirement.

~~~sh
python -m pip install -r 05_feature_extraction/requirements.txt
~~~

1. Arrange the 22 monthly fields, nine numeric static fields and three categorical static fields according to the [input register](../input_data/variables.csv). Pass the parent of `02_static/`, `03_fuel/`, `04_ignition/` and `05_climate/` as `--data-dir`. Keep real data outside Git.
2. Run [Step 2 validation](../02_data_validation/README.md) for the prediction periods you plan to use. Step 5 checks predictor headers and selected values. Step 2 provides the full national data audit.
3. Keep the [Step 3 definitions](../03_spatial_preparation/README.md) in the repository. The extractor recreates and verifies the required blocks directly from those definitions. A previous map export is unnecessary.
4. For both activity summaries, supply a completed [Step 4 training run](../04_target_preparation/README.md) for the same forecast year, months and regions. Point `--targets-dir` at the directory containing `manifest.json`. The extractor checks geographical membership and recomputes the fixed coverage from the first 61 historical completeness masks. It reads no raw fire observations, fire labels or evaluation outcomes.

Use `--full-region-only` instead of `--targets-dir` to prepare the spatial inputs and whole-region summaries without Step 4. This option omits the fixed-coverage summaries required by the original activity workflow. It never substitutes the whole region for the missing coverage.

## 2. Plan a run

Replace the example paths with your local directories. Start with one region. For January the external label `5.1` selects internal index 6, which appears as `R06` in the output.

~~~sh
python 05_feature_extraction/extract_features.py --year 2027 --month January --region 5.1 --mode forecast --data-dir "/data/wildfire" --targets-dir "/data/targets/train_2027_RUN" --plan-only
~~~

The plan checks the calendars, headers, geometry and any requested Step 4 coverage. It reports the number of distinct source months, shared blocks and estimated storage. It creates no output and skips predictor cell values. Remove `--plan-only` to extract the data.

| Selection | Dates for the January 2027 example |
| --- | --- |
| `--mode forecast` (default) | November 2024 through October 2026 for the January 2027 forecast |
| `--mode train` | January targets from 2004 through 2026, using 24 months each. The combined source period is November 2001 through October 2025. |
| `--mode both` | Training windows and the January 2027 forecast together, using November 2001 through October 2026 |

For a target month T the first source month is T−26 and the last is T−3. All 24 months are inclusive. The reader verifies the requested target and its calendar before exposing a batch. For example, it cannot substitute November 2026 for a missing October 2026 in a January 2027 forecast.

## 3. Extract features

**One forecast month, all its regions, both activity summaries**

~~~sh
python 05_feature_extraction/extract_features.py --year 2027 --month January --data-dir "/data/wildfire" --targets-dir "/data/targets/train_2027_RUN" --output-dir "/data/features"
~~~

**All twelve training models in one shared store**

~~~sh
python 05_feature_extraction/extract_features.py --year 2025 --month all --mode train --data-dir "/data/wildfire" --targets-dir "/data/targets/train_2025_RUN" --output-dir "/data/features"
~~~

**One forecast region without Step 4 support**

~~~sh
python 05_feature_extraction/extract_features.py --year 2027 --month Jan --region 38 --data-dir "/data/wildfire" --full-region-only
~~~

Use a forecast year of 2021 or later and a month name, abbreviation, number or `all`. Omit `--region` for all regions in the selected month. A label is meaningful only within one month. Keep `--output-dir` outside the source and Step 4 directories.

### December region 10

The December model uses two separate areas. Keep the labels as strings, including the trailing zero in `"10.0"`.

| Area | Command option | Layout under `layout/12_december/` |
| --- | --- | --- |
| Outer | `--region 10.0` | `R10.npz` |
| Middle | `--region 10.1` | `R40.npz` |

For both areas in a single shared store, run December without a region filter. The following example prepares all 40 regions. Where a block straddles the two areas, each model reads only its own cells. Each area has its own activity summaries and fixed observation coverage.

~~~sh
python 05_feature_extraction/extract_features.py --year 2026 --month December --mode both --data-dir "/data/wildfire" --targets-dir "/data/targets/train_2026_RUN" --output-dir "/data/features"
~~~

If your December run used the former combined label `10`, regenerate December targets with the current [Step 4](../04_target_preparation/README.md), then repeat Step 5 and [fit Step 6](../06_feature_preprocessing/README.md) for December. Earlier December runs carry a different map signature. Renaming the old files cannot separate the two areas. The other eleven months keep their previous definitions.

**Storage matters.** Choose `--month all` or `--mode both` when the necessary sources are available together. For all 12 forecasts in 2027, the overlapping windows need only 35 distinct predictor months, from November 2024 through September 2027. The shared national layout uses approximately 91.5 GB of values and validity masks before compression. A training run spanning many years is larger. These estimates exclude summaries, indexes and file overhead. Each invocation creates an independent run. Existing runs are never overwritten or automatically combined.

## 4. Inspect the outputs

Look for `COMPLETE` and the printed directory under `outputs/features/` or the chosen output parent.

~~~text
forecast_2027_<UTC timestamp>/
├── manifest.json
├── features/
│   ├── precipitation.nc
│   ├── elevation.nc
│   └── ... one file per predictor, 34 in total
├── layout/
│   └── 01_january/
│       └── R06.npz
└── activity/
    ├── numeric.csv.gz
    └── categories.jsonl
~~~

* `manifest.json` records the requested year, model windows, region indexes and labels, source metadata, stored sizes, hashes, warnings, temperature checks and activity row counts.
* `features/` contains a compressed NetCDF file per predictor. Each unique source date appears once and static fields have one layer with date code 0. Each physical block has 16 value positions and a 16-bit validity mask. Bit 0 corresponds to slot 0.
* `layout/` contains compact regional indexes into the shared blocks, global block IDs, regional membership bits and the optional Step 4 support mask. A block can span regions. A region sees only its own member cells.
* `activity/numeric.csv.gz` contains area-weighted means, population standard deviations, eligible and observed cell counts, areas in km² and valid area fractions. Use the circular mean and resultant length for aspect in degrees. The ordinary linear mean remains available for comparison.
* `activity/categories.jsonl` contains one JSON record per categorical field, region and coverage set, with sorted codes, counts and area per code. Static fields have an empty or null source month.

Keep the complete extraction unchanged. Before marking a run complete, Step 5 reads the 34 NetCDF files and two activity summaries once to record each file's SHA-256 checksum under `feature_sha256` in `manifest.json`. Keep these files and their manifest together. Even recompressing a file can change its checksum. Use the same extraction for both model families when combining forecasts in Step 9.

Filter activity rows by `model_month`, `region_label` and `support`. The `month` column is the **source** month. When several training targets share an observation, use the target's `windows` entry in the manifest to select the correct source rows. For example, a July model uses July's boundaries even for January predictor observations.

`full_region` includes all regional member cells. `S_initial` includes only the blocks observed completely throughout the initial 61 months. A row marked `UNAVAILABLE` has no valid observations. Missing numeric summaries remain empty or null. A valid zero remains zero.

## 5. Read a spatial batch

Run this Python example from the repository root after extracting January region `5.1`. Replace the run path with the completed directory printed by the command.

~~~python
from pathlib import Path
import sys

sys.path.insert(0, str(Path("05_feature_extraction").resolve()))
from spatial_features import SpatialFeatures

with SpatialFeatures("outputs/features/forecast_2027_RUN", 1, "5.1", 2027) as region:
    data = region.batch(0, min(128, region.block_count))
    print(data["months"])
    print(data["monthly"].shape)
    print(data["monthly_valid"].sum())
~~~

Batch positions start at zero and exclude the stop index. The constructor takes the run directory, model month number, model label as a string and target year. A `train` or `both` run can also supply an earlier training year covered by that run.

| Values | Validity | Shape for B regional block fragments |
| --- | --- | --- |
| `monthly` | `monthly_valid` | B × 24 × 16 × 22 |
| `numeric_static` | `numeric_valid` | B × 16 × 9 |
| `categorical_static` | `categorical_valid` | B × 16 × 3 |

The batch also contains `months`, `global_block_id` and `member_mask`. Predictor order follows the register within each group. The 8,640 positions per fragment include padding and missing observations. Always use the masks. Invalid float values are NaN. Invalid categories use the lowest signed 64-bit integer. Ignition counts retain int32 precision on disk and must convert exactly to float32 for a spatial batch. Numeric static values remain float64 and categories are int64.

## Checks and troubleshooting

* A missing file, placeholder, wrong grid, missing month, mismatched support, changed source file or invalid category prevents completion. Read the file and date in the error before rerunning.
* The extractor preserves source masks, excludes nonfinite values and checks conversions for precision loss. It checks temperature ordering on common valid cells using the Step 2 tolerances. No common temperature coverage for a selected source month stops the run.
* Every saved layer and validity mask is read back and checked against its original digest. The batch reader checks region layout integrity, field order, dates, block IDs, membership and validity.
* After an error, ignore directories ending in `.partial`. Only use completed outputs. A successful run or plan returns exit code 0, processing failures return 1, and invalid arguments return 2.

Run the automated tests without the production predictors.

~~~sh
python -m unittest discover -s 05_feature_extraction/tests -v
~~~
