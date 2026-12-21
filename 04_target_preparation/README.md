# Step 4 · Prepare historical fire targets

Use this step to turn observed burned area into labels for training and retrospective evaluation. The same command works for all twelve calendar months. **Reuse a completed Step 4 archive when it matches the year, model month, regions and training inputs.** Saved weights alone do not replace the archive. Rebuilding both Step 5 activity summaries and applying feature-dependent January to November policies require the historical targets. If the archive is missing, rebuild it from the historical burned-area file. A standalone prediction with prepared inputs can reuse the trained model. The observed fires for the forecast period are outcomes and must stay separate from predictors.

## 1. Set up the target file

Run the commands from the repository root with Python 3.10 or newer. Keep the [input register](../input_data/variables.csv), [Step 2 checks](../02_data_validation/) and [Step 3 region definitions](../03_spatial_preparation/) together with this folder.

~~~sh
python -m pip install -r 04_target_preparation/requirements.txt
~~~

The program needs one real NetCDF file. Replace `/data/wildfire` below with the directory containing `01_target`.

~~~text
/data/wildfire/
└── 01_target/
    └── MODIS_VNP64A1_BA_005_Aus.nc
~~~

Use the variable `burned_area` with dimensions `band, lat, lon` on the 6,800 × 9,000 Australian grid. Each band needs a month label or a numeric CF time coordinate. Both `YYYY-MM` and `YYYY_MM` work. The program reuses the Step 2 checks for the target and handles reversed axes. It rejects the repository placeholder, missing dates, duplicate months, incompatible coordinates, invalid codes and wholly unknown national layers.

The 34 predictor files are unnecessary for this step. The program reconstructs and verifies block membership directly from Step 3. You can run it without generating a second copy of the maps or block files.

## 2. Choose a model month and forecast year

**Start with one region.** This example prepares training history for the January 2025 model. The year is the forecast year. Training history ends at January 2024.

~~~sh
python 04_target_preparation/prepare_targets.py --data-dir "/data/wildfire" --year 2025 --month January --region 1
~~~

Remove `--region 1` to process every region for the chosen model month. A region argument is the exact **model label** from Step 3. For example, January `--region 5.1` selects internal index 6 and writes `R06/`.

**December region 10 has two separate training areas.** Use the exact string `--region 10.0` for the outer area (`R10/`) or `--region 10.1` for the middle area (`R40/`). The old December label `10` is invalid. The two areas can share a national block ID. Each area uses only its own cells to compute fire labels, initial coverage and activity counts.

To replace a run based on the former combined region, regenerate all 40 December regions together with the updated Step 3 definitions. This keeps both new areas in a single run for Steps 5 and 6.

~~~sh
python 04_target_preparation/prepare_targets.py --data-dir "/data/wildfire" --mode train --year 2026 --month December --output-dir "/data/targets"
~~~

Use the new completed directory printed by this command as `--targets-dir` for December in Step 5. An old `R10/` folder uses the combined population. Renaming it or copying its coverage mask would produce incorrect counts.

**Prepare a full training year** with all 12 month-specific maps.

~~~sh
python 04_target_preparation/prepare_targets.py --data-dir "/data/wildfire" --mode train --year 2025 --month all
~~~

**Prepare observations for evaluation** after the selected period has been observed.

~~~sh
python 04_target_preparation/prepare_targets.py --data-dir "/data/wildfire" --mode evaluate --year 2025 --month July
~~~

**Prepare history and a separate evaluation set** if both the training history and the forecast month's outcome are available.

~~~sh
python 04_target_preparation/prepare_targets.py --data-dir "/data/wildfire" --mode both --year 2025 --month July
~~~

| Option | Meaning |
| --- | --- |
| `--year` | Forecast year, 2021 or later |
| `--month` | Month name, abbreviation, number or `all` |
| `--region` | Optional string label within one model month. Omit to process every region. |
| `--mode train` | Default. Historical targets and regional activity counts only |
| `--mode evaluate` | Observations for the selected forecast period only. No training history or initial coverage is produced. |
| `--mode both` | Historical targets and evaluation targets in separate folders. Also calculates evaluation activity on the coverage established from history. |
| `--output-dir` | Parent of a new timestamped run. Defaults to `outputs/targets/` and must be outside the input directory. |

A full run can create many small files. For example, preparing all 12 months for 2025 writes 241 historical layers for each of 383 month–region combinations, or 92,303 monthly files, plus membership and summary files. Plan storage and file capacity accordingly. No GPU is needed.

## 3. Understand the dates and geography

Each model keeps its own map throughout its history. For example, the July model uses the July regions for **every** historical layer, including the January observations in that history. A national 4 × 4 block that crosses a region boundary has one fragment per participating region. Only that fragment's member cells count toward its label.

| July 2025 example | Dates included |
| --- | --- |
| Historical archive | Every calendar month from July 2004 through July 2024 |
| Initial observation coverage | July 2004 through July 2009, inclusive |
| Annual July targets available to training | July 2004, July 2005 and successive Julys through July 2024 |
| Held-out evaluation | July 2025 only, if requested |

For January 2027, the training archive spans January 2004 through January 2026. The intervening months support coverage and downstream history calculations. Their presence does not make them additional annual January training examples. When preparing all months, the latest training observation required is December of the preceding year.

## 4. Interpret fire labels

An observed native cell has value `1` for burned or `0` for unburned. A masked value, nonfinite value or `-1` means unknown. The program checks unmasked finite values before casting them to integers. Cells outside the regional fragment are ineligible.

| Eligible observations in a fragment | Strict label | Complete-observation mask |
| --- | ---: | --- |
| All observed and at least one burned | 1 | True |
| At least one burned and some unknown | 1 | False |
| All observed and none burned | 0 | True |
| No confirmed burn and at least one unknown | −1 | False |

A confirmed fire establishes a positive label even with missing observations. A loss that requires complete observations must still honour `complete_observation_loss_mask`. For example, a block with one observed burn, 14 observed unburned cells and one unknown cell is positive but incomplete.

**Initial coverage** (`S_initial`) contains only fragments where every eligible cell was observed in every one of the first 61 calendar months. The program freezes this selection before computing activity counts. Later missing observations and the held-out outcome cannot change membership. The spatial target files retain every geographic fragment.

Activity counts refer to this fixed set. The lower count is the number of confirmed positive fragments. The upper count also includes unresolved fragments. An exact count is provided only when the set is nonempty and every label in it is known. Counts are not extrapolated to the entire region.

## 5. Read the outputs

The following files appear in a successful `both` run. Actual month and region directories follow the requested selection.

~~~text
both_2025_<UTC timestamp>/
├── manifest.json
└── 07_july/
    └── R01/
        ├── membership.npz
        ├── HISTORICAL_TARGET_STORE/
        │   ├── monthly_summary.csv
        │   └── monthly/200407.npz ... 202407.npz
        ├── ACTIVITY_DATA/
        │   ├── S_initial_block_mask.npy
        │   └── target_counts.csv
        └── EVALUATION_ONLY_TARGETS/
            └── 202507/
                ├── 202507.npz
                ├── summary.csv
                └── activity_counts.csv
~~~

* `manifest.json` records the selected dates, source metadata and warnings, map identifier, region labels, fragment counts and initial coverage when available.
* `membership.npz` stores the common fragment order, global block IDs, region label and index, eligible counts, 16-position membership masks and area in square kilometres.
* Each monthly `.npz` file contains `strict_label`, `complete_observation_loss_mask`, `observed_count`, `burned_count`, `unknown_count`, `observed_mask` and `burned_mask`. Both masks are unsigned 16-bit integers. Bit 0 corresponds to the first Step 3 slot. Read arrays with `numpy.load(path, allow_pickle=False)`.
* The monthly summary covers all fragments. `target_counts.csv` covers only the fixed initial set. In evaluation-only mode there is no historical support, so `activity_counts.csv` is omitted.

A successful command prints `COMPLETE` and exits with code 0. Source or output failures return 1 and invalid arguments return 2. Use only completed run directories. A `.partial` directory is unfinished. Correct the reported source problem and rerun. A new run leaves prior results untouched.

## Test without real observations

~~~sh
python -m unittest discover -s 04_target_preparation/tests -v
~~~

The tests use temporary synthetic NetCDF files and small regional grids. They exercise all twelve calendar schedules, reversed axes, shared blocks, unknown observations, initial coverage, activity bounds, separate evaluation outputs and failure handling.
