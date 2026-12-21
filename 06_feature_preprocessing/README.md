# Step 6 · Feature preprocessing and seasonal normalisation

Use the same program for all twelve monthly models. **Fit** estimates statistics for each region and forecast year from historical predictors. **Transform** applies those saved statistics to a 24-month window. The activity model receives regional summaries. The spatial model receives individual 500 m cells in 4 × 4 blocks.

## 1. Install and choose the inputs

Use Python 3.10 or newer. Run these commands from the repository root. This step runs on the CPU.

~~~sh
python -m pip install -r 06_feature_preprocessing/requirements.txt
~~~

Start with a completed [Step 5 extraction](../05_feature_extraction/README.md). Pass the folder containing its `manifest.json`, `features/`, `layout/` and `activity/`. Keep the output outside both the input run and any fitted run. Keep all generated data outside Git.

| What you want to do | Step 5 mode | Step 6 command |
| --- | --- | --- |
| Fit and then transform a forecast using one store | `both` | `fit` then `transform` on that store |
| Estimate statistics from historical inputs only | `train` | `fit` |
| Apply a saved fit to separately extracted forecast data | `forecast` | `transform` with the matching fit |
| Prepare an earlier training example | `train` or `both` | `transform --target-year 2004` or a later training year |

The default fit prepares **both models** and needs Step 5 extraction with `--targets-dir` so that the fixed observation coverage is available. A Step 5 run made with `--full-region-only` supports `fit --workflow spatial`. To fit only the regional summaries, use `--workflow activity`. Transform follows the saved workflow.

The forecast year comes from the Step 5 manifest. Model weights or a 24-month forecast window alone cannot reconstruct a missing fit. Regeneration requires the original predictor history, static inputs, regional definitions and, for activity, the matching observation coverage.

### Check the training files

A fit reads the selected Step 5 files once to calculate SHA-256 checksums. Activity uses the two summary files, spatial uses the 34 NetCDF files and a combined fit uses all 36 files. Step 6 compares the checksums with the Step 5 record when present and saves them under `feature_sha256` in the fit manifest. This can take time on large stores. The plan skips this scan.

If an older Step 5 extraction has no file checksums, refit only from a trusted copy. The new record starts at fit time and cannot verify earlier changes. A fit without these checksums can still support standalone prediction with its original trained model. To train again, generate a new fit and start a fresh training run. If a checksum fails, restore the exact original files or regenerate the extraction and fit.

## 2. Plan and fit one region

The examples use January 2027 region `38` and illustrative paths. Replace the paths with the directories printed by your own runs. A region label is the external Step 3 label, including any decimal part.

**Check the selection, dates, layout and estimated storage first.** This reads metadata and layout files. It does not read the predictor values or create output.

~~~sh
python 06_feature_preprocessing/preprocess_features.py fit --features-dir "/data/features/both_2027_RUN" --month January --region 38 --plan-only
~~~

**Fit the two models' preprocessing statistics.**

~~~sh
python 06_feature_preprocessing/preprocess_features.py fit --features-dir "/data/features/both_2027_RUN" --month January --region 38 --output-dir "/data/preprocessing"
~~~

Look for `COMPLETE` and copy the printed `fit_2027_...` directory for the next command. Each run uses a fresh directory. A folder ending in `.partial` is unfinished.

### Run more regions or months

Omit `--region` to process all regions present in the selected Step 5 month. Use a full month name, abbreviation or number. Choose `--month all` for all twelve months in a shared Step 5 store. Each region retains its own fitted statistics. A single region label requires a single model month.

~~~sh
python 06_feature_preprocessing/preprocess_features.py fit --features-dir "/data/features/train_2027_RUN" --month all --plan-only
python 06_feature_preprocessing/preprocess_features.py fit --features-dir "/data/features/train_2027_RUN" --month all --output-dir "/data/preprocessing"
~~~

For the 383 monthly regions in the supplied maps, the four seasonal layers together contain approximately **891 GB before compression per forecast year**. The estimate excludes the original Step 5 store, activity summaries, file overhead and any exported batches. Actual storage depends on compression. For a smaller run, choose one month or region. The program processes one regional predictor at a time. Both commands accept `--batch-size` in regional block fragments, with 1,024 as the default. Reduce this value to limit batch memory.

### December regions 10.0 and 10.1

December has 40 regions. The outer area `10.0` uses `12_december/R10/` and the middle area `10.1` uses `12_december/R40/`. Keep the decimal part in both CLI arguments and Python string labels. Each area has its own activity summaries, observation coverage, spatial statistics and category dictionaries.

If your earlier run used the combined December region `10`, regenerate December with the current [Step 3 definitions](../03_spatial_preparation/README.md), [Step 4 coverage](../04_target_preparation/README.md) and [Step 5 features](../05_feature_extraction/README.md). Then refit December. The old December map and its fitted statistics are incompatible with the split. January through November can still use their existing layouts. Check the fit requirements above before training.

For a Step 5 store containing all 40 December regions, one command produces independent fits for each. To fit or transform just one, append `--region 10.0` or `--region 10.1` to the respective command.

~~~sh
python 06_feature_preprocessing/preprocess_features.py fit --features-dir "/data/features/both_2026_DEC" --month December --output-dir "/data/preprocessing"
python 06_feature_preprocessing/preprocess_features.py transform --features-dir "/data/features/both_2026_DEC" --fit-dir "/data/preprocessing/fit_2026_DEC" --month December --region 10.1 --output-dir "/data/preprocessing"
~~~

## 3. Transform a forecast or a training example

**January forecast using the first example's combined store**

~~~sh
python 06_feature_preprocessing/preprocess_features.py transform --features-dir "/data/features/both_2027_RUN" --fit-dir "/data/preprocessing/fit_2027_RUN" --month Jan --region 38 --output-dir "/data/preprocessing"
~~~

**All twelve forecast months using a separate forecast store and an all-month fit**

~~~sh
python 06_feature_preprocessing/preprocess_features.py transform --features-dir "/data/features/forecast_2027_RUN" --fit-dir "/data/preprocessing/fit_2027_ALL" --month all --output-dir "/data/preprocessing"
~~~

**An earlier training window from the January fit, with spatial files saved**

~~~sh
python 06_feature_preprocessing/preprocess_features.py transform --features-dir "/data/features/both_2027_RUN" --fit-dir "/data/preprocessing/fit_2027_RUN" --month 1 --region 38 --target-year 2024 --batch-size 256 --export-batches --output-dir "/data/preprocessing"
~~~

By default the command checks every spatial batch, writes the regional activity arrays when enabled and records the counts in `transform_.../manifest.json`. Add `--export-batches` only when another application needs the spatial tensors on disk. It can require considerable space. For model training, read batches directly as shown below.

**Historical evaluation requires a separate fit for each forecast year.** For example, `--target-year 2024` within a 2027 fit prepares a 2024 training sample using 2027's training statistics. To simulate a forecast issued for 2024, start with a Step 5 run for 2024 and fit the 2024 statistics.

## 4. Read model inputs directly in Python

This example assumes both workflows are fitted. Use a single context for repeated batches so the saved files are verified once per open region.

~~~python
from pathlib import Path
import sys

sys.path.insert(0, str(Path("06_feature_preprocessing").resolve()))
from preprocess_features import prepared_region

with prepared_region("/data/features/both_2027_RUN",
                     "/data/preprocessing/fit_2027_RUN", 1, "38") as region:
    print(region.target, region.months)
    print(region.activity["activity"].shape)  # (24, 396)
    print(region.activity["static_context"].shape)
    for start in range(0, region.spatial.block_count, 256):
        stop = min(start + 256, region.spatial.block_count)
        batch = region.spatial.batch(start, stop)
        print(batch["absolute"].shape, batch["valid"].sum())
~~~

The optional fifth argument is the training target year. A disabled workflow returns `None`. Each spatial batch uses a zero-based start and excludes the stop position.

| Spatial batch key | Shape | Contents |
| --- | --- | --- |
| `absolute`, `anomaly`, `valid` | B × 24 × 16 × 22 | Two float32 scores and a Boolean observation mask per predictor |
| `numeric`, `numeric_valid` | B × 16 × 10 | Encoded static fields and masks |
| `categories` | B × 16 × 3 | Integer vocabulary indices |
| `member`, `positions` | B × 16 and B × 16 × 2 | Regional membership and local row and column scaled to −1 through 1 |
| `global_block_id` | B | Original spatial block identifiers |
| `months`, `calendar`, `target` | 24, 24, scalar | Source YYYYMM dates, zero-based source months and zero-based target month |

In the Python region object, `region.target` is the full YYYYMM date. In the saved activity file `target` is YYYYMM and `target_index` is zero-based. Spatial `batch["target"]` is always the zero-based model month.

## 5. How fitting works

### Calendar and leakage checks

A forecast for month T uses 24 observations from T−26 through T−3. The training targets are the same calendar month in each year from 2004 through the prior year. The fit uses the **distinct union** of those training windows, ending at T−15. Overlapping observations count once. The extractor's forecast-only dates never enter fitted means, scales or category dictionaries. Fire outcomes are excluded from all statistics.

| January 2027 example | Inclusive period |
| --- | --- |
| January training targets | January 2004 through January 2026, once per year |
| Predictor dates used to fit | November 2001 through October 2025, 288 months |
| Predictor dates used to forecast | November 2024 through October 2026, 24 months |

### Spatial predictors

For each of the 22 monthly fields, the absolute score subtracts the regional training mean and divides by the population standard deviation. Each valid member-cell observation counts once. The seasonal score uses the same calculation with a baseline for that cell and **source calendar month**. A July observation is compared with past Julys even when predicting January.

* At least six valid observations of that calendar month permit a local mean. A stable local scale uses the sample standard deviation with denominator n−1.
* With fewer observations, use regional statistics for that calendar month. Calculate the regional mean and second moment separately for each observed year, then average those moments with equal weight across years.
* A cell with an unstable local scale can still use its local mean. Replace the scale with the regional one. The minimum seasonal scale is `0.1 × regional_sd + epsilon`. The absolute scale is at least `epsilon = 1e-6 × max(1, abs(regional overall mean), overall population SD)`.
* Invalid and non-member positions receive zero scores and a false validity mask. Keep the masks to distinguish missing observations from valid zeros.
* The nine numeric static fields become ten channels. The first eight stay in order, while aspect in degrees becomes sine and cosine. Each channel uses its own regional population mean and protected scale. Category indices are 0 for missing, 1 for unseen and 2 upwards for known values in sorted order.

### Regional activity predictors

The Step 5 area-weighted means, standard deviations and valid area fractions are used for the full region and for `S_initial`, the fixed coverage from the first 61 observation months. This yields 22 × 3 × 2 = 132 columns per source month. Each column contributes an absolute score, seasonal score and validity indicator in three groups of 132, giving **396 values per month**.

Regional activity uses population statistics by column. Missing calendar history falls back to that column's overall training statistics. The seasonal scale floor is 10% of the overall column scale plus 0.000001. The six-year cell rule applies only to spatial predictors. Static context includes signed log-transformed means, log-transformed standard deviations, coverage, circular aspect summaries and category proportions by observed cell count.

## 6. Inspect outputs and diagnose failures

A typical combined fit contains the following files below `fit_.../01_january/R39/` for January label `38`. The directory uses its internal region number.

| File | Contents |
| --- | --- |
| `FIT_RECEIPT.json` | Calendar, region identity, membership, coverage, file hashes, vocabularies and fallback counts |
| `seasonal.nc` | Four losslessly compressed arrays named `seasonal_mean`, `seasonal_scale`, `support_years` and `fallback_flags`, each ordered by block, calendar month, slot and monthly field |
| `absolute_mean.npy`, `absolute_scale.npy` | One regional mean and scale per monthly field |
| `regional_statistics.npy` | Regional seasonal mean, scale and epsilon for each field and calendar month |
| `numeric_mean.npy`, `numeric_scale.npy` | Statistics for the ten numeric static channels |
| `preprocessing.npz`, `PREPROCESSING_RECEIPT.json` | Fitted activity statistics, static context, ordered names and source dates |

Fallback flag bits 0, 1 and 2 indicate use of the regional mean, use of the regional scale and activation of the scale floor. Flags can combine. Histograms include padded slots, so use the membership mask when counting eligible cells. The compressed seasonal file replaces the four separate Lambda arrays. Use this repository's reader for the new storage format.

* If fitting fails on an unsupported calendar month or static field, inspect the Step 5 coverage for that field and region. An entirely absent spatial baseline cannot be estimated.
* A changed year, feature register, map, block order, membership, required coverage mask or fitted file stops transformation. Use the matching extraction and fit. Physical positions in a shared store may change when other regions are added.
* If a historical target is unavailable, check the Step 5 mode and year. Run `fit --help` or `transform --help` for the full options. Exit codes are 0 for success, 1 for a processing failure and 2 for invalid arguments.

Run the tests from the repository root. They generate synthetic NetCDF inputs and include the Step 4–6 workflow.

~~~sh
python -m unittest discover -s 06_feature_preprocessing/tests -v
~~~
