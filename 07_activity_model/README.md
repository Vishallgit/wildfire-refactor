# Step 7 · Train and run the regional fire activity models

The activity model predicts how many blocks in a region's fixed observation area will have a fire in the target month. It produces a distribution of possible counts. The separate spatial model determines where fires are likely.

One program runs **12 calendar months and 383 regional fits** for a forecast year. Each region gets its own Transformer, seasonal reference model and checkpoint. No GPU is required.

## 1. Install the training environment

Run the commands from the repository root in a clean Python 3.10–3.12 environment. The requirements include the earlier steps and match the Lambda training versions of PyTorch (2.7.0), NumPy (1.26.4) and SciPy (1.15.3).

~~~sh
python -m pip install -r 07_activity_model/requirements.txt
python 07_activity_model/train_activity.py --help
python 07_activity_model/predict_activity.py --help
~~~

The repository supplies code, region definitions, input placeholders and synthetic tests. Training a production model requires actual historical observations and predictors.

## 2. Choose the three input directories

Use the completed run folders containing `manifest.json`. Replace the example paths below with the paths printed by your own runs. Use the same forecast year, region definitions and fixed observation coverage throughout.

| Argument | Directory | Requirements |
| --- | --- | --- |
| `--targets-dir` | [Step 4 targets](../04_target_preparation/README.md) | `train` or `both`. Only historical observations are used for training. |
| `--features-dir` | [Step 5 features](../05_feature_extraction/README.md) | `train` or `both`, with both regional coverage sets. Use the extraction that supplied the Step 6 fit. |
| `--fit-dir` | [Step 6 fit](../06_feature_preprocessing/README.md) | `fit_...` with workflow `activity` or `both`. The trainer reads the fitted activity statistics directly. |

The forecast year comes from the inputs. A Step 5 `train` store produces weights only. A `both` store also produces a forecast after training. Independent prediction accepts a `forecast` or `both` store with the matching fit. A Step 6 `transform_...` folder is unnecessary.

Before training or resuming, Step 7 compares both `activity/numeric.csv.gz` and `activity/categories.jsonl` with the SHA-256 checksums saved by Step 6. Restore the original summaries if either differs. If an older fit has no checksums, refit from a trusted extraction and start fresh. Use the same Step 5 extraction for Step 8 if combining outputs in Step 9.

**If you are starting from validated inputs**, the following example prepares December 2026 region `10.0`. Replace each sample run name before running the next command. Omit `--region` to include all 40 December regions. Use `--month all` without `--region` at every step for all twelve months.

~~~sh
python 04_target_preparation/prepare_targets.py --data-dir "/data/wildfire" --month December --region 10.0 --year 2026 --mode train --output-dir "/data/targets"
python 05_feature_extraction/extract_features.py --data-dir "/data/wildfire" --targets-dir "/data/targets/train_2026_RUN" --month December --region 10.0 --year 2026 --mode both --output-dir "/data/features"
python 06_feature_preprocessing/preprocess_features.py fit --features-dir "/data/features/both_2026_RUN" --month December --region 10.0 --workflow activity --output-dir "/data/preprocessing"
~~~

For a combined Step 6 fit, Step 7 checks the fit receipt and both activity file hashes. It skips the large spatial arrays. A full-region-only extraction or a spatial-only fit lacks the inputs needed for activity training.

## 3. Check the training plan

Start with one region. This command validates the input files, reconstructs the training population and checks the windows, without training or writing model files.

~~~sh
python 07_activity_model/train_activity.py --targets-dir "/data/targets/train_2026_RUN" --features-dir "/data/features/both_2026_RUN" --fit-dir "/data/preprocessing/fit_2026_RUN" --month December --region 10.0 --plan-only
~~~

The output lists the month and region, complete training years, excluded years and number of supported blocks. Check these counts before a long run. A training year with complete coverage and zero fires is a valid example.

## 4. Train the models

**One region**

~~~sh
python 07_activity_model/train_activity.py --targets-dir "/data/targets/train_2026_RUN" --features-dir "/data/features/both_2026_RUN" --fit-dir "/data/preprocessing/fit_2026_RUN" --month December --region 10.0 --output-dir "/data/activity"
~~~

**One month** — omit `--region` to train each region present in that month's input store. To train a whole month, supply a store containing all its regions.

**All twelve months** — use complete all-month inputs. The program checks that the selection covers all 383 entries in the [Step 3 registry](../03_spatial_preparation/README.md). It trains them sequentially and writes a checkpoint every 25 epochs. Add `--plan-only` for a preliminary check, omitting `--output-dir` for that check.

~~~sh
python 07_activity_model/train_activity.py --targets-dir "/data/targets/train_2026_ALL" --features-dir "/data/features/both_2026_ALL" --fit-dir "/data/preprocessing/fit_2026_ALL" --month all --output-dir "/data/activity"
~~~

| Month | Fits | Month | Fits | Month | Fits |
| --- | ---: | --- | ---: | --- | ---: |
| January | 39 | May | 29 | September | 28 |
| February | 38 | June | 25 | October | 28 |
| March | 35 | July | 26 | November | 32 |
| April | 33 | August | 30 | December | 40 |

Labels are exact strings. In December, `10.0` is the outer area (`R10`) and `10.1` is the middle area (`R40`). They have separate training counts, statistics and weights. The old combined label `10` is invalid. Internal folder numbers are specific to each month.

### Resume an interrupted run

The first output line identifies a new `activity_...partial` directory. Use that exact directory with the same inputs and selection. Replace `--output-dir` with `--resume-dir`.

~~~sh
python 07_activity_model/train_activity.py --targets-dir "/data/targets/train_2026_RUN" --features-dir "/data/features/both_2026_RUN" --fit-dir "/data/preprocessing/fit_2026_RUN" --month December --region 10.0 --resume-dir "/data/activity/activity_2026_TIMESTAMP.partial"
~~~

A restart checks input identities, selection, training settings and package versions. Completed regions reuse their saved models. The interrupted region restores the latest complete 25-epoch checkpoint including both optimisers and the PyTorch random state. If none exists, that region restarts from its initial seed. Use one process per run directory. A successful run prints `COMPLETE` with the final folder name.

## 5. Issue a forecast using saved weights

Use the completed training directory as `--model-dir`. Use its original Step 6 fit and the Step 5 forecast window for the same year. The example uses a separately extracted forecast store. The original `both` store works too.

~~~sh
python 07_activity_model/predict_activity.py --model-dir "/data/activity/activity_2026_TIMESTAMP" --features-dir "/data/features/forecast_2026_RUN" --fit-dir "/data/preprocessing/fit_2026_RUN" --month December --region 10.0 --output-dir "/data/activity"
~~~

If standalone prediction stops, rerun the prediction command to create a fresh output directory. Only training accepts `--resume-dir`.

Prediction loads saved weights and never opens a target directory. It verifies the forecast year, map, regional block order, fixed coverage, preprocessing receipt and parameter checksums. To forecast a new year under the annual training protocol, prepare that year's inputs, refit preprocessing and train the corresponding models.

## 6. Read the results

A combined training run has this structure. The example shows one region.

~~~text
activity_2026_TIMESTAMP/
├── RUN.json
├── manifest.json
├── activity_forecasts.csv
└── 12_december/
    └── R10/
        ├── activity.pt
        ├── resume.pt
        ├── FITTED.json
        ├── INITIAL_TENSORS.json
        ├── TRAINING_INDEX_RECEIPT.json
        ├── training_count_support.csv
        ├── training_curve.csv
        ├── PROGRESS.json
        └── FORECAST.json
~~~

* `activity.pt` holds both networks' final weights. Keep the training run and its matching Step 6 fit for prediction. `resume.pt` additionally contains optimiser states, the training curve and dropout random state.
* `RUN.json` records model settings, versions and selection. The receipts track input identities, included years, excluded years, the initial parameter signature and final weight checksums.
* `training_count_support.csv` shows observation coverage and eligibility for each candidate year. `training_curve.csv` records both training losses, gradient norm and learning rate by epoch. These training losses cannot establish forecast accuracy.
* `FORECAST.json` gives the model and seasonal reference distributions. `N` is the number of blocks on the fixed support. The expected count is `N × p`. The median and central 50%, 80% and 95% prediction intervals use the discrete beta-binomial distribution. The forecast covers this population only. Separate spatial ranking and selection policies determine which blocks are flagged.
* `activity_forecasts.csv` collects regional forecasts. Import `region_label` as text to preserve `10.0`. The CSV and regional forecast files are omitted for a training-only input store.

Store real inputs, trained weights and generated forecasts outside Git. A prediction run creates a fresh `forecast_...` directory containing forecasts and a manifest. The supplied reader expects Step 7's new checkpoint format.

## 7. Training rules and settings

For a month T, use one example for each matching target month from 2004 through the preceding year. Each example gets equal weight. The fixed population, `S_initial`, includes only block fragments fully observed in the first 61 historical months. The trainer rechecks the membership, fixed coverage and observed counts against Step 4. Even a known positive label can have missing cells. A year enters the loss only if **every eligible cell in the fixed population was observed**.

For example, December 2026 has at most 22 historical December targets from 2004 through 2025. The forecast uses October 2024 through September 2026. The 24 source months for each target run from T−26 through T−3. The Step 6 fit uses only training-source dates. For a historical evaluation, repeat the full fit for that forecast year.

| Setting | Production value |
| --- | --- |
| Activity inputs | 24 × 396 float32 values, fixed regional context, source calendar, lag and target-month embeddings |
| Sequence lengths | Last 3, 6, 12 and 24 months, sharing the same two Transformer encoder layers |
| Transformer | Width 48, four heads, feedforward width 192, GELU, pre-layer normalisation and 0.15 dropout |
| Readout | Learned attention pooling per history and learned softmax fusion, hidden width 32 |
| Count loss | Full-batch mean negative beta-binomial log probability computed in float64 |
| Seasonal reference | Calendar intercepts and a learned concentration, fitted to the same counts |
| Initialisation | Fresh weights for each year and region, seed 20261012 and bias from historical count frequency |
| Training | 600 epochs, two CPU threads, separate AdamW optimisers, weight decay 0.01, betas 0.9 and 0.999, epsilon 1e−8 |
| Learning rate | Linear warm-up from 0.0001 to 0.001 over 60 epochs, then cosine decay to 0.0001 at epoch 600 |
| Gradient clipping | Global norm 1.0 for each network |
| Checkpoint interval | 25 epochs |

The categorical static context follows the recorded training order. December `10.0` and `10.1` use vegetation, Iwashashi and pyroregion. Other fits use Iwashashi, pyroregion and vegetation. Each field includes full-region and fixed-coverage proportions. Context width depends on the observed categories.

For exact replay use the same environment and saved weights. The original Lambda CPU and Windows CPU can initialise parameters differently even with the same seed and PyTorch version. The test suite checks restart consistency on the current platform.

## 8. Checks and troubleshooting

~~~sh
python -m unittest discover -s 07_activity_model/tests -v
~~~

The tests generate small synthetic runs. They cover the 383 region labels, category order, count eligibility, missing observations, activation and output shapes, beta-binomial probabilities, checkpoint recovery and forecast replay. Shortened training loops in tests leave the production schedule unchanged.

* **No fully observed target years** — inspect Step 4 coverage. Missing observations must remain unknown.
* **Mismatched extraction or fit** — select the exact historical Step 5 run used for fitting. For prediction a separate forecast extraction is allowed when the region and support match.
* **Changed weights or input hashes** — restore the matching files or start a fresh run. Do not rename an incomplete run to mark it complete.
* **Old December map** — regenerate December targets, predictors and statistics for the split regions before training.
* **Exit codes** — 0 means success, 1 means a processing failure, 2 means invalid arguments and 130 means interruption.
