# Step 8 · Train and run the spatial fire model

The spatial model scores **where fire could occur**. One training program fits a separate multiscale cell-to-block Graph Transformer for each of the **383 month–region pairs**. Each year gets a new set of weights. Every regional block fragment receives a raw occurrence score, including locations outside the activity model's fixed observation area.

[Step 7](../07_activity_model/README.md) estimates how many blocks may burn. You can run Steps 7 and 8 in either order. A later policy combines the activity forecast with the spatial ranking to select locations. Step 8 stops before applying a policy.

## 1. Prepare the environment

Run the following commands from the repository root. Keep Steps 1–8 together. The trainer uses the Step 6 transforms and the checkpoint utilities shipped with Step 7. The repository contains placeholder data and synthetic tests. Supply actual predictors and historical burned-area observations for a production run.

Use a clean Python 3.10–3.12 environment. For production, use a CUDA build of PyTorch 2.7.0 and a GPU with native BF16 support. On a GH200 with a compatible PyTorch build already installed, use that environment. The requirements also pin NumPy 1.26.4 and SciPy 1.15.3.

~~~sh
python -m pip install -r 08_spatial_model/requirements.txt
python 08_spatial_model/train_spatial.py --help
python 08_spatial_model/predict_spatial.py --help
python -c "import torch; print(torch.__version__, torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False))"
~~~

The last command should print the PyTorch version and `True` for GPU training. The default is `--device cuda`. Use `--device cpu` for small FP32 checks. Changing platform or precision can change initial weights and training results, even with the same seed.

## 2. Identify the input folders

Each path below must point to a completed run containing `manifest.json`. Replace the example run names with the actual folders printed by each step.

| Argument | Required input |
| --- | --- |
| `--targets-dir` | [Step 4](../04_target_preparation/README.md) training or combined run with regional membership and historical observations. Only needed for training. |
| `--features-dir` | [Step 5](../05_feature_extraction/README.md) extraction with all 34 predictors. Train from the exact extraction used for fitting Step 6. |
| `--fit-dir` | [Step 6](../06_feature_preprocessing/README.md) `fit_...` folder made with `--workflow spatial` or `--workflow both`. The trainer reads the frozen statistics directly. |

The forecast year comes from the input records. A Step 5 `train` run produces weights alone. A `both` run also issues forecasts. A `forecast` extraction is used only for prediction with already trained weights. The Step 5 `--full-region-only` option is compatible with spatial training. The Step 4 historical observations are still required to supervise training.

Before training or resuming, Step 8 checks the SHA-256 checksum of each of the 34 NetCDF files against the Step 6 fit. Allow time for one full read of the predictor files per command, even when selecting one region. If any checksum differs, restore the exact original files. If the fit predates these checksums, refit from a trusted extraction and start fresh. To pair predictions in Step 9, use the same Step 5 extraction for Steps 7 and 8.

If you already have these folders, continue to section 3. Otherwise, the following example starts from validated inputs and prepares both modelling workflows for December 2026, region `10.0`.

~~~sh
python 04_target_preparation/prepare_targets.py --data-dir "/data/wildfire" --year 2026 --month December --region 10.0 --mode train --output-dir "/data/targets"
python 05_feature_extraction/extract_features.py --data-dir "/data/wildfire" --targets-dir "/data/targets/train_2026_RUN" --year 2026 --month December --region 10.0 --mode both --output-dir "/data/features"
python 06_feature_preprocessing/preprocess_features.py fit --features-dir "/data/features/both_2026_RUN" --month December --region 10.0 --workflow both --output-dir "/data/preprocessing"
~~~

## 3. Check the model selection and storage

~~~sh
python 08_spatial_model/train_spatial.py --targets-dir "/data/targets/train_2026_RUN" --features-dir "/data/features/both_2026_RUN" --fit-dir "/data/preprocessing/fit_2026_RUN" --month December --region 10.0 --plan-only
~~~

The plan reads the manifests, regional fit checksums, geometry and historical labels. It reports supervised examples, tile counts and temporary disk requirements without training or creating model outputs. The plan skips the full file scan. Training verifies the file contents and then checks individual predictor batches when preparing the cache.

Use a fast local disk for `--scratch-dir`. Choose an existing directory with enough space for the largest selected region. The default is the system temporary directory. Training stages one region at a time, stores overlapping dates once and removes its temporary files when the region closes. A combined 2026 run requires about 0.44 MB of temporary space per fragment. Keep the output directory on persistent storage, separate from the inputs.

## 4. Train

**One region**

~~~sh
python 08_spatial_model/train_spatial.py --targets-dir "/data/targets/train_2026_RUN" --features-dir "/data/features/both_2026_RUN" --fit-dir "/data/preprocessing/fit_2026_RUN" --month December --region 10.0 --scratch-dir "/scratch" --output-dir "/data/spatial"
~~~

**One month** — omit `--region` to train all regions present in the chosen month. Supply all regions at Steps 4–6 if you need the full month. December `10.0` (outer, R10) and `10.1` (middle, R40) have independent observations, fits and weights. The old combined label `10` is invalid.

**All 12 months** — use `--month all` without `--region` at each input step. The trainer checks the full [Step 3 registry](../03_spatial_preparation/README.md) and trains the 383 models sequentially. Run with `--plan-only` first to check resources.

~~~sh
python 08_spatial_model/train_spatial.py --targets-dir "/data/targets/train_2026_ALL" --features-dir "/data/features/both_2026_ALL" --fit-dir "/data/preprocessing/fit_2026_ALL" --month all --scratch-dir "/scratch" --output-dir "/data/spatial"
~~~

| Month | Fits | Month | Fits | Month | Fits |
| --- | ---: | --- | ---: | --- | ---: |
| January | 39 | May | 29 | September | 28 |
| February | 38 | June | 25 | October | 28 |
| March | 35 | July | 26 | November | 32 |
| April | 33 | August | 30 | December | 40 |

### Resume an interrupted run

The first output line prints a `.partial` folder. Keep that folder and the original inputs. Run the same command with `--resume-dir` in place of `--output-dir`.

~~~sh
python 08_spatial_model/train_spatial.py --targets-dir "/data/targets/train_2026_RUN" --features-dir "/data/features/both_2026_RUN" --fit-dir "/data/preprocessing/fit_2026_RUN" --month December --region 10.0 --scratch-dir "/scratch" --resume-dir "/data/spatial/spatial_2026_TIMESTAMP.partial"
~~~

A restart checks the selection, device, package versions, input manifests, predictor sizes and modification times. Copying files with new timestamps can prevent resumption. The trainer rechecks regional labels and the preprocessing fit. Use only one process per run folder.

The trainer saves recovery state at the start, at each pass and approximately every five minutes between updates. It restores the model, optimiser, consumed sampler position and PyTorch random states. It discards uncommitted training log entries and reuses completed regional models. Forecasting saves progress every 50 tiles. A completed run prints `COMPLETE` and the final directory.

## 5. Predict from saved weights

Use the original Step 6 fit and a matching Step 5 `forecast` or `both` extraction for the same forecast year. A separate forecast-only run can be extracted with `--full-region-only`. No targets or activity predictions are needed.

~~~sh
python 08_spatial_model/predict_spatial.py --model-dir "/data/spatial/spatial_2026_TIMESTAMP" --features-dir "/data/features/forecast_2026_RUN" --fit-dir "/data/preprocessing/fit_2026_RUN" --month December --region 10.0 --scratch-dir "/scratch" --output-dir "/data/spatial"
~~~

The predictor checks the supplied forecast files against their Step 5 checksums when available. It also checks the map, block order, cell membership, category sizes, fit receipt and weight checksums. It accepts this package's trained model format. To resume a separate forecast, replace `--output-dir` with `--resume-dir` and the printed `forecast_...partial` path. For another forecast year, prepare the new annual inputs and refit both preprocessing and the spatial model.

## 6. Read the results

A combined run contains `RUN.json`, a final `manifest.json` and one folder per month and internal region, such as `12_december/R10/`.

| Regional file | Meaning |
| --- | --- |
| `TRAINING_INDEX_RECEIPT.json` | Target dates, coverage, positive counts, incomplete positives excluded and sampling fingerprints |
| `INITIALIZATION.json` | Seed, category sizes, parameter count and starting tensor fingerprint |
| `training.jsonl` | One row per training update with selected date, tile, loss, learning rate, gradient norm and exposure |
| `pass_1.0.pt`, `pass_2.0.pt`, `pass_3.0.pt` | Model weights at the three training milestones. Prediction uses pass 3. |
| `resume.pt` | Latest full optimiser and recovery state |
| `FITTED.json` | Verified final weights, model identity and training totals |
| `global_block_id.npy`, `raw_logits.npy` | Parallel arrays of national block IDs and float32 fire occurrence scores |
| `no_local_evidence.npy`, `no_local_dynamic_evidence.npy`, `any_input_evidence_within_two_hops.npy` | Evidence flags in the same order as the scores |
| `RAW_FORECAST_FROZEN.json` | Region label, input cutoff, forecast dates, coverage and checksums |

Training-only runs omit forecast files. Higher logits rank first. These scores are neither calibrated fire probabilities nor binary selections. Boundary blocks can occur in multiple regions with disjoint cell membership. Keep the month, regional label and global block ID together. The evidence flags describe missing predictors without overwriting the scores.

## 7. Model and training settings

For a target month T, the model sees 24 source months from T−26 through T−3 inclusive. Each annual fit uses the matching calendar month from 2004 through the year before the forecast. For January 2027, the historical targets are January 2004–2026 and the forecast predictors run from November 2024 through October 2026.

A fragment contributes to the loss only when every eligible cell was observed in that historical month. At least one burned cell gives label 1. A fully observed fragment with no burns gets 0. A partly observed fragment is excluded even if a burn was confirmed. Inference covers all geographic fragments.

| Component | Production setting |
| --- | --- |
| Cell histories | 22 dynamic fields, each with normalised value, seasonal anomaly and validity. Nine numeric static fields expand to ten channels. Three categorical inputs use 16-dimensional embeddings. |
| Temporal network | Shared 4-layer Transformer, width 192, 6 heads, feed-forward width 768, GELU, dropout 0.10. Attention combines 3, 6, 12 and 24-month histories using observed coverage. |
| Within each block | 1–16 member cells, relative cell positions, 2 attention layers, attention-weighted, mean and maximum pooling plus membership fraction |
| Neighbourhood | 2 graph attention layers using self and up to 8 geographic neighbours per hop, including distances and direction |
| Batch | One 16 × 16 block tile plus two hops of context. Only the core contributes to the loss. |
| Sampling | Choose a year uniformly. Mix 75% of the tile's share of supervised fragments with 25% of its share of fires. With no fires, use the supervised share alone. |
| Loss | Sum binary cross-entropy over observed core labels, divided by the year's supervised count times the tile draw probability |
| Optimiser | AdamW, betas 0.9 and 0.999, epsilon 1e−8, weight decay 0.01, global gradient norm clipped at 1.0 |
| Schedule | Start at 0.00003, rise linearly to 0.0003 over 0.1 pass, then decay by cosine to 0.00003 at 3 passes |
| Initialisation | From scratch for each region and year, seed 20261011 |
| GPU | BF16 autocast, FP32 final classifier, logits and optimiser, TF32 disabled |

One equivalent pass means the number of supervised examples presented equals the historical population. Sampling allows repeats. The trainer finishes the update that crosses each threshold. The shared program uses four PyTorch CPU threads, two loading workers and a 65% GPU memory limit. Some original jobs used lower resource limits, including December's 2026 run. These limits are separate from the model and optimisation settings.

## 8. Test and troubleshoot

~~~sh
python -m unittest discover -s 08_spatial_model/tests -v
~~~

The tests use small synthetic inputs and the full three-pass schedule. They check the registry, graph boundaries, sampling correction, missing observations, Step 6 batch equivalence, interrupted training and target-free forecast replay.

- **Missing forecast window** — provide a forecast or combined extraction for the correct year.
- **Insufficient scratch space** — rerun the plan and point `--scratch-dir` to a larger local disk.
- **Region or fit mismatch** — check that the Step 4 map, Step 5 layout and Step 6 spatial fit belong together. Regenerate older December inputs using the split regions.
- **No fully observed fragments** — check the historical observation masks for the reported month. Do not replace unknown observations with zeros.
- **Changed model or input** — recover the original files or begin a new run. Keep trained models, scratch data and real predictors outside Git.

Training loss measures fit to the sampled historical labels. Independent forecast evaluation and policy selection are separate steps.
