# Stage 4C Parent Feature Store Build Review

Stage 4C is the first real parent feature-store builder. It is intentionally
separate from Stage 4A and Stage 4B:

- Stage 4A writes the contract and build plan.
- Stage 4B writes tiny smoke-build arrays only.
- Stage 4C writes the full reusable parent feature store, but only when
  explicitly approved.

## Purpose

Build the canonical feature store once for all target months from Jan 2008
through Dec 2022. Later month modelling should read this store instead of
rebuilding Stage 3, Stage 4, or Stage 5 data for each month.

The store supports:

- train target months: Jan 2008-Dec 2018
- calibration target months: Jan 2019-Dec 2020
- test/reporting target months: Jan 2021-Dec 2022
- 12-month source history windows
- target-month anchor rule: target month minus 3 months
- lagged target burn-history features from allowed pre-anchor source months

## Output Layout

Root:

```text
/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/
```

Main arrays:

```text
parent_arrays/static/x_static_features_float32.npy
parent_arrays/static/static_feature_names.json
parent_arrays/static/static_feature_manifest.json
parent_arrays/source_month_cache/dynamic/SOURCE/YYYY-MM_block_mean_float32.npy
parent_arrays/source_month_cache/burn_history/burned_block4_YYYY-MM_uint8.npy
parent_arrays/monthly/target_month_YYYY-MM/x_monthly_features_float32.npy
parent_arrays/monthly/target_month_YYYY-MM/y_target_labels_uint8.npy
parent_arrays/monthly/target_month_YYYY-MM/monthly_feature_names.json
parent_arrays/monthly/target_month_YYYY-MM/feature_manifest.json
```

Static features are stored once and are not copied into every monthly
partition. Training views should concatenate static and monthly features lazily.

## Feature Counts

- static features: 52
- monthly features: 356
- full logical features: 408
- dynamic features: 323
- lagged burn-history features: 9
- spatial neighborhood features: 18
- region-context features: 6

## Execution Guard

Default mode is plan-only. The script refuses heavy writes unless both flags
are present:

```bash
--execute-parent-feature-build
--allow-heavy-feature-rebuild
```

This is deliberate. Stage 4C writes hundreds of GiB when run for all months.

## Plan-Only Review Command

Use this before any heavy build:

```bash
cd /home/ubuntu/wildfire_refactor
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs
export HDF5_USE_FILE_LOCKING=FALSE

python3 scripts/run_stage4c_parent_feature_store_build.py \
  --write-plan \
  --print-summary
```

## Small Controlled Build Command

Only after approval, a bounded two-month build can be used to test the full
write path:

```bash
cd /home/ubuntu/wildfire_refactor
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs
export HDF5_USE_FILE_LOCKING=FALSE

python3 scripts/run_stage4c_parent_feature_store_build.py \
  --target-months 2008-01 2019-08 \
  --execute-parent-feature-build \
  --allow-heavy-feature-rebuild \
  --all-build-steps \
  --source-workers 8 \
  --month-workers 2 \
  --print-summary
```

When `--target-months` is supplied, Stage 4C only caches source months required
by those target months.

## Full Build Command

Run this only after the small controlled build is reviewed:

```bash
cd /home/ubuntu/wildfire_refactor
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs
export HDF5_USE_FILE_LOCKING=FALSE

python3 scripts/run_stage4c_parent_feature_store_build.py \
  --execute-parent-feature-build \
  --allow-heavy-feature-rebuild \
  --all-build-steps \
  --source-workers 8 \
  --month-workers 2 \
  --print-summary
```

## Leakage Rules

Stage 4C must preserve:

- no target-month label as a feature
- no post-anchor dynamic source month
- no post-anchor burn-history month
- no test label use for feature, model, policy, or threshold selection
- test labels only for fixed final reporting

## Orientation Rule

Arrays must be stored and plotted with the same orientation established in
Stage 3:

```python
imshow(array, origin="upper")
```

Do not flip target, domain, region, feature, or prediction arrays.

