# Canonical Monthly Feature Store

This repo now treats Stage 3-5 as one reusable monthly feature system, not as repeated pair-specific rebuilds.

## Contract

- Heavy arrays are written once under the shared roots configured in `configs/global.yaml`.
- Month-specific training or inference code uses manifest-only views under `canonical_monthly_feature_store_v1/month_views/`.
- Legacy pair compatibility views are opt-in only. They are no longer the default Stage 5 output.
- The canonical store can cover any subset of months, but the preferred production build is all 12 fire-season months for 2010-2022.

## Shared Roots

- Stage 3 target cube: `raw_target_fireseason_2005_2022_v1`
- Stage 3 candidate universe: `raw_cell_candidate_universe_prior_aso_ge1_fireseason_v1`
- Stage 4 static/history features: `raw_cell_static_history_fireseason_v1`
- Stage 4 dynamic anchor features: `raw_cell_dynamic_anchor_fireseason_v1`
- Stage 5 block4 features and labels: `block4_shared_feature_store_fireseason_v1`
- Canonical view and drift root: `canonical_monthly_feature_store_v1`

## Why This Fixes The Oct Problem

Each target month maps to an anchor month:

- Aug -> May
- Sep -> Jun
- Oct -> Jul
- Nov -> Aug
- Dec -> Sep
- Jan -> Oct
- Feb -> Nov
- Mar -> Dec
- Apr -> Jan
- May -> Feb
- Jun -> Mar
- Jul -> Apr

If Aug/Sep features already exist, Oct should only need missing July anchor artifacts for the relevant years, not a full rebuild. Building all 12 months once avoids this repeated setup entirely.

## Dry Run

```bash
cd /home/ubuntu/wildfire_refactor
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs
export HDF5_USE_FILE_LOCKING=FALSE

python3 scripts/build_canonical_feature_store.py \
  --all-months \
  --season-years 2010 2022 \
  --dry-run \
  --write-plan
```

## Execute

```bash
python3 scripts/build_canonical_feature_store.py \
  --all-months \
  --season-years 2010 2022 \
  --execute \
  --write-plan \
  --workers 24 \
  --dynamic-source-workers 2 \
  --dynamic-assembly-workers 4 \
  --block-workers 8 \
  --sample-rows 20000
```

## Validate Existing Store

```bash
python3 scripts/build_canonical_feature_store.py \
  --all-months \
  --season-years 2010 2022 \
  --validate-only \
  --require-built
```

## Drift Outputs

The build writes:

- `canonical_monthly_feature_store_v1/drift/canonical_artifact_inventory.csv`
- `canonical_monthly_feature_store_v1/drift/canonical_label_profile.csv`
- `canonical_monthly_feature_store_v1/drift/canonical_feature_distribution_profile.csv`
- `canonical_monthly_feature_store_v1/drift/canonical_drift_profile_manifest.json`

Use these as the baseline for future source changes or new years before scoring or retraining.

## Month/Region Views

The production direction is month-specific, region-specific modeling. Build
lightweight month/region views from the parent feature store instead of
duplicating heavy feature arrays or rebuilding old pair-specific stores.

Old pair compatibility views are deprecated and should not be used for the final
production model path.

```bash
python3 scripts/build_block4_features.py \
  --months aug sep \
  --season-years 2010 2022 \
  --build-month-region-views \
  --execute
```

The final production model path should use region-only views for R1-R7.
