# Production Quickstart

## Setup

```bash
cd /home/ubuntu/wildfire_refactor
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs
```

This writes outputs to local Lambda instance storage. It is cheaper than persistent NFS storage, but outputs may be lost after restart or termination. Copy important final outputs elsewhere before shutting down the instance.

Never set `WILDFIRE_OUTPUT_ROOT` to `/lambda/nfs/operational-seasonal`, `/home/ubuntu/operational-seasonal`, or any subdirectory of either raw-data root.

## Storage Check

```bash
python scripts/check_storage.py \
  --create \
  --allow-ephemeral-output-root
```

## Dry-Run

```bash
python scripts/run_pipeline.py \
  --all-months \
  --season-years 2010 2022 \
  --plot-years 2019 2020 2021 2022 \
  --focus-years 2021 2022 \
  --from-stage 3 \
  --to-stage 8 \
  --save-maps \
  --save-alert-packages \
  --save-contact-sheets \
  --build-combined-all-months \
  --dry-run \
  --write-plan \
  --allow-ephemeral-output-root
```

## Execute

```bash
python scripts/run_pipeline.py \
  --all-months \
  --season-years 2010 2022 \
  --plot-years 2019 2020 2021 2022 \
  --focus-years 2021 2022 \
  --from-stage 3 \
  --to-stage 8 \
  --save-maps \
  --save-alert-packages \
  --save-contact-sheets \
  --build-combined-all-months \
  --execute \
  --write-plan \
  --allow-ephemeral-output-root
```

## Validate

```bash
python scripts/validate_pipeline.py \
  --all-months \
  --season-years 2010 2022 \
  --from-stage 3 \
  --to-stage 8 \
  --require-built \
  --write-summary
```

## Summarize

```bash
python scripts/summarize_pipeline_outputs.py \
  --latest \
  --all-pairs \
  --print-summary \
  --write-summary
```
