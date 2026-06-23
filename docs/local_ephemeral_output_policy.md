# Local Ephemeral Output Policy

## Why Local Output

Current heavy rebuilds should write model outputs to local Lambda instance storage to avoid persistent NFS storage cost.

Recommended output root:

```bash
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs
```

Alternative local output root:

```bash
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/wildfire_model_outputs
```

## What Gets Lost

Local Lambda instance storage can be lost when the instance is restarted or terminated. Copy important final outputs, run manifests, summaries, and alert packages elsewhere before shutting down the instance.

## Forbidden Output Roots

Do not set `WILDFIRE_OUTPUT_ROOT` to either raw-data root or any subdirectory:

- `/lambda/nfs/operational-seasonal`
- `/home/ubuntu/operational-seasonal`

The raw-data roots are read-only inputs for this refactor and must not receive model outputs.

## Full Rebuild Command

```bash
cd /home/ubuntu/wildfire_refactor
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs

python scripts/check_storage.py \
  --create \
  --allow-ephemeral-output-root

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

## Validation Command

```bash
python scripts/validate_pipeline.py \
  --all-months \
  --season-years 2010 2022 \
  --from-stage 3 \
  --to-stage 8 \
  --require-built \
  --write-summary
```

## Summarize Command

```bash
python scripts/summarize_pipeline_outputs.py \
  --latest \
  --all-pairs \
  --print-summary \
  --write-summary
```
