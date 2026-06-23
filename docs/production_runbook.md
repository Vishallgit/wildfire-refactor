# Production Runbook

## First Checks

```bash
cd /home/ubuntu/wildfire_refactor
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs

python scripts/check_storage.py \
  --create \
  --allow-ephemeral-output-root
```

Current policy intentionally uses local Lambda instance storage to avoid
persistent storage cost. Outputs may be lost if the instance is restarted or
terminated.

Forbidden output root:

```text
/lambda/nfs/operational-seasonal
```

That is the raw-data root and must remain read-only for generated outputs.

## Current Production Direction

Do not run the old legacy pair-model training path as production.

Stage 6 now means:

```text
month-specific + seven-region specialist training
```

For Aug/Sep/Oct/Nov/Dec, reuse the architecture families recorded in:

```text
models/model_architecture_registry.yaml
```

Jan-Jul are not finalized yet and should remain `to be decided` until those
months are modeled.

## Calendar Contract

The production target range is:

```text
Jan 2008 through Dec 2022
```

The parent feature store must start at:

```text
Nov 2006
```

That start month is required because `Jan 2008` uses an `Oct 2007` anchor, and
the current 12-month input/history window reaches back to `Nov 2006`.

Target values may be used as lagged target-block history features only if they
are before the prediction cutoff. Target-month labels and post-cutoff labels are
forbidden as features.

## Before Heavy Execute

Always do the following first:

1. Confirm the raw data path exists.
2. Confirm `/home/ubuntu/model_outputs` is empty or intentionally reusable.
3. Confirm the parent feature schema has been approved.
4. Confirm lagged target-block history rules are leakage-safe.
5. Ask for explicit approval before rebuilding Stage3/Stage4/Stage5 or training.

## Validation Priorities

- No target-month labels used as features.
- No post-cutoff labels used as features.
- Region specialists train only on data inside their region.
- Train/calibration/test split is preserved.
- Test labels are reporting-only.
- Generated plots use correct Australia orientation and distinct land/ocean
  colors.
