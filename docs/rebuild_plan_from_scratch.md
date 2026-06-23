# Rebuild Plan From Scratch

This document describes the corrected production rebuild order. It replaces the
older six-pair LightGBM rebuild plan.

## Output Root

Use local Lambda instance storage for generated outputs:

```bash
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs
```

Raw data remains read-only:

```text
/lambda/nfs/operational-seasonal
```

## Correct Future Rebuild Order

1. Run metadata-only source inventory and feature calendar checks.
2. Design the parent feature schema, including leakage-safe lagged target-block
   history.
3. Build block-level target labels, candidate universe, land/domain masks, and
   R1-R7 region masks.
4. Build one reusable parent feature store across all needed months.
5. Create lightweight month/region dataset views from the parent feature store.
6. Train month-specific, region-specific models:
   - Aug: use the F8M-style seven-region architecture family.
   - Sep: use the S10C-style S10A/S10B regional architecture family.
   - Oct: use the O6C-style regional fine-blend architecture family.
   - Nov: use the N5C-style regional fine-blend architecture family.
   - Dec: use the D6B-style regional ConvGRU/U-Net specialist family.
   - Jan-Jul: architecture to be decided later.
7. Calibrate region-specific policies using calibration years only.
8. Run fixed test reporting and visual review after model/policy choices are
   fixed.
9. Package reviewed final models with manifests, audits, policies, and drift
   baselines.
10. Use drift/profile checks before trusting future data sources or new years.

## Heavy Stages

The following stages are heavy and must remain behind explicit user approval:

- Building target/candidate/block artifacts.
- Building the parent feature store.
- Building lagged target-block history features.
- Training region-specific models.
- Generating full prediction maps/plots.

## Stage Boundaries

Stage 1 and Stage 2 should be metadata/design work only. They should not:

- Build heavy feature arrays.
- Train models.
- Generate predictions.
- Generate plots.
- Recreate old R&D artifacts.

The first heavy rebuild should happen only after the parent feature schema and
lagged target-block history rules are reviewed.

## Calendar Contract

Production target prediction rows begin at `Jan 2008` and run through
`Dec 2022`.

With the current 12-month input/history window:

- first target month: `Jan 2008`
- first prediction anchor: `Oct 2007`
- earliest required source/history month: `Nov 2006`
- last target month: `Dec 2022`
- last prediction anchor/source month: `Sep 2022`

Lagged target-block history features use prior burned-block labels from the
source/history window only. They must never include the target-month labels or
post-cutoff labels.
