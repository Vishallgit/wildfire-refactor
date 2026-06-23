# Stage 3 Target, Domain, And Region Store

Stage 3 builds the reusable map substrate for the final calendar-month pipeline.
It does not build dynamic/static model features and it does not train models.

The row contract is calendar-month based:

- target rows: `2008-01` through `2022-12`
- training rows: `2008-01` through `2018-12`
- calibration rows: `2019-01` through `2020-12`
- test rows: `2021-01` through `2022-12`, reporting only

Stage 3 outputs live under:

```text
/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/
```

The target label rule is fixed:

```text
4x4 block label = 1 if any raw burned pixel inside that block is positive.
```

The domain mask is built from static land-support layers, then aggregated to
4x4 blocks. Internal missing holes inside Australia are filled as land-domain
zero/no-fire blocks; ocean remains outside domain.

The R1-R7 region mask is a shared block-level artifact. Regional models must
train and infer only inside their own region mask.

Stage 3 has a hard execution guard:

```bash
python3 scripts/run_stage3_target_domain_store.py --print-summary
```

This is plan-only. The actual build requires both:

```bash
--execute-target-domain-build
--allow-heavy-feature-rebuild
```

Approved execution command:

```bash
cd /home/ubuntu/wildfire_refactor
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs
export HDF5_USE_FILE_LOCKING=FALSE

python3 scripts/run_stage3_target_domain_store.py \
  --execute-target-domain-build \
  --allow-heavy-feature-rebuild \
  --workers 8 \
  --write-plan \
  --print-summary
```

Before Stage 4/5/model training, the generated domain and region masks must be
visually reviewed to confirm Australia orientation, ocean masking, and R1-R7
assignment are correct.
