# Stage 1 Data Contract

Generated at UTC: `2026-06-20T05:18:47.930657+00:00`
Overall status: `PASS`

## Calendar Contract

- Target prediction months: `2008-01` through `2022-12`
- Parent source/history months: `2006-11` through `2022-09`
- First anchor: `2007-10`
- Last anchor: `2022-09`
- Input/history window months: `12`

For `Jan 2008`, the anchor is `Oct 2007`. With a 12-month input/history window, the earliest source/history month is `Nov 2006`.

## Split Contract

- Training and drift-reference rows: `2008-01` through `2018-12`
- Calibration rows: `2019-01` through `2020-12`
- Test/reporting rows: `2021-01` through `2022-12`

Lagged burned-area target blocks may be used as features only when the source month is at or before the row cutoff anchor. Target-month and post-cutoff burned labels are forbidden as features.

## Output Files

- Feature inventory: `/home/ubuntu/model_outputs/stage1_source_inventory/feature_date_inventory.csv`
- Schema audit: `/home/ubuntu/model_outputs/stage1_source_inventory/schema_resolution_audit.csv`
- Target calendar audit: `/home/ubuntu/model_outputs/stage1_source_inventory/target_calendar.csv`
- Validation report: `/home/ubuntu/model_outputs/stage1_source_inventory/stage1_validation_report.json`
- Reproducibility stamp: `/home/ubuntu/model_outputs/stage1_source_inventory/reproducibility_stamp.json`

## Checks

- `OK` metadata_only_read_policy: Stage 1 used h5py metadata and small time/band coordinate reads only; no raster payload arrays were loaded.
- `OK` feature_inventory_missingness: 0 source rows have missing required months or bad static coverage.
- `OK` schema_resolution: 0 fatal schema rows; 13 dtype/orientation warnings.
- `OK` target_calendar_validity: 0 invalid target months across 2008-01..2022-12.
- `OK` lagged_target_history_cutoff_rule: Every target row uses anchor = target minus 3 months, and all lookback months are <= anchor.
- `OK` final_training_split_contract: train=2008-01..2018-12 (132 months), calibration=2019-01..2020-12 (24 months), test=2021-01..2022-12 reporting only (24 months)

## Exact Commands

```bash
cd /home/ubuntu/wildfire_refactor
```
```bash
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs
```
```bash
python3 scripts/run_stage1_source_inventory.py --write-doc --print-summary
```
```bash
python3 scripts/month_modeling_preflight_check.py --stage1-root /home/ubuntu/model_outputs/stage1_source_inventory --check-calendar --check-schema --check-missingness
```
