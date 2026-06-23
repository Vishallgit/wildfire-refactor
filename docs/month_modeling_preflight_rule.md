# Month Modelling Preflight Rule

Before training any monthly regional model, run the month-modelling preflight gate.

This rule exists because modelling must never silently choose the wrong cutoff month,
fall back to weaker inputs, or rebuild heavy features without explicit approval.

## Required Before Any Month Model

1. State the target month and its calendar-year convention.
2. State the latest allowed feature month.
3. Verify the parent canonical feature store has the required actual heavy arrays.
4. Verify target labels exist for train, calibration, and test years.
5. Verify the split contract:
   - train/drift reference: Jan 2008-Dec 2018
   - calibration: Jan 2019-Dec 2020
   - test/reporting only: Jan 2021-Dec 2022
6. Verify no test labels are used for model, feature, threshold, or policy selection.
7. Verify all seven regional masks are present and nonempty.
8. Refuse to start modelling if Stage3/Stage4/Stage5 rebuild is required, unless the user explicitly approved it.

## Canonical Cutoff Map

The latest allowed feature anchor for each target month is:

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

For example, for a January target using the fire-season convention:

- season_year 2019 means target month Jan 2020
- latest allowed feature month is Oct 2019
- Nov 2019, Dec 2019, and Jan 2020 are forbidden

## Command

```bash
cd /home/ubuntu/wildfire_refactor
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs

python3 scripts/month_modeling_preflight_check.py \
  --month jan \
  --season-years 2010 2022 \
  --require-heavy-arrays \
  --write-audit
```

If this fails, do not train. Fix the missing prerequisite or ask the user before any heavy rebuild.

## Heavy Rebuild Rule

If the preflight reports missing Stage3/Stage4/Stage5 arrays, stop and ask the user.
Do not rebuild those arrays unless the user explicitly approves it for the current task.
