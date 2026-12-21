# Step 9 · Apply the final regional policies

Use `apply_policies.py` to turn the [Step 7 activity forecast](../07_activity_model/README.md) and [Step 8 spatial scores](../08_spatial_model/README.md) into regional block selections. One command covers all **383 month–region combinations**. It applies the released decisions without fitting, searching for or tuning policies.

| Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 39 | 38 | 35 | 33 | 29 | 25 | 26 | 30 | 28 | 28 | 32 | 40 |

## What you need outside GitHub

The repository includes the ranking and selection code, a [registry](policies/registry.json) of the final rules and release hashes, and the [40 December rule files](policies/december). January–November feature-dependent policies call the original monthly selectors in a trusted copy of `model_outputs`. Keep their final regional files, fitted auxiliary models, geographic helpers, reference tables and forecast records together. The checkout alone can calculate the original and expanded lists from Steps 7–8. To generate final alerts for every month, you also need the releases, actual policy inputs and the applicable annual decisions. The blank input files in this repository carry no observations.

## 1. Prepare the environment

Run the commands below from the repository root on Linux. Replace the example paths with your own completed run directories. Set `MODELS` to the folder containing the monthly releases. With the Lambda filesystem mounted, use its existing `model_outputs` directory.

~~~sh
python -m venv .venv-policy
. .venv-policy/bin/activate
python -m pip install -r 09_regional_policies/requirements.txt
export MODELS=/data/model_outputs
python 09_regional_policies/apply_policies.py --month all --model-outputs "$MODELS" --check-assets
~~~

Use Python 3.10–3.12 with assertions enabled. If your machine needs a specific PyTorch build, use a compatible Step 8 environment. Keep the fitted auxiliary models with their compatible library versions. See the [replay environment notes](AUTUMN.md) for the packages used on Linux. Use only trusted releases because the selectors load their Python modules and fitted objects.

A successful check prints 12 counts totalling 383. It checks the final policy identities, selected runtime files and correspondence with the Step 3 labels. A successful check alone cannot confirm the presence of every auxiliary input. The runner checks additional files as each selector opens them.

## 2. Reproduce a saved issue

For a quick check on the original model store, rerun a historical region or the entire December 2026 forecast. These commands read the archived pre-outcome forecasts. Use a separate writable output directory.

~~~sh
python 09_regional_policies/apply_policies.py --month May --region 1 --year 2025 \
  --model-outputs "$MODELS" --archive --compare --output-dir /data/policy_checks

python 09_regional_policies/apply_policies.py --month December --year 2026 \
  --model-outputs "$MODELS" --archive --compare --output-dir /data/policy_checks
~~~

`--compare` recomputes the original and filtered lists and compares both sets of block IDs against the saved selections. It never substitutes the expected alerts for missing predictor data. A difference stops the run. Comparisons use the January–November 2021–2025 reference releases or December 2026. Use separate commands for different years. A historical campaign whose input arrays were removed needs those files restored first.

## 3. Start a new forecast

Set the five paths to the folders containing the completed manifests from the same forecast year. Supply the Step 6 spatial or combined fit used by Step 8. The October and November policies also read recent historical burned area from the input data folder.

~~~sh
export TARGETS=/data/targets/train_2027_RUN
export FEATURES=/data/features/both_2027_RUN
export FIT=/data/preprocessing/fit_2027_RUN
export ACTIVITY=/data/activity/forecast_2027_RUN
export SPATIAL=/data/spatial/forecast_2027_RUN
export WORK=/data/policy_scratch
mkdir -p "$WORK"
~~~

First try a single region. December `10.0` is R10 and `10.1` is R40. Always pass the external region label, including the decimal point where present.

~~~sh
python 09_regional_policies/apply_policies.py --month December --year 2027 --region 10.1 \
  --activity-dir "$ACTIVITY" --spatial-dir "$SPATIAL" \
  --features-dir "$FEATURES" --fit-dir "$FIT" --output-dir /data/policy_results
~~~

For an inspection of the original and expanded lists only, add `--candidates-only`. This skips the final filters. August region 14 still needs its reviewed expansion setting for a new year.

~~~sh
python 09_regional_policies/apply_policies.py --month January --year 2027 \
  --activity-dir "$ACTIVITY" --spatial-dir "$SPATIAL" --candidates-only
~~~

## 4. Supply the annual decisions

Generate an empty form from the actual September–November policy registries. The command creates a new file and refuses to overwrite an existing one. Fill it with the approved values for this forecast year. A blank form cannot issue forecasts.

~~~sh
python 09_regional_policies/issue_settings.py --year 2027 --model-outputs "$MODELS" \
  --output /data/issue_2027.json
~~~

| When | What to supply in the relevant month's `settings` |
|---|---|
| June regions 13–17 after 2026 | Under `prior_runs`, give the persistent June forecast directory for each earlier year starting in 2026. Keep its inputs, scores and receipts accessible via their original paths. |
| August region 14 after 2025 | Complete `august_r14` with the approved multiplier, retention percentage and reference. [Allowed decisions](MONTHLY.md) |
| September–November after 2025 | Enter the annual percentages for 9, 12 and 15 regions respectively. Complete the month-specific approvals and source reviews described in the [annual settings guide](AUTUMN.md). |
| December region 24 after 2026 | Enter the approved integer `region24_stop` and the approval reference. Earlier stop counts are part of the release. |

The top-level `year` must match the command. The `months` keys are strings from `"1"` to `"12"`. For a single month, supply only its required entries. An optional `run` alongside `settings` points to an existing native campaign. For example, the following file identifies a restored January campaign.

~~~json
{
  "year": 2025,
  "months": {
    "1": {"run": "/data/restored/january/runs/20261018T014600Z"}
  }
}
~~~

With `--archive`, the campaign supplies the original forecasts. With Step 7 and Step 8 directories, the campaign supplies only the corresponding regional feature context. Its geography and data vintage must match the new forecast.

## 5. Run every region

Use `--month all` when each input run covers all 12 months of one issue year. For separate monthly runs use the month name and the corresponding input folders. Omit `--save-june-run` for months other than June.

~~~sh
python 09_regional_policies/apply_policies.py --month all --year 2027 \
  --model-outputs "$MODELS" --config /data/issue_2027.json \
  --targets-dir "$TARGETS" --features-dir "$FEATURES" --fit-dir "$FIT" \
  --activity-dir "$ACTIVITY" --spatial-dir "$SPATIAL" \
  --data-dir /data/input_data --scratch-dir "$WORK" \
  --save-june-run /data/issue_archive/june_2027 \
  --output-dir /data/policy_results
~~~

For the first June run in 2026, choose a fresh permanent folder with `--save-june-run`. Keep it at that location for later forecasts. The option retains the forecast and feature context for regions 13–17. It can consume substantial storage. Other temporary contexts are removed when the selection finishes.

| Input guide | What the selector needs |
|---|---|
| [January–August](MONTHLY.md) | Exact production editions, the February fallback release locations and the special annual cases. January and March also use fitted seasonal statistics. |
| [January–November regional inputs](MASTER.md) | Step 4 training targets, Step 5 in both mode, regional geometry and previous fire history. Plan local storage for the temporary regional files. |
| [September–November](AUTUMN.md) | Provide the whole month even with `--region`. The command preserves the release order and exports the requested region. For 2021–2025 use the frozen historical campaigns. |
| [Recent fire history](HISTORY.md) | October and November use nine additional months of observed fire history, ending at the forecast cutoff. |
| [December](DECEMBER.md) | The 40 included policies use the Step 5 forecast window and the matching Step 6 fit. No January–November release is needed to issue December on its own. |

## 6. Read the results

For each region the runner ranks every geographic block by descending spatial logit, breaking ties by ascending global block ID. The original count is the Step 7 activity mean rounded half up in January–November and rounded up in December. The regional rules determine the starting candidate count. Some regions use geographic fractions, fixed minimum activity or seeded counts. A candidate list can be smaller than the original list.

| File under `MM_month/Rnn/` | Contents |
|---|---|
| `original.csv` | The original 1× selection in spatial rank order |
| `candidates.csv` | Starting list before the final regional rules |
| `policy.csv` | Blocks selected by the final regional policy |
| `combined.csv` | One row per selected regional block with separate original and policy flags |
| `selections.npz` | The same block ID arrays for programmatic use |
| `selection_summary.json` | Counts, overlap, release method, settings, forecast identity and file hashes |

Coordinates are the centres of the full 4 × 4 blocks. A block crossing a regional boundary can appear in two regional outputs. Preserve both records for later national consolidation. For a region, the combined count equals original plus policy minus overlap.

Only use runs with `status` set to `COMPLETE` in the top-level `manifest.json`. A full annual run contains 383 regional entries. A `candidates` run contains no final decisions. A failed run stays in a separate `.partial` folder. Resolve the reported data, version or approval problem and start a new run.

## Verification

~~~sh
python -m unittest discover -s 09_regional_policies/tests -v
~~~

The tests include a synthetic annual run with all 383 regional forecasts, calendar and geometry checks, seasonal statistics, recent fire observations, missing approvals and regional selection rules. The optional [December test](DECEMBER.md) reads the real archive. The [verification record](VERIFICATION.md) separates historical block ID comparisons from tests of rebuilt inputs. Historical agreement cannot establish that missing data or a newly trained model will reproduce the same alerts.
