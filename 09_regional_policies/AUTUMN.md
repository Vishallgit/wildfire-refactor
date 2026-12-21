# September, October and November

See the [standalone selectors and annual settings](portable/autumn/README.md) and [recent fire history requirements](HISTORY.md). The [main command](README.md) builds every region in the selected month before applying the regional rules. It uses only the local package and your inputs.

For a new issue, generate the local settings form with `python 09_regional_policies/issue_settings.py --year 2027 --output issue_2027.json`. Fill the approved values for the requested year. The runner checks month, year, approval reference and the exact set of reviewed regions before building the monthly inputs.

| Month | Required decisions |
|---|---|
| September | Nine percentages with up to two decimal places. |
| October | Twelve integer percentages. Confirm the review date, region 28 decision and 2025 auxiliary model key. |
| November | Fifteen positive integer percentages. Confirm the review date and historical rules. |

Use the original saved settings for 2021–2025. Those years reject manual overrides.
