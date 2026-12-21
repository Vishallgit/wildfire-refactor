# Recent fire history for October and November

For a new October or November issue built from Steps 4–8, add `--data-dir /data/input_data` to [the Step 9 command](README.md). Supply real observations in `01_target/MODIS_VNP64A1_BA_005_Aus.nc` under that directory. The Step 4 training archive ends in the preceding year's model month. The regional policies also use nine more months of observed fire activity.

| Issue | Last Step 4 training month | Additional observations, inclusive |
| --- | --- | --- |
| October 2027 | October 2026 | November 2026 to July 2027 |
| November 2027 | November 2026 | December 2026 to August 2027 |

The dates shift with the issue year. Step 9 reads each of the nine national planes once using the Step 4 reader. It applies the **forecast month's regions** to all nine dates, preserving both fragments where a block crosses a boundary. It checks each region's membership and block order against the [temporary master](MASTER.md). Missing dates stop the run. Unknown observations keep their Step 4 labels.

Only the temporary policy inputs receive these extra labels. The training archive stays unchanged. No fire observations after the three-month predictor cutoff enter the calculations. Historical comparisons use their original archived policy inputs. For 2021–2025 only, supplying no data folder preserves the historical fallback for unavailable recent labels. A new issue requires the additional observations.
