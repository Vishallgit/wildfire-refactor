# Final selectors for January through August

The [common runner](README.md) uses the local rules and [annual settings](policies/yearly/). [Regional inputs](MASTER.md) are built from the supplied forecast data. These modules contain the execution logic and fitted parameters.

| Month | What is applied |
|---|---|
| [January](portable/early/january.py) | Regional tree scores, rank and geographic rules, annual counts and the matching seasonal arrays where required. The 29 compressed model files contain numeric parameters. |
| [February](portable/early/february.py) | Geographic, historical fire and rank filters, including the published deterministic annual count rules. Region 30 can choose from the whole ranking after the small-pool check. |
| [March](portable/early/) | The published region-specific feature filters, including the seasonal input reader for region 1 and a historical auxiliary model for region 8. |
| [April and May](portable/spring/README.md) | The ordered regional tests, auxiliary risk scores, area and weather calculations and fixed analogue filters. |
| [June](portable/winter/june.py) | Region 1 uses a frozen tree. Nine regions combine exact and coverage scores. Regions 8 and 12 use geographic coverage. Regions 13–17 apply the historical risk rules with rolling predictors. Other regions use ranked prefixes or rank-based bands. |
| [July](portable/winter/july.py) | Rank, interval, spacing and geographic coverage filters with regional fitted risk scores. Region 13 uses 15% in 2025 and 2% otherwise. |
| [August](portable/winter/august.py) | Ranked candidate rules, area and neighbourhood coverage, with fixed models as required. Region 14 has separate annual decisions. Regions 23, 25, 26 and 30 stop for review if the pool reaches 50. |

The June–August parameters are grouped under [portable/winter](portable/winter/). Compressed LightGBM files contain only the fitted trees required by the selectors. June histogram models are numeric NPZ files loaded with pickle disabled. Geographic graphs are generated from the actual block IDs on the WGS84 grid. Each historical region uses its own candidate budget and threshold even when the application code is shared.

Some published policies calculate auxiliary statistics from previous observations at issue time. These operations are part of issuing the forecast. They do not search for new policies or use the target month's fire outcomes.
