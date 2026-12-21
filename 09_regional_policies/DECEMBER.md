# December regional selection

The 40 final rule files in [policies/december](policies/december) contain 3,380 ordered stages. They cover regions 1–39 with 10 split into `10.0` and `10.1`. Use the exact external label as text. Step 3 folder R10 corresponds to `10.0` and R40 to `10.1`.

## Apply a policy

Use the [common runner](README.md) to rank blocks and produce the combined lists. The following example illustrates the December module interface for a single region. Run it from the repository root after substituting the actual feature and fit folders, the Step 7 model mean, and the Step 8 output arrays.

~~~python
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0, "09_regional_policies")
from selection import rank, combine
from december_features import build
from december_policy import select

year, label = 2026, "10.1"
features_dir = Path("/data/features/both_2026_RUN")
fit_dir = Path("/data/preprocessing/fit_2026_RUN")
activity = Path("/data/activity/activity_2026_RUN/12_december/R40")
spatial = Path("/data/spatial/spatial_2026_RUN/12_december/R40")
mean = json.loads((activity / "FORECAST.json").read_text())["distribution"]["mean"]
ids = np.load(spatial / "global_block_id.npy", allow_pickle=False)
scores = np.load(spatial / "raw_logits.npy", allow_pickle=False)

ranking = rank(12, label, year, mean, ids, scores)
features = build(features_dir, fit_dir, label, year, ranking.candidates, full_ids=ids)
kept = select(label, year, ranking.candidates, features, full_ids=ids, logits=scores)
combined = combine(ranking, ranking.original, kept, 12, label)
print(len(ranking.original), len(ranking.candidates), len(kept), len(combined))
~~~

Use a Step 5 forecast or combined extraction and the matching Step 6 spatial or combined fit. The builder uses the September cutoff, 24 months of features and the regional area weights. It calculates each requested column in candidate order. If you already have the original December `POLICY_FEATURES.npz` for those same inputs, you can use `december_policy.load_features(path, ranking.candidates)` instead of `build`. The file must have unique integer `block_ids`, unique Unicode `feature_names` and a numeric `values` matrix with one row per ID and one column per name. Region 17 has no external feature requirements.

The selector calculates percentile ranks over all geographic scores before taking the candidate subset. Each filtering stage computes its cutoffs from the candidates that survived the previous stage. Missing values and constant columns abstain. The saved rules determine how to combine predicates and when to stop. For December region 24, the release contains stop counts for 2021–2026. A subsequent year requires an explicitly approved integer `approved_stop`. Keep the activity count, regional label, year, input dates and block order aligned across the input runs.

## Verification

Run the synthetic checks with the following command.

~~~sh
python -m unittest discover -s 09_regional_policies/tests -p test_december.py -v
~~~

For exact December 2026 replay, set `DECEMBER_ARCHIVE_2026` to the original forecast run directory containing `regions/` and `policy_runs/`, then run the same command. The optional test reads the archived scores and policy inputs. It compares the three output lists against the corresponding frozen selections only after calculation. It needs no observations from the forecast month.

The December 2026 replay matched all 40 ordered model lists, all 40 ordered regional policy selections and all 40 regional unions. It used the archived forecast-time feature files. Synthetic comparisons of the Step 5–6 feature adapter matched the original numerical routines for all 363 external columns. Rebuilding the historical features from the original input files requires those inputs separately.
