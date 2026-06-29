# September Final Custom-Cap Production Handoff

Final policy ID: `SEP_FINAL_CUSTOM_CAP_ALL_REGION_V1`

Production bundle:

- Lambda: `/home/ubuntu/model_outputs/canonical_monthly_feature_store_v2/models/sep/production_final_custom_cap_v1`
- Local mirror: `models/sep/production_final_custom_cap_v1`

This is the September model to freeze. It is the visually approved all-region custom-cap policy from the 2019-2022 review, packaged so future runs do not train models.

## Production Contract

Future prediction runs should:

1. Build/rebuild the canonical `sep_v2` feature dataset/views.
2. Score using saved artifacts in `production_final_custom_cap_v1`.
3. Apply fixed per-region alert caps.
4. Write final alert outputs/plots.

Future prediction runs should not:

- Train or fine-tune models.
- Recompute policy choices.
- Use labels during prediction.
- Depend on exploratory run folders except as historical audit evidence.

## Frozen Region Policy

Total alert cap per year: `18,500`

| Region | Cap | Frozen source |
|---|---:|---|
| R1 | 2,500 | P48 region crop pairrank, Stage7v2 M60, `crop50_prior50` |
| R2 | 5,000 | P48 region crop pairrank, Stage7v2 M60, `crop_only` |
| R3 | 4,000 | P48 region crop pairrank, Stage7v2 M60, `crop_only` |
| R4 | 3,000 | P48 region crop pairrank, Stage7v2 M60, `crop_only` |
| R5 | 2,000 | P48 region crop pairrank, Stage7v2 M60, `crop_only` |
| R6 | 1,000 | P48 region crop pairrank, Stage7v2 M60, `crop_only` |
| R7 | 500 | R7 P48 rescue-specialist score from frozen K20 core/rescue family |
| R8 | 500 | Train-only 2008-2018 September fire-frequency fallback |

## Bundle Contents

The production bundle contains:

- R1-R6 final crop checkpoints and normalization stats.
- R7 rescue-specialist checkpoint, R7 core crop checkpoint, normalization stats, and high-LGBM rescue source model.
- R8 train-only top-500 fallback row list.
- Fixed policy JSON.
- Artifact inventory with SHA-256 hashes.
- Visual-review evidence and metrics.

Large training/candidate-score folders are intentionally not part of production. They remain on Lambda as audit history, but the production bundle is the only folder future inference should need.

## Visual Approval Evidence

Approved contact sheet:

`models/sep/custom_cap_all_region_visual_review/plots/sep_2019_2022_custom_cap_all_region_visual_review_contact_sheet.png`

Mirrored inside the production bundle:

`models/sep/production_final_custom_cap_v1/evidence/plots/sep_2019_2022_custom_cap_all_region_visual_review_contact_sheet.png`

## Notes

R8 has no trained specialist model in this frozen version. Its top-500 fallback uses only 2008-2018 training-year labels and is stored as a small row-id artifact, so no labels are needed at prediction time.

The historical experiment folders should not be deleted automatically because they are useful for audit/reproducibility. The final production path is separated from them so the operational pipeline can ignore the extra material.
