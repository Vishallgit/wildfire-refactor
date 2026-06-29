# SEP_FINAL_CUSTOM_CAP_ALL_REGION_V1

Frozen September custom-cap all-region production bundle.

This bundle is intentionally small. It contains saved model weights,
normalization stats, the fixed per-region policy/caps, R8 train-only fallback
rows, and visual-review evidence. It does not require model training.

Production contract:

1. Rebuild Sep V2 features for the target prediction year.
2. Score with the saved artifacts in this bundle.
3. Apply the fixed caps in `policy/sep_final_custom_cap_policy.json`.
4. Do not use labels or run model fitting during prediction.

Total alert cap per year: 18,500.
