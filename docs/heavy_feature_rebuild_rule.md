# Heavy Feature Rebuild Rule

For monthly modelling, do not rebuild heavy Stage3/Stage4/Stage5 feature roots unless the user explicitly approves it first.

Default behavior:

- Reuse existing roots under `WILDFIRE_OUTPUT_ROOT` when they validate.
- Use canonical month-view manifests when possible.
- Build only lightweight views, plots, summaries, policies, and model outputs unless approval is given.

Protected heavy roots include:

- `raw_target_fireseason_2005_2022_v1`
- `raw_cell_candidate_universe_prior_aso_ge1_fireseason_v1`
- `raw_cell_dynamic_anchor_fireseason_v1`
- `raw_cell_static_history_fireseason_v1`
- `block4_shared_feature_store_fireseason_v1`

`scripts/build_canonical_feature_store.py` refuses Stage3/Stage4/Stage5 rebuilds in execute mode unless the command includes:

```bash
--allow-heavy-feature-rebuild
```

Only add that flag after the user has approved the heavy rebuild for the current modelling task.
