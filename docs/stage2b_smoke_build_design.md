# Stage 2B Tiny Feature Smoke Build

Stage 2B is a bounded smoke test for the new canonical monthly feature-store design.
It is not a heavy parent-store build and it does not train models.

Default mode is plan-only. The script refuses to read raster payloads unless
`--execute-smoke-build` is provided explicitly.

The default smoke row is `2008-01`:

- target month: `2008-01`
- anchor month: `2007-10`
- source window: `2006-11` through `2007-10`
- target label rule: 4x4 block is positive if any raw burned pixel is positive
- target month burned labels are not used as features
- post-anchor source months are not used

The smoke feature subset is intentionally small:

- static: elevation, slope, vegetation type, pyroregion
- dynamic: `fuel_e0`, `clim_precip`, `clim_tmax`, `ign_observed`
- lagged burned-area history through the anchor only
- 3x3 and 5x5 neighborhood summaries with explicit edge handling

Region masks are not created in Stage 2B. The final R1-R7 mask is a parent-store
mask artifact and must not be replaced by an approximate plotting mask during a
smoke build.

Review command:

```bash
python3 scripts/run_stage2b_smoke_build.py --help
```

Plan-only command:

```bash
python3 scripts/run_stage2b_smoke_build.py --print-summary
```

Execution command, only after approval:

```bash
python3 scripts/run_stage2b_smoke_build.py \
  --execute-smoke-build \
  --print-summary
```
