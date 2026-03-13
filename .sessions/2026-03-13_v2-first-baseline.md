# V2 First Baseline

- Date: 2026-03-13
- Topic: First full training run on the weather-enriched v2 dataset
- Goal: Verify that the completed weather pipeline produces a trainable enriched dataset and establish the first v2 baseline

## Assumptions

- The full SILO weather fetch completed cleanly enough to produce the real `data/wheat_das_2020_2024_v2.parquet`.
- The current linear MSE baseline is still the correct first model to test on v2 before broader retuning.

## Work Done

- Verified the completed `v2` parquet structure.
- Rebuilt prepared artifacts from `v2` using `uv run prepare.py --force`.
- Ran a full 300-second `uv run train.py` on the enriched feature set.
- Recorded the result as a discard because it underperformed the current v1 baseline.

## Verification

- Confirmed `data/wheat_das_2020_2024_v2.parquet` exists with:
  - `382726` rows
  - `96` total columns
  - `86` weather-derived columns
- Confirmed `prepare.py` selected `v2` automatically and produced:
  - `382719` usable rows
  - `91` model features
- Ran the first full v2 baseline:
  - `val_rmse = 1.059099`
  - `val_r2 = -0.176714`
  - `training_seconds = 300.0`
  - `peak_vram_mb = 120.3`

## Failure Modes / Conditions

- The weather pipeline itself appears operational; the poor result points to feature usefulness, scaling, collinearity, or model mismatch rather than a simple wiring failure.
- The current linear model is likely too naive for the enriched feature set.
- Some weather variables may be redundant or need better aggregation or normalization.

## Next Steps

- Inspect the v2 feature set for collinearity, leakage-adjacent behavior, and low-signal variables.
- Re-run a small tuning/model-selection round specifically for v2 instead of assuming the v1 linear winner transfers.
- Consider pruning raw monthly columns in favor of tighter seasonal summaries if the linear model remains unstable.
