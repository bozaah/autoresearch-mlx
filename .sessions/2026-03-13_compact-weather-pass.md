# Compact Weather Pass

- Date: 2026-03-13
- Topic: Reduce the weather feature set to a compact first-pass subset
- Goal: Replace the weak all-weather-column `v2` baseline with a smaller, more defensible weather feature set

## Assumptions

- The full `v2` weather pipeline is working.
- The poor first `v2` result came from feature overload and redundancy rather than the weather data being useless.
- The first compact pass should use:
  - `weather_inseason_rain_mm`
  - `weather_outseason_rain_mm`
  - `weather_inseason_et_short_crop_sum_mm`

## Work Done

- Changed `prepare.py` so the enriched path uses:
  - base features
  - the three selected compact weather features
- Rebuilt the prepared dataset from `v2`.
- Ran a full 300-second training run on the compact 8-feature set.

## Verification

- Confirmed `prepare.py` selected exactly `8` features:
  - `year`
  - `pred_prob`
  - `area_ha`
  - `centroid_lon`
  - `centroid_lat`
  - `weather_inseason_rain_mm`
  - `weather_outseason_rain_mm`
  - `weather_inseason_et_short_crop_sum_mm`
- Ran a full `uv run train.py` on the compact weather set.

## Results

- Previous kept baseline:
  - `val_rmse = 0.926608`
  - `val_r2 = 0.099279`
- First full-weather `v2` baseline:
  - `val_rmse = 1.059099`
  - `val_r2 = -0.176714`
  - discarded
- New compact-weather kept baseline:
  - `val_rmse = 0.799926`
  - `val_r2 = 0.328729`
  - `training_seconds = 300.0`
  - `peak_vram_mb = 11.7`

## Failure Modes / Conditions

- This is still a linear model, so there may be additional gains available from nonlinear structure once the compact feature set is settled.
- The chosen compact weather pass is opinionated and may still miss some useful late-season or heat-stress detail.
- `weather_outseason_rain_mm` was weaker in EDA than the other two selected weather variables, so it remains a candidate for replacement in future passes.

## Next Steps

- Treat the compact weather pass as the new working baseline.
- Run a small model-selection round on this compact feature set if needed.
- Consider swapping `outseason rain` for a late-season rainfall or VPD-style variable in a later comparison.
