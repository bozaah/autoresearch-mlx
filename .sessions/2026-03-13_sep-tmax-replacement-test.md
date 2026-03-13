# September Tmax Replacement Test

- Date: 2026-03-13
- Topic: Test whether September maximum temperature is a better compact late-season stress feature than October short-crop ETo
- Goal: Compare a like-for-like feature replacement against the current kept compact weather baseline

## Assumptions

- The strongest current compact baseline uses:
  - `weather_inseason_rain_mm`
  - `weather_inseason_et_short_crop_sum_mm`
  - `weather_oct_et_short_crop_sum_mm`
- `weather_sep_tmax_mean_c` is a plausible alternative late-season stress proxy for WA wheat.
- The cleanest comparison is replacement, not addition, because both columns are likely correlated stress features.

## Work Done

- Rebuilt the prepared dataset with this 8-feature set:
  - `year`
  - `pred_prob`
  - `area_ha`
  - `centroid_lon`
  - `centroid_lat`
  - `weather_inseason_rain_mm`
  - `weather_inseason_et_short_crop_sum_mm`
  - `weather_sep_tmax_mean_c`
- Ran a full 300-second training run on that replacement set.

## Verification

- Confirmed the prepared metadata listed `weather_sep_tmax_mean_c` and did not include `weather_oct_et_short_crop_sum_mm`.
- Verified the run completed normally with finite validation metrics.

## Results

- Current kept baseline with October ETo:
  - `val_rmse = 0.785399`
  - `val_r2 = 0.352890`
- September Tmax replacement:
  - `val_rmse = 0.786393`
  - `val_r2 = 0.351251`
  - `training_seconds = 300.0`
  - `total_seconds = 334.5`
  - `num_steps = 1062316`

## Interpretation

- `weather_sep_tmax_mean_c` was competitive but slightly worse than `weather_oct_et_short_crop_sum_mm`.
- The difference is small, but under the repo rule we keep the lower-RMSE winner.
- For the current linear compact pass, October ETo remains the stronger late-season stress proxy.

## Failure Modes / Conditions

- This is still only one fixed split:
  - train `2020-2023`
  - validate `2024`
- The two features may still be complementary in a follow-up addition test, but this run does not establish that.

## Next Steps

- Keep the default compact weather baseline unchanged.
- If we want one more monthly-derived comparison, test adding `weather_sep_tmax_mean_c` on top of the current October ETo winner.
- Otherwise shift effort to WA-specific daily-derived timing features.
