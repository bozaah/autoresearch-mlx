# October ETo Plus September Tmax Addition Test

- Date: 2026-03-13
- Topic: Test whether September maximum temperature adds complementary signal on top of the current October ETo compact-weather winner
- Goal: Run the last worthwhile monthly-derived weather comparison before shifting to WA-specific daily timing features

## Assumptions

- The current kept compact-weather baseline uses:
  - `weather_inseason_rain_mm`
  - `weather_inseason_et_short_crop_sum_mm`
  - `weather_oct_et_short_crop_sum_mm`
- `weather_sep_tmax_mean_c` and `weather_oct_et_short_crop_sum_mm` may overlap, but they could still capture different parts of late-season stress.
- A small improvement is still worth keeping if it is verified end to end on the fixed 2024 holdout.

## Work Done

- Rebuilt the prepared dataset with this 9-feature set:
  - `year`
  - `pred_prob`
  - `area_ha`
  - `centroid_lon`
  - `centroid_lat`
  - `weather_inseason_rain_mm`
  - `weather_inseason_et_short_crop_sum_mm`
  - `weather_oct_et_short_crop_sum_mm`
  - `weather_sep_tmax_mean_c`
- Ran a full 300-second training run on the combined compact-weather set.

## Verification

- Confirmed the prepared metadata included both `weather_oct_et_short_crop_sum_mm` and `weather_sep_tmax_mean_c`.
- Verified the run completed normally with finite validation metrics.

## Results

- Previous kept baseline:
  - `val_rmse = 0.785399`
  - `val_r2 = 0.352890`
- Addition test with both late-season stress variables:
  - `val_rmse = 0.777855`
  - `val_r2 = 0.365261`
  - `training_seconds = 300.0`
  - `total_seconds = 332.5`
  - `num_steps = 1030871`
  - `num_params = 10`

## Interpretation

- September Tmax adds useful signal on top of October short-crop ETo in the compact linear pass.
- The two columns are not purely redundant in the current setup.
- This is now the strongest verified monthly-derived compact weather baseline in the repo.

## Failure Modes / Conditions

- This remains a fixed-split result:
  - train `2020-2023`
  - validate `2024`
- The gain is real but modest, so it should not distract from the next higher-ROI step of daily-derived WA timing features.

## Next Steps

- Treat this as the new kept compact-weather baseline.
- Stop monthly weather swapping for now.
- Move to WA-specific daily-derived features such as:
  - break date
  - false break
  - heat stress
  - frost stress
