# WA Weather Research And Oct ETo Follow-Up

- Date: 2026-03-13
- Topic: Tie the WA weather research into the next compact weather feature comparison
- Goal: Record why a more WA-relevant late-season atmospheric-demand variable was tested and what it achieved

## Assumptions

- The SILO v2 weather pipeline is already complete and producing stable derived columns.
- The current compact weather baseline is the right starting point, but `weather_outseason_rain_mm` is the weakest of the three selected weather variables.
- WA grainbelt yield formation should be more sensitive to season timing and late-season drying-off than to a broad out-of-season rainfall total.

## Research Basis

- DPIRD guidance commonly frames:
  - summer rainfall from `1 Nov` of the previous year
  - growing-season rainfall around `May-Oct`
- DPIRD and GRDC material both point toward timing and stress, not just totals.
- WA-specific candidate feature families from the research note were:
  - break of season
  - false break
  - `Nov-Mar` or `May-Oct` rainfall windows
  - late-season atmospheric demand
  - heat and frost stress
- Within the existing monthly-derived feature set, `weather_oct_et_short_crop_sum_mm` was a practical first proxy for late-season drying pressure.

## Work Done

- Kept the compact `v2` feature-selection path in `prepare.py`.
- Rebuilt the prepared dataset with this feature set:
  - `year`
  - `pred_prob`
  - `area_ha`
  - `centroid_lon`
  - `centroid_lat`
  - `weather_inseason_rain_mm`
  - `weather_inseason_et_short_crop_sum_mm`
  - `weather_oct_et_short_crop_sum_mm`
- Ran a full 300-second training run on the updated compact feature set.

## Verification

- Confirmed the prepared feature metadata matched the intended 8-column feature set.
- Ran the full training workflow end to end and captured the final summary in `run.log`.
- Verified the latest run completed normally without NaN metrics or training instability.

## Results

- Previous kept compact-weather baseline:
  - `val_rmse = 0.799926`
  - `val_r2 = 0.328729`
  - features included `weather_outseason_rain_mm`
- New late-season ETo follow-up:
  - `val_rmse = 0.785399`
  - `val_r2 = 0.352890`
  - `training_seconds = 300.0`
  - `total_seconds = 334.4`
  - `num_steps = 1058129`

## Interpretation

- Replacing broad out-of-season rainfall with October short-crop ETo improved the linear baseline.
- That is consistent with the WA agronomy framing:
  - growing-season water supply matters
  - but late-season atmospheric demand and drying pressure also matter
- This result does not prove October ETo is the best possible late-season feature, only that it is more useful than the prior out-of-season rainfall feature in the current compact pass.

## Failure Modes / Conditions

- This still depends on monthly-derived weather summaries rather than daily timing logic.
- October ETo may be acting as a coarse proxy for multiple processes:
  - heat load
  - evaporative demand
  - dry finish conditions
- The result is only verified for the current fixed split:
  - train `2020-2023`
  - validate `2024`

## Next Steps

- Treat this as the new kept compact-weather baseline.
- Compare it directly against a temperature follow-up such as `weather_sep_tmax_mean_c`.
- After the monthly-variable comparison round, move toward WA-specific daily-derived features:
  - break
  - false break
  - heat
  - frost
