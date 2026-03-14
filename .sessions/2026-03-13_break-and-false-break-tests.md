# Break And False-Break Tests

- Date: 2026-03-13
- Topic: First WA daily-feature experiment round
- Goal: Test whether break timing and false-break signals improve the locked monthly-weather baseline

## Assumptions

- The current locked monthly-weather baseline is:
  - `weather_inseason_rain_mm`
  - `weather_inseason_et_short_crop_sum_mm`
  - `weather_oct_et_short_crop_sum_mm`
  - `weather_sep_tmax_mean_c`
- WA timing features should be added one at a time first.
- Lower `val_rmse` remains the keep/discard rule.

## Work Done

- Added `weather_break_after_apr25_days` on top of the monthly-weather baseline and ran a full 300-second training run.
- Added `weather_false_break_flag` on top of that break-timing setup and ran a second full 300-second training run.

## Verification

- Confirmed both prepared feature sets in `.cache/yield_prediction_v1/metadata.json`.
- Verified both runs completed normally with finite validation metrics.

## Results

- Previous kept baseline:
  - `val_rmse = 0.777855`
  - `val_r2 = 0.365261`
- Break timing addition:
  - `val_rmse = 0.774196`
  - `val_r2 = 0.371218`
  - keep
- False-break addition on top of break timing:
  - `val_rmse = 0.776649`
  - `val_r2 = 0.367228`
  - discard

## Interpretation

- Break timing is useful enough to keep.
- The current false-break flag did not add complementary signal on top of break timing.
- That does not prove false break is useless; it only shows this first operational definition was not strong enough in the current compact linear setup.

## Next Steps

- Lock in `weather_break_after_apr25_days` as part of the default compact baseline.
- If continuing the WA daily round, test:
  - `weather_heat_days_aug_nov`
  - then `weather_frost_nights_aug_oct`
