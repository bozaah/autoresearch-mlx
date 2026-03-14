# Heat And Frost Tests

- Date: 2026-03-14
- Topic: Continue the WA daily-feature round after the break-timing win
- Goal: Test heat and frost stress counts against the kept break-timing baseline

## Assumptions

- The kept control entering this round was:
  - `val_rmse = 0.774196`
  - `val_r2 = 0.371218`
- Heat and frost should be tested one at a time on top of the break-timing baseline.

## Work Done

- Added `weather_heat_days_aug_nov` to the baseline and ran a full 300-second training run.
- Added `weather_frost_nights_aug_oct` to the baseline and ran a full 300-second training run.

## Verification

- Confirmed both prepared feature sets in `.cache/yield_prediction_v1/metadata.json`.
- Verified both runs completed normally with finite validation metrics.

## Results

- Break-timing baseline:
  - `val_rmse = 0.774196`
  - `val_r2 = 0.371218`
- Heat addition:
  - `val_rmse = 0.784132`
  - `val_r2 = 0.354975`
  - discard
- Frost addition:
  - `val_rmse = 0.773658`
  - `val_r2 = 0.372093`
  - keep

## Interpretation

- The simple heat-days feature is too blunt in the current compact linear setup and likely overlaps with the existing late-season stress terms.
- Frost nights add a small but real gain on top of break timing.
- The current best compact baseline now combines:
  - monthly water and demand terms
  - break timing
  - frost stress

## Next Steps

- Keep `weather_frost_nights_aug_oct` in the default compact baseline.
- Treat the current score as the new control:
  - `val_rmse = 0.773658`
  - `val_r2 = 0.372093`
- If continuing the WA pass, consider:
  - refining false-break rather than using the current binary rule
  - testing one more targeted daily feature rather than broad feature expansion
