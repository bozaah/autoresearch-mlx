# Long False-Break Test

- Date: 2026-03-14
- Topic: Refine the false-break feature using a longer follow-up period
- Goal: Test whether a longer agronomic horizon makes false break useful on top of the kept WA-aware baseline

## Assumptions

- The short-horizon false-break rule was too weak.
- A longer post-break follow-up period is more agronomically plausible.
- The current kept baseline entering this run was:
  - `val_rmse = 0.773658`
  - `val_r2 = 0.372093`

## Work Done

- Extended `weather.py` with a second false-break definition based on:
  - `21` post-break days
  - `<25 mm` rain in that window, or
  - a `10+` day near-rainless spell
- Rebuilt `data/wheat_das_2020_2024_v2.parquet`.
- Added `weather_false_break_long_flag` on top of the kept break-plus-frost baseline and ran a full 300-second training run.

## Verification

- Confirmed the rebuilt `v2` parquet contains:
  - `weather_postbreak_21d_rain_mm`
  - `weather_false_break_long_flag`
- Verified the prepared metadata includes `weather_false_break_long_flag`.
- Verified the run completed normally with finite validation metrics.

## Results

- Kept break-plus-frost baseline:
  - `val_rmse = 0.773658`
  - `val_r2 = 0.372093`
- Long-horizon false-break addition:
  - `val_rmse = 0.781539`
  - `val_r2 = 0.359234`
  - discard

## Interpretation

- A longer follow-up period alone did not rescue the false-break feature.
- The current false-break framing is still too blunt for this model and feature set.
- The next refinement probably needs a more specific event structure rather than only a longer rain/dry window.

## Next Steps

- Keep the current baseline unchanged.
- If false break is revisited, consider a more structured definition such as:
  - break occurs early
  - enough rain for germination
  - then a materially dry establishment period
  - optionally with heat load during that dry spell
