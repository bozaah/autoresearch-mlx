# WA Daily Feature Build

- Date: 2026-03-13
- Topic: Add WA-specific daily-derived timing and stress features to the enriched weather dataset
- Goal: Extend `v2` with daily agronomic signals without disturbing the current locked monthly-weather baseline

## Assumptions

- The current 9-feature monthly-weather model is the control and should remain the default in `prepare.py`.
- WA-specific daily features should be added to `data/wheat_das_2020_2024_v2.parquet`, but not automatically activated for training yet.
- First operational definitions are:
  - break: first date after `25 Apr` with `>=15 mm` rain over `3` days
  - false break: break occurs, then `<10 mm` rain in the next `10` days or a dry spell of `7+` near-rainless days
  - heat: count of days with `tmax > 32C` in `Aug-Nov`
  - frost: count of nights with `tmin < 2C` in `Aug-Oct`

## Work Done

- Extended `weather.py` to derive daily WA features directly from the cached SILO DataDrill daily files.
- Rebuilt `data/wheat_das_2020_2024_v2.parquet` from the local weather cache.
- Kept `prepare.py` defaults unchanged so the current best monthly baseline remains active.

## Added Daily WA Feature Columns

- `weather_break_found_flag`
- `weather_break_after_apr25_days`
- `weather_break_3day_rain_mm`
- `weather_postbreak_10d_rain_mm`
- `weather_postbreak_max_dry_spell_days`
- `weather_false_break_flag`
- `weather_heat_days_aug_nov`
- `weather_frost_nights_aug_oct`

## Verification

- `uv run python -m py_compile weather.py`
- `uv run weather.py build-v2`
- Confirmed the rebuilt `v2` parquet contains all 8 new WA daily columns.
- Ran `uv run prepare.py --force` and verified the existing 9-feature monthly baseline still prepares cleanly.

## Conditions / Failure Modes

- The current false-break rule is a practical repo definition, not a published WA standard.
- No-break seasons are encoded numerically rather than as nulls so later model passes can stay deterministic.
- These features are only as good as the centroid-to-grid approximation and the SILO daily weather fidelity.

## Next Steps

- Run a compact daily-feature experiment round against the locked monthly baseline.
- Start with small additions or replacements, not a full daily-feature dump.
- Keep only daily-derived features that beat the current baseline of:
  - `val_rmse = 0.777855`
  - `val_r2 = 0.365261`
