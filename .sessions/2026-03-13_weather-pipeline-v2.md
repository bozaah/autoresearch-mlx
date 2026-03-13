# Weather Pipeline V2

- Date: 2026-03-13
- Topic: Implement SILO DataDrill sourcing and v2 enriched dataset construction
- Goal: Add a reproducible weather pipeline that can fetch raw weather separately, derive monthly and seasonal covariates, and write a new enriched parquet without mutating the base dataset

## Assumptions

- Weather should be sourced from SILO `DataDrill`, not station-based `PatchedPoint`.
- Harvest year logic is fixed:
  - in-season = `May-Oct` of harvest year
  - out-of-season = `Nov-Dec` of `year-1` plus `Jan-Apr` of harvest year
- Weather sourcing, monthly aggregation, and feature derivation should be separate reproducible steps.

## Work Done

- Added `weather.py` with subcommands for:
  - raw SILO daily fetch by snapped `0.05°` grid cell
  - monthly weather aggregation
  - v2 parquet build
- Added a partial-build mode and output-path override so the weather pipeline can be verified on a sample without overwriting the full target.
- Generalized `prepare.py` to:
  - prefer `data/wheat_das_2020_2024_v2.parquet` when present
  - select numeric non-leaky columns automatically as model features
  - preserve the current v1 behavior when only the base parquet exists
- Updated repo docs and operating instructions to include the weather workflow.

## Verification

- Ran `uv run python -m py_compile prepare.py weather.py train.py`.
- Ran `uv run prepare.py --force --data-path data/wheat_das_2020_2024.parquet` successfully after generalizing feature selection.
- Ran a live SILO sample request and confirmed the `DataDrill` CSV response structure with daily rainfall, temperature, vapour pressure, radiation, and `et_short_crop`.
- Ran `uv run weather.py all --username crop_optimiser_dev@example.com --limit-grids 3 --overwrite --allow-partial --output-path /tmp/wheat_das_2020_2024_v2_sample.parquet`.
- Confirmed that the sample run:
  - fetched 3 raw grid-cell files
  - wrote a monthly weather parquet
  - built a partial v2 parquet with weather columns

## Failure Modes / Conditions

- A partial sample v2 parquet is not expected to be training-ready if it does not contain both the training and validation years.
- Full v2 construction still requires fetching all required grid cells, not just the sample subset.
- The current v2 weather feature set does not yet include soil moisture or more advanced agronomic transforms.

## Next Steps

- Run the full `weather.py all` pipeline across all snapped grid cells.
- Build the full `data/wheat_das_2020_2024_v2.parquet`.
- Re-run `uv run prepare.py` and then resume the model experiment loop on the enriched feature set.
