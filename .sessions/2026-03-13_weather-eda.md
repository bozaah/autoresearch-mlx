# Weather EDA

- Date: 2026-03-13
- Topic: Exploratory analysis of the SILO-derived weather features in `v2`
- Goal: Decide which weather variables belong in the first serious weather feature pass instead of carrying all 86 derived weather columns forward

## Assumptions

- The `v2` parquet is structurally correct and contains the intended monthly plus seasonal SILO features.
- The current goal is feature selection and interpretation, not exhaustive modeling.
- Correlation with yield is useful as a screening tool, but not sufficient on its own for final inclusion decisions.

## Work Done

- Profiled the weather feature block in `data/wheat_das_2020_2024_v2.parquet`.
- Checked missingness and variance across the weather columns.
- Measured overall correlation with yield and within-year correlation to reduce year-to-year confounding.
- Derived a simple VPD proxy from monthly `tmax`, `tmin`, and vapour pressure.
- Compared annual, in-season, and out-of-season weather aggregates and checked redundancy between candidate summaries.

## Core Findings

- Missingness was not the issue:
  - the weather columns appeared complete for the main dataset rows
  - the first weak `v2` model result is not explained by missing SILO values
- Growing-season rainfall is the clearest single weather signal:
  - `weather_inseason_rain_mm`
  - overall correlation with yield: `0.6228`
  - within-year correlation with yield: `0.5532`
- Annual rainfall is useful, but mostly a more redundant version of growing-season rainfall:
  - annual rainfall overall correlation: `0.5463`
  - annual vs growing-season rainfall correlation: `0.9123`
- Out-of-season rainfall looked weak:
  - overall correlation: `0.0821`
  - within-year correlation: `-0.0136`
- ETo carries real negative signal, especially in season:
  - in-season `et_short_crop` correlation: `-0.4858`
  - out-of-season `et_short_crop` correlation: `-0.3250`
- Derived VPD also carries real negative signal:
  - in-season VPD correlation: `-0.4814`
  - annual VPD correlation: `-0.3655`
- But ETo and VPD are highly redundant in this dataset:
  - in-season `ETo` vs in-season `VPD`: `0.9835`
  - out-of-season `ETo` vs out-of-season `VPD`: `0.9827`
- Monthly rainfall in late season looked stronger than early-season monthly rainfall:
  - `jul`: `0.4141`
  - `aug`: `0.4223`
  - `sep`: `0.4296`
  - `oct`: `0.4205`
- Monthly hot/dry signals were consistently negative:
  - `weather_oct_et_short_crop_sum_mm`: `-0.5421`
  - `weather_sep_tmax_mean_c`: `-0.5229`
  - `weather_oct_tmax_mean_c`: `-0.5156`

## Interpretation

- Carrying all raw monthly weather columns into a plain linear model is probably too blunt:
  - too many highly correlated monthly slices
  - too many overlapping seasonal summaries
  - not enough structure for the model to decide which representation matters
- The first `v2` model likely underperformed because feature redundancy exploded while the model class stayed extremely simple.
- The strongest first-pass weather story is:
  - more rain during `May-Oct` helps
  - hotter / drier growing seasons hurt

## Recommended First Weather Pass

If the goal is a compact, defensible weather feature set for the next model round, I would start with:

- `growing-season rainfall`
- `annual rainfall` or `out-of-season rainfall`, but not both by default
- `growing-season ETo` **or** `growing-season VPD`, not both
- possibly one late-season rainfall term such as `Sep` or `Oct` rainfall if you want a small monthly refinement

My recommendation for the first compact pass:

1. `weather_inseason_rain_mm`
2. `annual_rain_mm` or `weather_outseason_rain_mm`
3. `weather_inseason_et_short_crop_sum_mm`

If you prefer the more physiologically interpretable route, swap `inseason ETo` for `inseason VPD`, but do not keep both in the same first-pass linear model.

## Variables I Would Defer

- full monthly weather block
- both raw vapour pressure and derived VPD together
- both ETo and VPD together
- both annual rainfall and many monthly rainfall slices in the same first compact model
- `weather_grid_lat` and `weather_grid_lon` if `centroid_lat` / `centroid_lon` are already retained

## Verification

- Profiled the completed `v2` parquet directly.
- Confirmed `86` weather-derived columns were present.
- Computed:
  - overall yield correlations
  - within-year yield correlations
  - pairwise redundancy among selected candidate aggregates

## Next Steps

- Build a compact `v2b` feature subset rather than feeding the model all weather columns.
- Compare:
  - rainfall-only compact set
  - rainfall + ETo compact set
  - rainfall + VPD compact set
- Re-run the tuned linear baseline on those compact weather subsets before revisiting larger model changes.
