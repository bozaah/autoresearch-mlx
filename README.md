# autoresearch-mlx

Apple Silicon workflow for fixed-budget wheat yield prediction experiments.

The repo now trains supervised regression models on row-level paddock-year data. The current baseline uses histogram gradient boosting and evaluates on a strict future-year holdout: train on 2020-2023, validate on 2024.

## Quick start

Requirements: Apple Silicon Mac, Python 3.10+, [uv](https://docs.astral.sh/uv/).

```bash
# install dependencies
uv sync

# build deterministic prepared artifacts from the parquet
uv run prepare.py

# optional weather enrichment pipeline
uv run weather.py all --username your@email.com

# run one fixed-budget training experiment
uv run train.py
```

## Dataset contract

The current base dataset is `data/wheat_das_2020_2024.parquet` with these columns:

- `paddock_uid`: stable geometry-derived paddock identifier across years
- `OBJECTID`: DAS source identifier, retained for provenance only
- `year`
- `crop_name`
- `pred_prob`
- `area_ha`
- `yield`: target in `t/ha`
- `production`: retained for QA only, excluded from features as leakage
- `centroid_lon`
- `centroid_lat`

When present, `prepare.py` will automatically prefer the enriched v2 dataset at `data/wheat_das_2020_2024_v2.parquet`.

Current v1 assumptions and checks:

- one sample is one `paddock_uid + year` row;
- `crop_name` is filtered to `WHEAT`;
- rows with null `yield` are dropped;
- required feature columns must be present and non-null;
- `production` is not used for training because it is mathematically tied to yield.

## What matters

- `prepare.py`: deterministic dataset validation, filtering, scaling, and train/validation artifact generation
- `weather.py`: SILO DataDrill fetch, monthly aggregation, and v2 dataset construction
- `train.py`: the experiment surface; model architecture, optimizer, and training loop live here
- `program.md`: autonomous experiment protocol
- `results.tsv`: experiment log with `val_rmse` and `val_r2`
- `.cache/`: ignored prepared artifacts written by `prepare.py`

## Validation and metrics

- Training years: `2020, 2021, 2022, 2023`
- Validation year: `2024`
- Primary selection metric: lower `val_rmse`
- Secondary metric: `val_r2`

Current baseline from this repo state:

- `val_rmse = 0.736022`
- `val_r2 = 0.431698`
- description: histogram gradient boosting on the locked compact WA-aware weather feature set

`train.py` prints a final summary like:

```text
---
val_rmse:         0.123456
val_r2:           0.654321
training_seconds: 300.0
total_seconds:    304.2
peak_vram_mb:     1234.5
num_steps:        512
num_params:       9025
train_rows:       305929
val_rows:         76790
train_years:      2020,2021,2022,2023
val_years:        2024
```

Default training time budget is 300 seconds. For smoke tests only, it can be overridden with `TIME_BUDGET_SECONDS`.

## Current feature set

The current compact weather baseline trains on these numeric inputs:

- `year`
- `area_ha`
- `pred_prob`
- `centroid_lon`
- `centroid_lat`
- `weather_inseason_rain_mm`
- `weather_inseason_et_short_crop_sum_mm`
- `weather_oct_et_short_crop_sum_mm`
- `weather_sep_tmax_mean_c`
- `weather_break_after_apr25_days`
- `weather_frost_nights_aug_oct`

`train.py` supports three model families via `MODEL_FAMILY`:

- `hist_gbdt`: current default and best verified baseline
- `sk_gbdt`: plain scikit-learn gradient boosting comparison family
- `random_forest`: conservative bagged-tree comparison family
- `linear`: regularized linear control
- `mlp`: compact MLX neural baseline for comparison only
## Weather Pipeline

`weather.py` builds an enriched v2 parquet in separate steps:

1. fetch raw SILO `DataDrill` daily weather by snapped `0.05°` grid cell from paddock centroids
2. aggregate raw daily data into monthly weather summaries
3. join monthly and seasonal covariates back onto the base paddock-year rows
4. write `data/wheat_das_2020_2024_v2.parquet`

Current v2 weather variables:

- daily rainfall
- max temperature
- min temperature
- vapour pressure
- solar radiation
- `et_short_crop`

Current derived v2 covariates:

- monthly weather for `prev_nov`, `prev_dec`, `jan` to `oct`
- in-season summaries for `may` to `oct`
- out-of-season summaries for `prev_nov` to `apr`
- WA daily-derived timing and stress features:
  - break timing after `25 Apr`
  - false-break proxy from weak follow-up rain or post-break dry spell
  - heat days in `Aug-Nov`
  - frost nights in `Aug-Oct`

These daily WA features are present in `v2` for experimentation, but they are not part of the default compact baseline yet.

For safe verification on a small subset, `weather.py build-v2 --allow-partial --output-path /tmp/...` can build a sample enriched parquet without overwriting the real full v2 target.

## Workflow

The repo keeps the original disciplined experiment loop:

1. prepare deterministic artifacts with `uv run prepare.py`
2. edit `train.py`
3. run `uv run train.py`
4. read `val_rmse`
5. keep or discard the experiment
6. log the result to `results.tsv`

## License

MIT. See `LICENSE`.
