# autoresearch-mlx

Apple Silicon (MLX) workflow for fixed-budget wheat yield prediction experiments.

The repo now trains supervised regression models on `data/wheat_das_2020_2024.parquet`. The v1 baseline uses a simple tabular MLP on row-level paddock-year features and evaluates on a strict future-year holdout: train on 2020-2023, validate on 2024.

## Quick start

Requirements: Apple Silicon Mac, Python 3.10+, [uv](https://docs.astral.sh/uv/).

```bash
# install dependencies
uv sync

# build deterministic prepared artifacts from the parquet
uv run prepare.py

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

Current v1 assumptions and checks:

- one sample is one `paddock_uid + year` row;
- `crop_name` is filtered to `WHEAT`;
- rows with null `yield` are dropped;
- required feature columns must be present and non-null;
- `production` is not used for training because it is mathematically tied to yield.

## What matters

- `prepare.py`: deterministic dataset validation, filtering, scaling, and train/validation artifact generation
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

- `val_rmse = 0.933462`
- `val_r2 = 0.085906`
- description: simplified linear MSE regressor with stronger regularization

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

The v1 baseline trains on these numeric inputs only:

- `year`
- `area_ha`
- `pred_prob`
- `centroid_lon`
- `centroid_lat`

Weather joins, ETo, soil moisture, and in/out-of-season covariates are intentionally deferred until the data sources and derivation rules are ready.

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
