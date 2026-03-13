# Yield Baseline Repurpose

- Date: 2026-03-13
- Topic: Repurpose repo from GPT pretraining to supervised yield prediction
- Goal: Replace the LM-specific pipeline with a row-level paddock-year regression baseline using the new parquet dataset

## Assumptions

- The v1 problem is baseline-only and uses the base parquet without weather enrichment.
- `paddock_uid + year` is the correct supervised sample key.
- `production` is excluded from features because it leaks target information.
- The default validation split is train on 2020-2023 and validate on 2024.

## Work Done

- Replaced `prepare.py` with deterministic parquet validation, split construction, scaling, and saved prepared artifacts.
- Replaced `train.py` with an MLX tabular MLP regression trainer reporting RMSE and R2.
- Rewrote `README.md`, `program.md`, `results.tsv`, and `AGENTS.md` to match the new workflow.
- Added `.cache/` to `.gitignore` and recorded the repurpose in project notes.

## Outcome

- The repo now solves a supervised paddock-year yield prediction problem instead of GPT-style language modeling.
- The data contract is explicit around `data/wheat_das_2020_2024.parquet`, `paddock_uid + year`, and the 2020-2023 train / 2024 validation split.
- The experiment loop is preserved, but the optimize-for signal is now lower validation RMSE with R2 reported secondarily.
- A first reproducible baseline has been established using only base parquet features.

## Verification

- Inspected the parquet schema and row counts before implementation.
- Verified the new source files by reading them after editing.
- Ran `uv run python -m py_compile prepare.py train.py`.
- Ran `uv run prepare.py --force` successfully and confirmed `382719` kept rows, `305929` train rows, and `76790` validation rows.
- Ran `TIME_BUDGET_SECONDS=5 uv run train.py` successfully and confirmed the end-to-end MLX training and metric reporting path.
- Ran a full `uv run train.py` baseline and recorded `val_rmse=2.172623`, `val_r2=-3.951839`, `training_seconds=300.0`.

## Baseline Result

- Commit used for the first recorded baseline: `ba6ebf6`
- Model: fixed-budget MLX tabular MLP
- Features: `year`, `area_ha`, `pred_prob`, `centroid_lon`, `centroid_lat`
- Validation target year: `2024`
- Metrics:
  - `val_rmse = 2.172623`
  - `val_r2 = -3.951839`
  - `training_seconds = 300.0`
  - `total_seconds = 315.2`

## Failure Modes / Conditions

- The pipeline assumes required numeric columns are present and non-null after dropping null targets.
- The split logic assumes only years 2020-2024 are present.
- The current baseline does not yet incorporate weather or agronomic covariates, so performance is bounded by the base parquet features.
- The current feature set is intentionally thin, so a weak baseline is not evidence that the MLX training path is broken.

## Next Steps

- Improve the baseline by extending features beyond the base parquet columns.
- Add weather enrichment once data sources and derivation rules are available.
- Revisit validation strategy once more years or additional external covariates are introduced.
