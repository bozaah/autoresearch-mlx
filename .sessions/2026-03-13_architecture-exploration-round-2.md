# Architecture Exploration Round 2

- Date: 2026-03-13
- Topic: Additional model-architecture exploration on the base parquet features
- Goal: See whether the newly established linear baseline can be improved before adding weather or other derived covariates

## Assumptions

- The data contract stays fixed: same prepared dataset, same 2020-2023 train and 2024 validation split.
- Only model/training changes are in scope for this round.
- The current kept baseline to beat is the five-feature linear MSE regressor.

## Work Done

- Tested a quadratic lifted linear model with squared terms and pairwise interactions.
- Tested a no-year variant of the linear model to see whether the `year` feature was hurting future-year generalization.
- Restored the original five-feature linear MSE baseline after both alternatives underperformed.

## Results

- Current kept baseline remains:
  - `val_rmse = 0.933462`
  - `val_r2 = 0.085906`
  - model: linear MSE regressor on `year`, `area_ha`, `pred_prob`, `centroid_lon`, `centroid_lat`
- Rejected directions:
  - quadratic feature lift: badly degraded validation performance
  - dropping `year`: worse than the five-feature baseline

## Verification

- Ran `uv run python -m py_compile train.py`.
- Ran short-budget `TIME_BUDGET_SECONDS=5 uv run train.py` checks for each candidate.
- Ran a final short-budget verification after restoring the kept baseline.

## Failure Modes / Conditions

- With only five coarse features, richer hypothesis classes overfit quickly.
- The current split still rewards models that extrapolate sensibly into 2024 rather than memorize training-era structure.
- Negative results here do not imply nonlinear features are useless once weather and agronomic covariates are added.

## Next Steps

- Keep the current linear baseline as the last model-only winner on the base parquet.
- Start weather ingestion and derived covariate engineering.
- Re-run architecture exploration after the feature space becomes more informative.
