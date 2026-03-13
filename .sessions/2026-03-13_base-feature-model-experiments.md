# Base Feature Model Experiments

- Date: 2026-03-13
- Topic: Post-scaffolding experiments on the existing base parquet features
- Goal: Test whether the current yield baseline can improve before weather enrichment is added

## Assumptions

- No new external data or covariates are introduced in this round.
- The train/validation split remains 2020-2023 for training and 2024 for validation.
- The right comparison metric remains lower `val_rmse`, with `val_r2` as secondary context.

## Work Done

- Tested a `paddock_uid` embedding model to exploit repeat paddocks across years.
- Tested a small nonlinear MLP on the same base numeric feature set.
- Tested a much simpler linear-style regressor with stronger regularization and MSE loss.
- Removed the unused embedding scaffolding after it failed, keeping the code on the simplest winning path.

## Results

- Previous kept baseline:
  - `val_rmse = 2.172623`
  - `val_r2 = -3.951839`
  - model: tabular MLP
- Failed directions:
  - paddock embedding + Huber loss: overfit badly because a large share of 2024 paddocks are unseen
  - small nonlinear MLP + Huber loss: much worse than the linear alternatives
  - linear + Huber loss: improved strongly, but not as much as plain MSE
- Current kept winner:
  - `val_rmse = 0.933462`
  - `val_r2 = 0.085906`
  - model: linear MSE regressor with `BATCH_SIZE=4096`, `LEARNING_RATE=3e-4`, `WEIGHT_DECAY=1e-3`, `HIDDEN_DIMS=()`

## Verification

- Ran `uv run prepare.py --force` after cleaning out the failed embedding path.
- Ran multiple short-budget smoke tests with `TIME_BUDGET_SECONDS=5` to prune losing directions quickly.
- Ran full 300-second experiments for the strongest candidates.
- Verified that the cleaned final code reproduces the improved behavior on a short smoke test.

## Failure Modes / Conditions

- The winning result still depends on only five coarse base features, so there is a ceiling on what this model can achieve.
- The paddock-embedding idea was not robust because too many validation paddocks are unseen in 2024.
- The improved result reflects a simpler inductive bias, not richer information; weather and agronomic covariates are still the likely path to larger gains.

## Next Steps

- Commit the simplified linear winner as the new baseline before weather work begins.
- Add weather joins and derived agronomic covariates once the sourcing pipeline is ready.
- Re-run the same keep/discard experiment loop once the richer feature set lands.
