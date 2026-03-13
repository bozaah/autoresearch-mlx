# Learning Rate / Weight Decay Sweep

- Date: 2026-03-13
- Topic: Tiny hyperparameter sweep on the current linear baseline
- Goal: Check for easy gains in `LEARNING_RATE` and `WEIGHT_DECAY` before shifting effort to weather features

## Assumptions

- The model family stays fixed as the current five-feature linear MSE regressor.
- Only `LEARNING_RATE` and `WEIGHT_DECAY` are tuned in this round.
- Short-budget screening is acceptable if the best candidate is confirmed with a full 300-second run.

## Work Done

- Added environment-variable overrides for `LEARNING_RATE` and `WEIGHT_DECAY` so the current baseline can be swept cleanly.
- Ran a 6-point short-budget grid:
  - learning rate: `1e-4`, `3e-4`, `1e-3`
  - weight decay: `1e-4`, `1e-3`
- Selected the best short-budget candidate and confirmed it with a full 300-second training run.

## Results

- Previous kept baseline:
  - `val_rmse = 0.933462`
  - `val_r2 = 0.085906`
  - `learning_rate = 3e-4`
  - `weight_decay = 1e-3`
- New kept winner:
  - `val_rmse = 0.926608`
  - `val_r2 = 0.099279`
  - `learning_rate = 1e-3`
  - `weight_decay = 1e-4`
- Conclusion:
  - The current linear baseline had a small but real optimization gap.
  - A tiny hyperparameter sweep was still worth it.
  - The likely remaining gains from pure tuning are now smaller than the gains available from better features.

## Verification

- Ran `uv run python -m py_compile train.py`.
- Ran a short-budget verification using env overrides on the baseline point.
- Ran a 6-point short-budget grid using `TIME_BUDGET_SECONDS=5`.
- Ran a full 300-second confirmation on the winning candidate.

## Failure Modes / Conditions

- The screen was deliberately tiny and local, not exhaustive.
- The short-budget ranking could have been noisy, so only the winning point was trusted after a full-budget confirmation.
- This result still depends on the same coarse five-feature dataset and does not change the need for weather covariates.

## Next Steps

- Treat the tuned linear model as the final base-feature baseline.
- Move focus to weather joins and derived agronomic covariates.
- Revisit model classes only after the feature space becomes materially richer.
