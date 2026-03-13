# CHANGELOG

## Unreleased

- Added a repo-specific `AGENTS.md` describing scope, file boundaries, workflow, verification expectations, and first-principles operating rules.
- Added `.sessions/README.md` documenting the session note naming convention for per-iteration summaries.
- Added `.sessions/TEMPLATE.md` as a standard structure for session notes covering assumptions, work done, verification, conditions, and next steps.
- Added `CHANGELOG.md` to keep a concise running record of repository changes.
- Replaced the language-model training workflow with a supervised wheat yield prediction baseline built around `data/wheat_das_2020_2024.parquet`.
- Rewrote `prepare.py` to validate the parquet, enforce the 2020-2023 / 2024 split, standardize features/target, and persist prepared artifacts.
- Rewrote `train.py` to train a fixed-budget MLX tabular MLP and report `val_rmse` and `val_r2`.
- Rewrote `README.md`, `program.md`, `results.tsv`, and `AGENTS.md` to reflect the yield-prediction experiment contract.
- Recorded the first verified regression baseline in `results.tsv` with `val_rmse=2.172623` and `val_r2=-3.951839`.
- Improved the base-feature benchmark to `val_rmse=0.933462` and `val_r2=0.085906` by simplifying the model to a regularized linear regressor.
