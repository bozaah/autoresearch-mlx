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
- Improved the linear baseline further to `val_rmse=0.926608` and `val_r2=0.099279` by tuning learning rate and weight decay.
- Added `weather.py` to fetch SILO DataDrill daily weather by snapped grid cell, aggregate monthly summaries, and build an enriched v2 parquet.
- Generalized `prepare.py` so it can automatically prefer the v2 parquet and use all numeric non-leaky columns as model features.
- Improved the weather-aware baseline to `val_rmse=0.799926` and `val_r2=0.328729` by reducing the weather pass to a compact three-feature set.
- Improved the compact weather baseline further to `val_rmse=0.785399` and `val_r2=0.352890` by replacing out-of-season rainfall with October short-crop ETo.
- Improved the compact weather baseline again to `val_rmse=0.777855` and `val_r2=0.365261` by adding September maximum temperature on top of the October ETo winner.
- Extended `weather.py` and rebuilt `data/wheat_das_2020_2024_v2.parquet` with WA-specific daily-derived weather features for break timing, false break, heat stress, and frost stress.
- Improved the compact weather baseline to `val_rmse=0.774196` and `val_r2=0.371218` by adding break timing after 25 April; the first false-break flag did not improve on that result.
- Improved the compact weather baseline to `val_rmse=0.773658` and `val_r2=0.372093` by adding August-October frost nights; the first heat-days feature did not improve on the break-timing baseline.
- Added a longer-horizon false-break variant to `weather.py` and rebuilt `v2`, but it did not improve on the kept break-plus-frost baseline.
- Added `scikit-learn` and extended `train.py` to support multiple model families: regularized linear, compact MLX MLP, and histogram gradient boosting.
- Improved the locked WA-aware baseline to `val_rmse=0.736022` and `val_r2=0.431698` by switching the default model family to histogram gradient boosting; the compact MLP remained a clear discard on the same feature set.
- Added a conservative random-forest comparison path to `train.py`, but its first verified run (`val_rmse=0.865910`, `val_r2=0.213419`) was clearly worse than the histogram gradient boosting baseline.
- Ran a focused histogram gradient boosting tuning round over depth, leaf size, learning rate, and l2 regularization, but none of the tested variants improved on the default `max_depth=3`, `min_samples_leaf=64`, `learning_rate=0.05`, `l2=0.0` baseline.
- Added `max_leaf_nodes` as an explicit histogram gradient boosting knob and verified that it had no effect under `max_depth=3`, indicating the current depth cap is the binding tree-shape constraint.
- Added a plain scikit-learn gradient boosting comparison path to `train.py`; it was reasonably competitive (`val_rmse=0.741274`, `val_r2=0.423558`) but still worse than `hist_gbdt` and far slower to train on the locked WA-aware feature set.
