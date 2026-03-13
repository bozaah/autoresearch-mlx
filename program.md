# autoresearch-mlx

This repo runs fixed-budget Apple Silicon experiments for supervised wheat yield prediction with MLX.

**Monorepo note:** This project may live inside a larger repo. Stage only `autoresearch-mlx/` paths. Never use blind `git add -A`.

## Setup

Before starting experiments:

1. Read the in-scope files:
   - `README.md`
   - `prepare.py`
   - `train.py`
2. Verify the source dataset exists at `data/wheat_das_2020_2024.parquet`.
3. Run `uv run prepare.py` to build deterministic prepared artifacts.
   - If weather enrichment is in scope, run `uv run weather.py all --username your@email.com` first so `prepare.py` can pick up the v2 parquet.
4. Initialize `results.tsv` if needed.
5. Run `uv run train.py` once to establish the hardware-local baseline. Do not copy prior metrics from another machine.

## Problem definition

- One training sample is one `paddock_uid + year` record.
- Target: `yield` in `t/ha`.
- Validation split: train on 2020-2023, validate on 2024.
- Primary metric: lower `val_rmse`.
- Secondary metric: `val_r2`.
- `production` is excluded from features as leakage.

## Boundaries

**You can modify:**

- `train.py` for routine model, optimizer, and training-loop experiments.

**You should generally not modify without explicit need:**

- `prepare.py`, unless the experiment requires a deliberate change to feature construction, split logic, or evaluation inputs.
- `weather.py`, unless the experiment requires a deliberate change to SILO sourcing or weather covariate construction.
- `README.md`, `program.md`, or `results.tsv` except to keep the repo contract accurate.

**You cannot do:**

- add dependencies beyond `pyproject.toml` without approval;
- use `production` as a training feature;
- compare results across different hardware as if they are directly equivalent.

## Output format

Each completed run should print a final block like:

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

Read the result with:

```bash
grep "^val_rmse:\|^val_r2:" run.log
```

## Logging results

Log each completed run to `results.tsv` as tab-separated values:

```text
commit	val_rmse	val_r2	status	description
```

Rules:

1. `commit`: short git hash
2. `val_rmse`: use `0.000000` only for crashes
3. `val_r2`: use `0.000000` only for crashes
4. `status`: `keep`, `discard`, or `crash`
5. `description`: short summary of the experiment

## Experiment loop

LOOP:

1. Inspect git state and the current kept baseline.
2. Change `train.py` with one clear experimental idea.
3. Commit only the intended repo-local paths.
4. Run `uv run train.py > run.log 2>&1`.
5. Read `val_rmse` and `val_r2`.
6. If the run crashes, inspect `run.log`, decide whether the bug is fixable, and either retry or log a `crash`.
7. Append the result to `results.tsv`.
8. Keep the experiment only if `val_rmse` improves meaningfully; otherwise revert cleanly to the prior kept commit.

## Failure modes to respect

- missing prepared artifacts because `uv run prepare.py` was not run;
- schema drift in the parquet file;
- target leakage from `production`;
- empty or malformed train/validation splits;
- NaN or inf losses/metrics;
- models that overfit the 2024 holdout without improving future generalization.
