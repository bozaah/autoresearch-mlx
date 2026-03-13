# AGENTS.md

## Purpose

`autoresearch-mlx` is an Apple Silicon MLX workflow for fixed-budget wheat yield prediction experiments.
The repository exists to run supervised regression experiments on paddock-year rows and improve validation RMSE through controlled edits to `train.py`.

## Repo Map

- `README.md`: project overview, setup, public results, and operating context.
- `program.md`: autonomous experiment protocol and loop semantics.
- `prepare.py`: deterministic dataset validation, feature preparation, scaling, and artifact generation. Treat as stable unless the prep contract changes.
- `weather.py`: SILO DataDrill weather fetch, monthly aggregation, and v2 parquet construction. Treat as stable unless the weather contract changes.
- `train.py`: primary experiment surface. Model architecture, optimizer, and training loop live here.
- `results.tsv`: tab-separated experiment history.
- `pyproject.toml`: Python project metadata and dependency boundary.
- `.sessions/`: per-session notes and iteration summaries.
- `data/`: source parquet data for supervised yield modeling.
- `.cache/`: ignored local prepared artifacts created by `prepare.py`.
- `CHANGELOG.md`: concise record of implemented repository changes.

## Working Agreement

Always operate from first principles:

1. Do not write code before stating assumptions.
2. Do not claim correctness you have not verified.
3. Do not handle only the happy path.
4. Ask: under what conditions does this work?

When making changes or proposing work:

- State assumptions explicitly before implementation.
- Describe what was verified and what was not.
- Call out failure modes, constraints, and edge conditions.
- Prefer the smallest change that preserves clarity and reversibility.

## Execution Model

- Standard setup:
  - `uv sync`
  - `uv run weather.py all --username your@email.com` when weather enrichment is needed
  - `uv run prepare.py`
  - `uv run train.py`
- The source dataset is expected at `data/wheat_das_2020_2024.parquet`.
- The enriched weather dataset, when built, is expected at `data/wheat_das_2020_2024_v2.parquet`.
- Prepared artifacts are written under `.cache/yield_prediction_v1/`.
- Training is governed by constants imported from `prepare.py`, including `TIME_BUDGET = 300` by default.
- `train.py` currently prints a final summary including `val_rmse`, `val_r2`, runtime, memory, steps, and row counts.

## Change Boundaries

- Safe default: treat `train.py` as the only routine experiment file.
- Do not modify `prepare.py` casually. It defines the prep/eval contract, split logic, and feature preprocessing.
- Do not add new dependencies without explicit approval.
- Keep `results.tsv` tab-separated. Do not switch it to CSV.
- If the repo is ever nested inside a larger repo, stage only repo-local paths deliberately.
- Do not use `production` as a feature. It is target leakage for yield prediction.
- Do not mix raw SILO fetching with covariate derivation inside ad hoc training experiments; keep the weather pipeline reproducible.

## Verification Standard

Before claiming a change is correct:

- Verify the relevant command actually ran, or state clearly that it did not.
- If a run crashes, record the failure mode instead of summarizing it away.
- Distinguish between:
  - code changed,
  - code inspected,
  - code executed,
  - behavior verified.

Minimum expectation for most code changes:

- sanity-check the edited files;
- run the narrowest relevant validation available;
- document any gaps caused by time, hardware, missing data, or external constraints.

## Failure Modes To Consider

- Missing or stale prepared artifacts under `.cache/yield_prediction_v1/`.
- Missing or partially built weather cache under `.cache/silo_datadrill_daily/`.
- Long-running experiments that exceed the intended wall-clock budget because of compile/eval overhead or a training-loop bug.
- MLX memory pressure on smaller Apple Silicon devices.
- Regressions that improve the 2024 holdout but do not generalize beyond it.
- Logging mistakes in `results.tsv` or missing provenance for why a change was kept or discarded.

## Session Notes

After each meaningful work iteration or sprint:

- add a note in `.sessions/` using `YYYY-MM-DD_short-topic.md`;
- record assumptions, changes made, verification performed, open risks, and next steps;
- keep notes short enough to scan quickly;
- prefer factual summaries over narrative.

## Changelog

- Update `CHANGELOG.md` for repository changes that should persist in project history.
- Keep entries concise and implementation-focused.
- Use bullets rather than long prose.

## Default Response Pattern

For substantive tasks in this repo, lead with:

1. Assumptions.
2. Planned change or investigation.
3. Verification performed.
4. Conditions under which the result holds or may fail.
