"""
Fixed-budget supervised yield-regression training on Apple Silicon with MLX.

Usage:
    uv run prepare.py
    uv run train.py
"""

from __future__ import annotations

import math
import os
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from prepare import TIME_BUDGET, compute_regression_metrics, inverse_transform_targets, load_prepared_dataset

SEED = 42
BATCH_SIZE = 4096
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "1e-3"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "1e-4"))
HIDDEN_DIMS = ()
LOSS_NAME = "mse"


class YieldMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...]):
        super().__init__()
        dims = (input_dim,) + hidden_dims
        self.hidden_layers = [nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        self.output_layer = nn.Linear(dims[-1], 1)

    def __call__(self, x):
        for layer in self.hidden_layers:
            x = nn.silu(layer(x))
        return self.output_layer(x).squeeze(-1)


def get_peak_memory_mb() -> float:
    return mx.get_peak_memory() / 1024 / 1024


def _batched_predictions(model: YieldMLP, features: np.ndarray, batch_size: int = 16384) -> np.ndarray:
    outputs = []
    for start in range(0, features.shape[0], batch_size):
        stop = min(start + batch_size, features.shape[0])
        batch = mx.array(features[start:stop], dtype=mx.float32)
        preds = model(batch)
        mx.eval(preds)
        outputs.append(np.array(preds))
    return np.concatenate(outputs, axis=0)


def main() -> None:
    t_start = time.time()
    mx.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    prepared = load_prepared_dataset()
    metadata = prepared["metadata"]
    x_train = mx.array(prepared["X_train"], dtype=mx.float32)
    y_train = mx.array(prepared["y_train"], dtype=mx.float32)
    x_val = prepared["X_val"]
    y_val = prepared["y_val"]

    train_rows, input_dim = prepared["X_train"].shape
    if train_rows == 0 or x_val.shape[0] == 0:
        raise ValueError("Prepared dataset contains an empty train or validation split.")

    model = YieldMLP(input_dim=input_dim, hidden_dims=HIDDEN_DIMS)
    mx.eval(model.parameters())
    num_params = int(sum(param.size for _, param in tree_flatten(model.parameters())))

    optimizer = optim.AdamW(
        learning_rate=LEARNING_RATE,
        betas=[0.9, 0.999],
        eps=1e-8,
        weight_decay=WEIGHT_DECAY,
        bias_correction=True,
    )
    if LOSS_NAME != "mse":
        raise ValueError(f"Unsupported LOSS_NAME: {LOSS_NAME}")
    loss_grad_fn = nn.value_and_grad(
        model,
        lambda module, inputs, targets: nn.losses.mse_loss(module(inputs), targets, reduction="mean"),
    )

    print(f"Time budget: {TIME_BUDGET}s")
    print(f"Train rows: {metadata['train_rows']}")
    print(f"Val rows:   {metadata['val_rows']}")
    print(f"Features:   {', '.join(metadata['feature_columns'])}")

    batch_size = min(BATCH_SIZE, train_rows)
    steps_per_epoch = math.ceil(train_rows / batch_size)
    permutation = rng.permutation(train_rows)
    step = 0
    total_training_time = 0.0
    smooth_train_loss = 0.0
    compiled = False
    last_log_time = 0.0

    while total_training_time < TIME_BUDGET:
        epoch_step = step % steps_per_epoch
        if epoch_step == 0 and step > 0:
            permutation = rng.permutation(train_rows)

        start = epoch_step * batch_size
        stop = min(start + batch_size, train_rows)
        batch_idx = permutation[start:stop]
        batch_x = x_train[mx.array(batch_idx)]
        batch_y = y_train[mx.array(batch_idx)]

        t0 = time.time()
        loss, grads = loss_grad_fn(model, batch_x, batch_y)
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)
        dt = time.time() - t0
        total_training_time += dt

        if not compiled:
            print(f"Model compiled in {dt:.2f}s")
            compiled = True

        loss_value = float(loss.item())
        if not np.isfinite(loss_value):
            raise ValueError(f"Encountered non-finite training loss: {loss_value}")

        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * loss_value
        debiased = smooth_train_loss / (1 - ema_beta ** (step + 1))
        pct_done = min(100.0 * total_training_time / TIME_BUDGET, 100.0)
        samples_per_sec = int((stop - start) / dt) if dt > 0 else 0
        remaining = max(0.0, TIME_BUDGET - total_training_time)

        should_log = step == 0 or (total_training_time - last_log_time) >= 1.0 or total_training_time >= TIME_BUDGET
        if should_log:
            print(
                f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased:.6f} | "
                f"dt: {dt*1000:.0f}ms | samples/sec: {samples_per_sec:,} | remaining: {remaining:.0f}s   ",
                end="",
                flush=True,
            )
            last_log_time = total_training_time
        step += 1

    print()
    t_train = time.time()
    print(f"Training completed in {total_training_time:.1f}s")

    print("Starting validation...")
    pred_scaled = _batched_predictions(model, x_val)
    pred_raw = inverse_transform_targets(pred_scaled, metadata)
    val_rmse, val_r2 = compute_regression_metrics(pred_raw, y_val)
    if not np.isfinite(val_rmse) or not np.isfinite(val_r2):
        raise ValueError(f"Validation metrics are non-finite: rmse={val_rmse}, r2={val_r2}")

    t_eval = time.time()
    peak_vram_mb = get_peak_memory_mb()

    print("---")
    print(f"val_rmse:         {val_rmse:.6f}")
    print(f"val_r2:           {val_r2:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"total_seconds:    {t_eval - t_start:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params:       {num_params}")
    print(f"loss_name:        {LOSS_NAME}")
    print(f"train_rows:       {metadata['train_rows']}")
    print(f"val_rows:         {metadata['val_rows']}")
    print(f"train_years:      {','.join(str(year) for year in metadata['train_years'])}")
    print(f"val_years:        {','.join(str(year) for year in metadata['val_years'])}")


if __name__ == "__main__":
    main()
