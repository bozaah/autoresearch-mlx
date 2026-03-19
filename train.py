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
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor

from prepare import TIME_BUDGET, compute_regression_metrics, inverse_transform_targets, load_prepared_dataset

SEED = 42
BATCH_SIZE = 4096
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "1e-3"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "1e-4"))
MODEL_FAMILY = os.environ.get("MODEL_FAMILY", "hist_gbdt").strip().lower()
LOSS_NAME = "mse"
MLP_HIDDEN_DIMS = tuple(
    int(part.strip()) for part in os.environ.get("MLP_HIDDEN_DIMS", "64,32").split(",") if part.strip()
)
GBDT_MAX_DEPTH = int(os.environ.get("GBDT_MAX_DEPTH", "3"))
GBDT_MAX_LEAF_NODES = int(os.environ.get("GBDT_MAX_LEAF_NODES", "31"))
GBDT_LEARNING_RATE = float(os.environ.get("GBDT_LEARNING_RATE", "0.05"))
GBDT_MAX_ITER = int(os.environ.get("GBDT_MAX_ITER", "300"))
GBDT_MIN_SAMPLES_LEAF = int(os.environ.get("GBDT_MIN_SAMPLES_LEAF", "64"))
GBDT_L2 = float(os.environ.get("GBDT_L2", "0.0"))
RF_N_ESTIMATORS = int(os.environ.get("RF_N_ESTIMATORS", "300"))
RF_MAX_DEPTH = int(os.environ.get("RF_MAX_DEPTH", "12"))
RF_MIN_SAMPLES_LEAF = int(os.environ.get("RF_MIN_SAMPLES_LEAF", "32"))
RF_MAX_FEATURES = os.environ.get("RF_MAX_FEATURES", "sqrt").strip().lower()
SKGB_N_ESTIMATORS = int(os.environ.get("SKGB_N_ESTIMATORS", "300"))
SKGB_LEARNING_RATE = float(os.environ.get("SKGB_LEARNING_RATE", "0.05"))
SKGB_MAX_DEPTH = int(os.environ.get("SKGB_MAX_DEPTH", "3"))
SKGB_MIN_SAMPLES_LEAF = int(os.environ.get("SKGB_MIN_SAMPLES_LEAF", "64"))
SKGB_SUBSAMPLE = float(os.environ.get("SKGB_SUBSAMPLE", "1.0"))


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


def _parse_hidden_dims() -> tuple[int, ...]:
    if MODEL_FAMILY == "linear":
        return ()
    if MODEL_FAMILY == "mlp":
        if not MLP_HIDDEN_DIMS:
            raise ValueError("MODEL_FAMILY=mlp requires at least one hidden dimension in MLP_HIDDEN_DIMS.")
        return MLP_HIDDEN_DIMS
    return ()


def _batched_predictions(model: YieldMLP, features: np.ndarray, batch_size: int = 16384) -> np.ndarray:
    outputs = []
    for start in range(0, features.shape[0], batch_size):
        stop = min(start + batch_size, features.shape[0])
        batch = mx.array(features[start:stop], dtype=mx.float32)
        preds = model(batch)
        mx.eval(preds)
        outputs.append(np.array(preds))
    return np.concatenate(outputs, axis=0)


def _print_dataset_header(metadata: dict[str, object]) -> None:
    print(f"Time budget: {TIME_BUDGET}s")
    print(f"Train rows: {metadata['train_rows']}")
    print(f"Val rows:   {metadata['val_rows']}")
    print(f"Features:   {', '.join(metadata['feature_columns'])}")
    print(f"Model:      {MODEL_FAMILY}")


def _evaluate_predictions(
    pred_scaled: np.ndarray,
    y_val: np.ndarray,
    metadata: dict[str, object],
) -> tuple[float, float]:
    pred_raw = inverse_transform_targets(pred_scaled, metadata)
    val_rmse, val_r2 = compute_regression_metrics(pred_raw, y_val)
    if not np.isfinite(val_rmse) or not np.isfinite(val_r2):
        raise ValueError(f"Validation metrics are non-finite: rmse={val_rmse}, r2={val_r2}")
    return val_rmse, val_r2


def _train_mlx_model(prepared: dict[str, object]) -> dict[str, float | int]:
    metadata = prepared["metadata"]
    x_train_np = prepared["X_train"]
    x_val_np = prepared["X_val"]
    y_val = prepared["y_val"]
    train_rows, input_dim = x_train_np.shape
    if train_rows == 0 or x_val_np.shape[0] == 0:
        raise ValueError("Prepared dataset contains an empty train or validation split.")

    hidden_dims = _parse_hidden_dims()
    x_train = mx.array(x_train_np, dtype=mx.float32)
    y_train = mx.array(prepared["y_train"], dtype=mx.float32)

    model = YieldMLP(input_dim=input_dim, hidden_dims=hidden_dims)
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

    _print_dataset_header(metadata)

    batch_size = min(BATCH_SIZE, train_rows)
    steps_per_epoch = math.ceil(train_rows / batch_size)
    rng = np.random.default_rng(SEED)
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
    print(f"Training completed in {total_training_time:.1f}s")
    print("Starting validation...")
    pred_scaled = _batched_predictions(model, x_val_np)
    val_rmse, val_r2 = _evaluate_predictions(pred_scaled, y_val, metadata)
    peak_vram_mb = get_peak_memory_mb()
    return {
        "val_rmse": val_rmse,
        "val_r2": val_r2,
        "training_seconds": total_training_time,
        "peak_vram_mb": peak_vram_mb,
        "num_steps": step,
        "num_params": num_params,
    }


def _restore_train_targets(prepared: dict[str, object], metadata: dict[str, object]) -> np.ndarray:
    y_train_scaled = np.asarray(prepared["y_train"], dtype=np.float32)
    return inverse_transform_targets(y_train_scaled, metadata).astype(np.float32, copy=False)


def _train_hist_gbdt(prepared: dict[str, object]) -> dict[str, float | int]:
    metadata = prepared["metadata"]
    x_train = np.asarray(prepared["X_train"], dtype=np.float32)
    x_val = np.asarray(prepared["X_val"], dtype=np.float32)
    y_train = _restore_train_targets(prepared, metadata)
    y_val = np.asarray(prepared["y_val"], dtype=np.float32)
    if x_train.shape[0] == 0 or x_val.shape[0] == 0:
        raise ValueError("Prepared dataset contains an empty train or validation split.")

    _print_dataset_header(metadata)
    print(
        "GBDT config: "
        f"max_iter={GBDT_MAX_ITER}, max_depth={GBDT_MAX_DEPTH}, "
        f"max_leaf_nodes={GBDT_MAX_LEAF_NODES}, "
        f"learning_rate={GBDT_LEARNING_RATE}, min_samples_leaf={GBDT_MIN_SAMPLES_LEAF}, l2={GBDT_L2}"
    )

    t0 = time.time()
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=GBDT_LEARNING_RATE,
        max_iter=GBDT_MAX_ITER,
        max_depth=GBDT_MAX_DEPTH,
        max_leaf_nodes=GBDT_MAX_LEAF_NODES,
        min_samples_leaf=GBDT_MIN_SAMPLES_LEAF,
        l2_regularization=GBDT_L2,
        early_stopping=False,
        random_state=SEED,
    )
    model.fit(x_train, y_train)
    total_training_time = time.time() - t0
    print(f"Training completed in {total_training_time:.1f}s")
    print("Starting validation...")
    pred_raw = model.predict(x_val).astype(np.float32, copy=False)
    val_rmse, val_r2 = compute_regression_metrics(pred_raw, y_val)
    if not np.isfinite(val_rmse) or not np.isfinite(val_r2):
        raise ValueError(f"Validation metrics are non-finite: rmse={val_rmse}, r2={val_r2}")
    num_params = 0
    for stage in model._predictors:
        for tree in stage:
            nodes = getattr(tree, "nodes", None)
            if nodes is not None:
                num_params += int(len(nodes))
            else:
                num_params += 1
    return {
        "val_rmse": float(val_rmse),
        "val_r2": float(val_r2),
        "training_seconds": float(total_training_time),
        "peak_vram_mb": 0.0,
        "num_steps": int(getattr(model, "n_iter_", GBDT_MAX_ITER)),
        "num_params": num_params,
    }


def _parse_rf_max_features() -> str | float | int | None:
    if RF_MAX_FEATURES in {"auto", "sqrt", "log2"}:
        return RF_MAX_FEATURES
    if RF_MAX_FEATURES in {"none", "all"}:
        return None
    try:
        if "." in RF_MAX_FEATURES:
            return float(RF_MAX_FEATURES)
        return int(RF_MAX_FEATURES)
    except ValueError as exc:
        raise ValueError(f"Unsupported RF_MAX_FEATURES value: {RF_MAX_FEATURES}") from exc


def _train_random_forest(prepared: dict[str, object]) -> dict[str, float | int]:
    metadata = prepared["metadata"]
    x_train = np.asarray(prepared["X_train"], dtype=np.float32)
    x_val = np.asarray(prepared["X_val"], dtype=np.float32)
    y_train = _restore_train_targets(prepared, metadata)
    y_val = np.asarray(prepared["y_val"], dtype=np.float32)
    if x_train.shape[0] == 0 or x_val.shape[0] == 0:
        raise ValueError("Prepared dataset contains an empty train or validation split.")

    _print_dataset_header(metadata)
    print(
        "RF config: "
        f"n_estimators={RF_N_ESTIMATORS}, max_depth={RF_MAX_DEPTH}, "
        f"min_samples_leaf={RF_MIN_SAMPLES_LEAF}, max_features={RF_MAX_FEATURES}"
    )

    t0 = time.time()
    model = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        max_features=_parse_rf_max_features(),
        bootstrap=True,
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(x_train, y_train)
    total_training_time = time.time() - t0
    print(f"Training completed in {total_training_time:.1f}s")
    print("Starting validation...")
    pred_raw = model.predict(x_val).astype(np.float32, copy=False)
    val_rmse, val_r2 = compute_regression_metrics(pred_raw, y_val)
    if not np.isfinite(val_rmse) or not np.isfinite(val_r2):
        raise ValueError(f"Validation metrics are non-finite: rmse={val_rmse}, r2={val_r2}")
    num_params = 0
    for estimator in getattr(model, "estimators_", []):
        tree = getattr(estimator, "tree_", None)
        if tree is not None:
            num_params += int(getattr(tree, "node_count", 0))
        else:
            num_params += 1
    return {
        "val_rmse": float(val_rmse),
        "val_r2": float(val_r2),
        "training_seconds": float(total_training_time),
        "peak_vram_mb": 0.0,
        "num_steps": int(len(getattr(model, "estimators_", []))),
        "num_params": num_params,
    }


def _train_sklearn_gbdt(prepared: dict[str, object]) -> dict[str, float | int]:
    metadata = prepared["metadata"]
    x_train = np.asarray(prepared["X_train"], dtype=np.float32)
    x_val = np.asarray(prepared["X_val"], dtype=np.float32)
    y_train = _restore_train_targets(prepared, metadata)
    y_val = np.asarray(prepared["y_val"], dtype=np.float32)
    if x_train.shape[0] == 0 or x_val.shape[0] == 0:
        raise ValueError("Prepared dataset contains an empty train or validation split.")

    _print_dataset_header(metadata)
    print(
        "SKGB config: "
        f"n_estimators={SKGB_N_ESTIMATORS}, max_depth={SKGB_MAX_DEPTH}, "
        f"learning_rate={SKGB_LEARNING_RATE}, min_samples_leaf={SKGB_MIN_SAMPLES_LEAF}, "
        f"subsample={SKGB_SUBSAMPLE}"
    )

    t0 = time.time()
    model = GradientBoostingRegressor(
        loss="squared_error",
        n_estimators=SKGB_N_ESTIMATORS,
        learning_rate=SKGB_LEARNING_RATE,
        max_depth=SKGB_MAX_DEPTH,
        min_samples_leaf=SKGB_MIN_SAMPLES_LEAF,
        subsample=SKGB_SUBSAMPLE,
        random_state=SEED,
    )
    model.fit(x_train, y_train)
    total_training_time = time.time() - t0
    print(f"Training completed in {total_training_time:.1f}s")
    print("Starting validation...")
    pred_raw = model.predict(x_val).astype(np.float32, copy=False)
    val_rmse, val_r2 = compute_regression_metrics(pred_raw, y_val)
    if not np.isfinite(val_rmse) or not np.isfinite(val_r2):
        raise ValueError(f"Validation metrics are non-finite: rmse={val_rmse}, r2={val_r2}")
    num_params = 0
    for estimator_row in getattr(model, "estimators_", []):
        estimators = np.atleast_1d(estimator_row)
        for estimator in estimators:
            tree = getattr(estimator, "tree_", None)
            if tree is not None:
                num_params += int(getattr(tree, "node_count", 0))
            else:
                num_params += 1
    return {
        "val_rmse": float(val_rmse),
        "val_r2": float(val_r2),
        "training_seconds": float(total_training_time),
        "peak_vram_mb": 0.0,
        "num_steps": int(getattr(model, "n_estimators_", SKGB_N_ESTIMATORS)),
        "num_params": num_params,
    }


def main() -> None:
    t_start = time.time()
    mx.random.seed(SEED)
    prepared = load_prepared_dataset()
    metadata = prepared["metadata"]

    if MODEL_FAMILY in {"linear", "mlp"}:
        summary = _train_mlx_model(prepared)
    elif MODEL_FAMILY == "hist_gbdt":
        summary = _train_hist_gbdt(prepared)
    elif MODEL_FAMILY == "sk_gbdt":
        summary = _train_sklearn_gbdt(prepared)
    elif MODEL_FAMILY == "random_forest":
        summary = _train_random_forest(prepared)
    else:
        raise ValueError(f"Unsupported MODEL_FAMILY: {MODEL_FAMILY}")

    t_eval = time.time()
    print("---")
    print(f"val_rmse:         {summary['val_rmse']:.6f}")
    print(f"val_r2:           {summary['val_r2']:.6f}")
    print(f"training_seconds: {summary['training_seconds']:.1f}")
    print(f"total_seconds:    {t_eval - t_start:.1f}")
    print(f"peak_vram_mb:     {summary['peak_vram_mb']:.1f}")
    print(f"num_steps:        {summary['num_steps']}")
    print(f"num_params:       {summary['num_params']}")
    print(f"loss_name:        {LOSS_NAME}")
    print(f"train_rows:       {metadata['train_rows']}")
    print(f"val_rows:         {metadata['val_rows']}")
    print(f"train_years:      {','.join(str(year) for year in metadata['train_years'])}")
    print(f"val_years:        {','.join(str(year) for year in metadata['val_years'])}")


if __name__ == "__main__":
    main()
