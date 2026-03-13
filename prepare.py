"""
Prepare supervised yield-prediction artifacts from the base parquet dataset.

Usage:
    uv run prepare.py
    uv run prepare.py --force
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

TIME_BUDGET = int(os.environ.get("TIME_BUDGET_SECONDS", "300"))

REPO_ROOT = Path(__file__).resolve().parent
DATA_PATH = REPO_ROOT / "data" / "wheat_das_2020_2024.parquet"
PREP_DIR = REPO_ROOT / ".cache" / "yield_prediction_v1"
PREPARED_DATA_PATH = PREP_DIR / "dataset.npz"
METADATA_PATH = PREP_DIR / "metadata.json"

ENTITY_COLUMN = "paddock_uid"
TARGET_COLUMN = "yield"
TARGET_CROP = "WHEAT"
TRAIN_YEARS = (2020, 2021, 2022, 2023)
VAL_YEARS = (2024,)
FEATURE_COLUMNS = ("year", "area_ha", "pred_prob", "centroid_lon", "centroid_lat")
REQUIRED_COLUMNS = (
    ENTITY_COLUMN,
    "OBJECTID",
    "year",
    "crop_name",
    "pred_prob",
    "area_ha",
    TARGET_COLUMN,
    "production",
    "centroid_lon",
    "centroid_lat",
)


def _require_source_file(data_path: Path) -> None:
    if not data_path.exists():
        raise FileNotFoundError(f"Missing source parquet at {data_path}")


def _require_columns(table, required_columns: tuple[str, ...]) -> None:
    missing = [name for name in required_columns if name not in table.column_names]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _filter_target_crop(table):
    crop_names = set(table["crop_name"].to_pylist())
    if TARGET_CROP not in crop_names:
        raise ValueError(f"Expected crop_name to include {TARGET_CROP!r}, found {sorted(crop_names)!r}")

    if crop_names != {TARGET_CROP}:
        before = table.num_rows
        mask = pc.equal(table["crop_name"], TARGET_CROP)
        table = table.filter(mask)
        removed = before - table.num_rows
        print(f"Filtered out {removed} non-{TARGET_CROP} rows.")

    return table


def _drop_null_targets(table):
    before = table.num_rows
    table = table.filter(pc.is_valid(table[TARGET_COLUMN]))
    dropped = before - table.num_rows
    if dropped:
        print(f"Dropped {dropped} rows with null {TARGET_COLUMN}.")
    return table, dropped


def _require_no_nulls(table, columns: tuple[str, ...]) -> None:
    nulls = {name: table[name].null_count for name in columns if table[name].null_count > 0}
    if nulls:
        raise ValueError(f"Nulls in required feature columns: {nulls}")


def _require_unique_entity_year(entity_ids: list[str], years: np.ndarray) -> None:
    seen = set()
    for entity_id, year in zip(entity_ids, years.tolist()):
        key = (entity_id, int(year))
        if key in seen:
            raise ValueError(f"Duplicate {ENTITY_COLUMN}+year detected: {key}")
        seen.add(key)


def _to_numpy_float(table, column_name: str) -> np.ndarray:
    values = table[column_name].to_numpy(zero_copy_only=False)
    array = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"Column {column_name} contains non-finite values.")
    return array


def _build_feature_matrix(table) -> np.ndarray:
    arrays = [_to_numpy_float(table, column_name) for column_name in FEATURE_COLUMNS]
    matrix = np.column_stack(arrays).astype(np.float32, copy=False)
    if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError(f"Feature matrix has unexpected shape: {matrix.shape}")
    return matrix


def _validate_years(years: np.ndarray) -> None:
    known_years = set(TRAIN_YEARS) | set(VAL_YEARS)
    unknown = sorted(set(years.tolist()) - known_years)
    if unknown:
        raise ValueError(f"Found years outside configured split policy: {unknown}")


def _standardize(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((values - mean) / std).astype(np.float32, copy=False)


def build_prepared_dataset(data_path: Path = DATA_PATH) -> dict[str, object]:
    _require_source_file(data_path)

    table = pq.read_table(data_path, columns=list(REQUIRED_COLUMNS))
    _require_columns(table, REQUIRED_COLUMNS)
    table = _filter_target_crop(table)
    table, dropped_targets = _drop_null_targets(table)
    _require_no_nulls(table, FEATURE_COLUMNS + (ENTITY_COLUMN,))

    entity_ids = table[ENTITY_COLUMN].to_pylist()
    years = np.asarray(table["year"].to_numpy(zero_copy_only=False), dtype=np.int64)
    _validate_years(years)
    _require_unique_entity_year(entity_ids, years)

    features = _build_feature_matrix(table)
    target = _to_numpy_float(table, TARGET_COLUMN)

    if np.any(np.asarray(table["area_ha"].to_numpy(zero_copy_only=False), dtype=np.float32) <= 0):
        raise ValueError("Found non-positive area_ha values.")

    train_mask = np.isin(years, TRAIN_YEARS)
    val_mask = np.isin(years, VAL_YEARS)
    if not train_mask.any():
        raise ValueError("Training split is empty.")
    if not val_mask.any():
        raise ValueError("Validation split is empty.")

    x_train_raw = features[train_mask]
    x_val_raw = features[val_mask]
    y_train_raw = target[train_mask]
    y_val_raw = target[val_mask]

    feature_mean = x_train_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    feature_std = x_train_raw.std(axis=0, dtype=np.float64).astype(np.float32)
    feature_std[feature_std == 0] = 1.0

    y_mean = float(y_train_raw.mean(dtype=np.float64))
    y_std = float(y_train_raw.std(dtype=np.float64))
    if not np.isfinite(y_std) or y_std <= 0:
        raise ValueError(f"Target standard deviation must be positive, got {y_std}.")

    dataset = {
        "X_train": _standardize(x_train_raw, feature_mean, feature_std),
        "X_val": _standardize(x_val_raw, feature_mean, feature_std),
        "y_train": ((y_train_raw - y_mean) / y_std).astype(np.float32, copy=False),
        "y_val": y_val_raw.astype(np.float32, copy=False),
        "metadata": {
            "data_path": str(data_path),
            "entity_column": ENTITY_COLUMN,
            "target_column": TARGET_COLUMN,
            "target_crop": TARGET_CROP,
            "feature_columns": list(FEATURE_COLUMNS),
            "ignored_columns": ["OBJECTID", "production", "crop_name"],
            "excluded_as_leakage": ["production"],
            "train_years": list(TRAIN_YEARS),
            "val_years": list(VAL_YEARS),
            "train_rows": int(x_train_raw.shape[0]),
            "val_rows": int(x_val_raw.shape[0]),
            "total_rows": int(table.num_rows),
            "dropped_null_targets": int(dropped_targets),
            "feature_mean": feature_mean.tolist(),
            "feature_std": feature_std.tolist(),
            "target_mean": y_mean,
            "target_std": y_std,
        },
    }
    return dataset


def save_prepared_dataset(dataset: dict[str, object], output_dir: Path = PREP_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / PREPARED_DATA_PATH.name,
        X_train=dataset["X_train"],
        X_val=dataset["X_val"],
        y_train=dataset["y_train"],
        y_val=dataset["y_val"],
    )
    with open(output_dir / METADATA_PATH.name, "w", encoding="utf-8") as handle:
        json.dump(dataset["metadata"], handle, indent=2, sort_keys=True)


def load_prepared_dataset(output_dir: Path = PREP_DIR) -> dict[str, object]:
    dataset_path = output_dir / PREPARED_DATA_PATH.name
    metadata_path = output_dir / METADATA_PATH.name
    if not dataset_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found in {output_dir}. Run `uv run prepare.py` first."
        )

    arrays = np.load(dataset_path)
    with open(metadata_path, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    return {
        "X_train": arrays["X_train"].astype(np.float32, copy=False),
        "X_val": arrays["X_val"].astype(np.float32, copy=False),
        "y_train": arrays["y_train"].astype(np.float32, copy=False),
        "y_val": arrays["y_val"].astype(np.float32, copy=False),
        "metadata": metadata,
    }


def inverse_transform_targets(values: np.ndarray, metadata: dict[str, object]) -> np.ndarray:
    return values * np.float32(metadata["target_std"]) + np.float32(metadata["target_mean"])


def compute_regression_metrics(predictions: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    residual = predictions - targets
    rmse = float(np.sqrt(np.mean(residual**2)))
    centered = targets - np.mean(targets)
    denominator = float(np.sum(centered**2))
    if denominator <= 0:
        raise ValueError("Cannot compute R2 with zero target variance.")
    r2 = float(1.0 - np.sum(residual**2) / denominator)
    return rmse, r2


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare yield prediction artifacts.")
    parser.add_argument("--force", action="store_true", help="Rebuild artifacts even if they already exist.")
    args = parser.parse_args()

    if PREPARED_DATA_PATH.exists() and METADATA_PATH.exists() and not args.force:
        print(f"Prepared dataset already exists at {PREP_DIR}")
        return

    t0 = time.time()
    dataset = build_prepared_dataset()
    save_prepared_dataset(dataset)
    metadata = dataset["metadata"]
    elapsed = time.time() - t0

    print(f"Prepared dataset written to {PREP_DIR}")
    print(f"Rows kept: {metadata['total_rows']}")
    print(f"Train rows: {metadata['train_rows']} ({metadata['train_years']})")
    print(f"Val rows:   {metadata['val_rows']} ({metadata['val_years']})")
    print(f"Features:   {', '.join(metadata['feature_columns'])}")
    print(f"Target:     {metadata['target_column']}")
    print(f"Elapsed:    {elapsed:.1f}s")


if __name__ == "__main__":
    main()
