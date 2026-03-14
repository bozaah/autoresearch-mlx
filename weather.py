"""
Fetch SILO DataDrill weather, aggregate monthly summaries, and build a v2 enriched parquet.

Usage:
    uv run weather.py fetch --username your@email.com
    uv run weather.py monthly
    uv run weather.py build-v2
    uv run weather.py all --username your@email.com
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from io import StringIO
from pathlib import Path
import os

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

REPO_ROOT = Path(__file__).resolve().parent
DATA_V1_PATH = REPO_ROOT / "data" / "wheat_das_2020_2024.parquet"
DATA_V2_PATH = REPO_ROOT / "data" / "wheat_das_2020_2024_v2.parquet"

WEATHER_CACHE_DIR = REPO_ROOT / ".cache" / "silo_datadrill_daily"
MONTHLY_WEATHER_PATH = REPO_ROOT / ".cache" / "weather_monthly_v1.parquet"

SILO_BASE_URL = "https://www.longpaddock.qld.gov.au/cgi-bin/silo/DataDrillDataset.php"
SILO_COMMENT = "RXNVJF"
GRID_RESOLUTION = 0.05

RAW_VARIABLE_COLUMNS = {
    "daily_rain": ("sum", "rain_mm"),
    "max_temp": ("mean", "tmax_mean_c"),
    "min_temp": ("mean", "tmin_mean_c"),
    "vp": ("mean", "vp_mean_hpa"),
    "radiation": ("sum", "radiation_sum_mj_m2"),
    "et_short_crop": ("sum", "et_short_crop_sum_mm"),
}

MONTH_KEYS = (
    ("prev_nov", -1, 11),
    ("prev_dec", -1, 12),
    ("jan", 0, 1),
    ("feb", 0, 2),
    ("mar", 0, 3),
    ("apr", 0, 4),
    ("may", 0, 5),
    ("jun", 0, 6),
    ("jul", 0, 7),
    ("aug", 0, 8),
    ("sep", 0, 9),
    ("oct", 0, 10),
)
IN_SEASON_MONTH_KEYS = ("may", "jun", "jul", "aug", "sep", "oct")
OUT_SEASON_MONTH_KEYS = ("prev_nov", "prev_dec", "jan", "feb", "mar", "apr")
BREAK_START_MONTH = 4
BREAK_START_DAY = 25
BREAK_WINDOW_DAYS = 3
BREAK_THRESHOLD_MM = 15.0
POST_BREAK_WINDOW_DAYS = 10
POST_BREAK_RAIN_THRESHOLD_MM = 10.0
POST_BREAK_DRY_SPELL_DAYS = 7
LONG_POST_BREAK_WINDOW_DAYS = 21
LONG_POST_BREAK_RAIN_THRESHOLD_MM = 25.0
LONG_POST_BREAK_DRY_SPELL_DAYS = 10
HEAT_THRESHOLD_C = 32.0
FROST_THRESHOLD_C = 2.0


def snap_to_grid(values: np.ndarray) -> np.ndarray:
    return np.round(values / GRID_RESOLUTION) * GRID_RESOLUTION


def load_dotenv(path: Path = REPO_ROOT / ".env") -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("'").strip('"')
    return values


def resolve_silo_credentials(cli_username: str | None = None, cli_password: str | None = None) -> tuple[str, str]:
    dotenv = load_dotenv()
    username = cli_username or os.environ.get("SILO_USERNAME") or dotenv.get("SILO_USERNAME")
    password = cli_password or os.environ.get("SILO_PASSWORD") or dotenv.get("SILO_PASSWORD")
    if not username:
        raise ValueError("Missing SILO username. Set SILO_USERNAME in .env or pass --username.")
    if not password:
        raise ValueError("Missing SILO password. Set SILO_PASSWORD in .env or pass --password.")
    return username, password


def harvest_window_from_years(years: np.ndarray) -> tuple[str, str]:
    min_year = int(years.min())
    max_year = int(years.max())
    start = f"{min_year - 1}1101"
    finish = f"{max_year}1031"
    return start, finish


def raw_cache_path(lat: float, lon: float) -> Path:
    return WEATHER_CACHE_DIR / f"lat_{lat:+07.2f}_lon_{lon:+08.2f}.csv"


def load_base_with_grid(data_path: Path = DATA_V1_PATH):
    table = pq.read_table(data_path)
    lat = np.asarray(table["centroid_lat"].to_numpy(zero_copy_only=False), dtype=np.float64)
    lon = np.asarray(table["centroid_lon"].to_numpy(zero_copy_only=False), dtype=np.float64)
    snapped_lat = snap_to_grid(lat).round(2)
    snapped_lon = snap_to_grid(lon).round(2)
    years = np.asarray(table["year"].to_numpy(zero_copy_only=False), dtype=np.int64)

    augmented = table.append_column("weather_grid_lat", pa.array(snapped_lat, type=pa.float64()))
    augmented = augmented.append_column("weather_grid_lon", pa.array(snapped_lon, type=pa.float64()))
    return augmented, years


def unique_grid_points(table) -> list[tuple[float, float]]:
    lat = np.asarray(table["weather_grid_lat"].to_numpy(zero_copy_only=False), dtype=np.float64)
    lon = np.asarray(table["weather_grid_lon"].to_numpy(zero_copy_only=False), dtype=np.float64)
    points = sorted({(float(a), float(b)) for a, b in zip(lat, lon)})
    return points


def fetch_datadrill_csv(
    lat: float,
    lon: float,
    start: str,
    finish: str,
    username: str,
    password: str,
    session: requests.Session,
    timeout: int = 60,
) -> str:
    params = {
        "lat": f"{lat:.2f}",
        "lon": f"{lon:.2f}",
        "start": start,
        "finish": finish,
        "format": "csv",
        "comment": SILO_COMMENT,
        "username": username,
        "password": password,
    }
    response = session.get(SILO_BASE_URL, params=params, timeout=timeout)
    response.raise_for_status()
    text = response.text
    if not text.strip():
        raise ValueError(f"Empty SILO response for lat={lat}, lon={lon}")
    return text


def fetch_raw_weather(
    username: str | None,
    password: str | None,
    data_path: Path = DATA_V1_PATH,
    limit_grids: int | None = None,
    overwrite: bool = False,
    pause_seconds: float = 0.0,
    max_workers: int = 8,
) -> None:
    username, password = resolve_silo_credentials(username, password)

    table, years = load_base_with_grid(data_path)
    start, finish = harvest_window_from_years(years)
    points = unique_grid_points(table)
    if limit_grids is not None:
        points = points[:limit_grids]

    WEATHER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pending = []
    completed = 0
    for lat, lon in points:
        output_path = raw_cache_path(lat, lon)
        if output_path.exists() and not overwrite:
            completed += 1
            continue
        pending.append((lat, lon, output_path))

    def fetch_one(item):
        lat, lon, output_path = item
        session = requests.Session()
        attempts = 0
        while True:
            attempts += 1
            try:
                text = fetch_datadrill_csv(lat, lon, start, finish, username, password, session)
                output_path.write_text(text, encoding="utf-8")
                if pause_seconds > 0:
                    time.sleep(pause_seconds)
                return output_path.name
            except Exception as exc:
                if attempts >= 3:
                    raise RuntimeError(f"Failed to fetch weather for lat={lat}, lon={lon}: {exc}") from exc
                time.sleep(2**attempts)

    if pending:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(fetch_one, item): item for item in pending}
            for index, future in enumerate(as_completed(futures), start=completed + 1):
                name = future.result()
                print(f"[{index}/{len(points)}] fetched {name}")
                completed += 1

    print(f"Raw weather cache ready: {completed}/{len(points)} files in {WEATHER_CACHE_DIR}")


def _parse_raw_csv(path: Path) -> list[dict[str, object]]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row = {key.strip(): value.strip() for key, value in row.items()}
            if not row["YYYY-MM-DD"]:
                continue
            rows.append(row)
    return rows


def _daily_feature_names() -> tuple[str, ...]:
    return (
        "weather_break_found_flag",
        "weather_break_after_apr25_days",
        "weather_break_3day_rain_mm",
        "weather_postbreak_10d_rain_mm",
        "weather_postbreak_max_dry_spell_days",
        "weather_false_break_flag",
        "weather_postbreak_21d_rain_mm",
        "weather_postbreak_max_dry_spell_21d_days",
        "weather_false_break_long_flag",
        "weather_heat_days_aug_nov",
        "weather_frost_nights_aug_oct",
    )


def _max_zero_rain_streak(rain_values: list[float]) -> int:
    best = 0
    current = 0
    for value in rain_values:
        if value < 1.0:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def _compute_daily_wa_features(
    daily_rows: list[dict[str, object]],
    harvest_years: tuple[int, ...],
) -> dict[int, dict[str, float]]:
    by_date: dict[date, dict[str, float]] = {}
    for row in daily_rows:
        day = datetime.strptime(str(row["YYYY-MM-DD"]), "%Y-%m-%d").date()
        by_date[day] = {
            "daily_rain": float(row["daily_rain"]) if row["daily_rain"] else np.nan,
            "max_temp": float(row["max_temp"]) if row["max_temp"] else np.nan,
            "min_temp": float(row["min_temp"]) if row["min_temp"] else np.nan,
        }

    features_by_year: dict[int, dict[str, float]] = {}
    for harvest_year in harvest_years:
        break_start = date(harvest_year, BREAK_START_MONTH, BREAK_START_DAY)
        break_end = date(harvest_year, 10, 31)
        break_found = False
        break_date = None
        break_rain_total = 0.0
        cursor = break_start
        while cursor <= break_end:
            window_days = [cursor + timedelta(days=offset) for offset in range(BREAK_WINDOW_DAYS)]
            if window_days[-1] > break_end:
                break
            window_rain = 0.0
            valid_window = True
            for window_day in window_days:
                row = by_date.get(window_day)
                if row is None or not np.isfinite(row["daily_rain"]):
                    valid_window = False
                    break
                window_rain += row["daily_rain"]
            if valid_window and window_rain >= BREAK_THRESHOLD_MM:
                break_found = True
                break_date = cursor
                break_rain_total = float(window_rain)
                break
            cursor += timedelta(days=1)

        if break_found and break_date is not None:
            post_break_days = [
                break_date + timedelta(days=offset)
                for offset in range(BREAK_WINDOW_DAYS, BREAK_WINDOW_DAYS + POST_BREAK_WINDOW_DAYS)
            ]
            post_break_rain = []
            for day in post_break_days:
                row = by_date.get(day)
                post_break_rain.append(float(row["daily_rain"]) if row and np.isfinite(row["daily_rain"]) else 0.0)
            post_break_10d_rain = float(sum(post_break_rain))
            post_break_max_dry_spell = _max_zero_rain_streak(post_break_rain)
            false_break = float(
                (post_break_10d_rain < POST_BREAK_RAIN_THRESHOLD_MM)
                or (post_break_max_dry_spell >= POST_BREAK_DRY_SPELL_DAYS)
            )

            long_post_break_days = [
                break_date + timedelta(days=offset)
                for offset in range(BREAK_WINDOW_DAYS, BREAK_WINDOW_DAYS + LONG_POST_BREAK_WINDOW_DAYS)
            ]
            long_post_break_rain = []
            for day in long_post_break_days:
                row = by_date.get(day)
                long_post_break_rain.append(float(row["daily_rain"]) if row and np.isfinite(row["daily_rain"]) else 0.0)
            post_break_21d_rain = float(sum(long_post_break_rain))
            post_break_max_dry_spell_21d = _max_zero_rain_streak(long_post_break_rain)
            false_break_long = float(
                (post_break_21d_rain < LONG_POST_BREAK_RAIN_THRESHOLD_MM)
                or (post_break_max_dry_spell_21d >= LONG_POST_BREAK_DRY_SPELL_DAYS)
            )
            break_after_apr25_days = float((break_date - break_start).days)
        else:
            post_break_10d_rain = 0.0
            post_break_max_dry_spell = float(POST_BREAK_WINDOW_DAYS)
            false_break = 0.0
            post_break_21d_rain = 0.0
            post_break_max_dry_spell_21d = float(LONG_POST_BREAK_WINDOW_DAYS)
            false_break_long = 0.0
            break_after_apr25_days = 999.0

        heat_start = date(harvest_year, 8, 1)
        heat_end = date(harvest_year, 11, 30)
        frost_start = date(harvest_year, 8, 1)
        frost_end = date(harvest_year, 10, 31)
        heat_days = 0
        frost_nights = 0
        cursor = heat_start
        while cursor <= heat_end:
            row = by_date.get(cursor)
            if row is not None and np.isfinite(row["max_temp"]) and row["max_temp"] > HEAT_THRESHOLD_C:
                heat_days += 1
            if cursor <= frost_end and row is not None and np.isfinite(row["min_temp"]) and row["min_temp"] < FROST_THRESHOLD_C:
                frost_nights += 1
            cursor += timedelta(days=1)

        features_by_year[harvest_year] = {
            "weather_break_found_flag": float(break_found),
            "weather_break_after_apr25_days": break_after_apr25_days,
            "weather_break_3day_rain_mm": break_rain_total,
            "weather_postbreak_10d_rain_mm": post_break_10d_rain,
            "weather_postbreak_max_dry_spell_days": float(post_break_max_dry_spell),
            "weather_false_break_flag": false_break,
            "weather_postbreak_21d_rain_mm": post_break_21d_rain,
            "weather_postbreak_max_dry_spell_21d_days": float(post_break_max_dry_spell_21d),
            "weather_false_break_long_flag": false_break_long,
            "weather_heat_days_aug_nov": float(heat_days),
            "weather_frost_nights_aug_oct": float(frost_nights),
        }

    return features_by_year


def _daily_wa_feature_lookup(
    raw_dir: Path,
    harvest_years: tuple[int, ...],
) -> dict[tuple[float, float, int], dict[str, float]]:
    raw_files = sorted(raw_dir.glob("*.csv"))
    if not raw_files:
        raise FileNotFoundError(f"No raw weather files found in {raw_dir}. Run `uv run weather.py fetch` first.")

    lookup: dict[tuple[float, float, int], dict[str, float]] = {}
    for path in raw_files:
        rows = _parse_raw_csv(path)
        if not rows:
            continue
        lat = float(rows[0]["latitude"])
        lon = float(rows[0]["longitude"])
        features_by_year = _compute_daily_wa_features(rows, harvest_years)
        for harvest_year, feature_map in features_by_year.items():
            lookup[(lat, lon, harvest_year)] = feature_map
    return lookup


def build_monthly_weather(raw_dir: Path = WEATHER_CACHE_DIR, output_path: Path = MONTHLY_WEATHER_PATH) -> None:
    raw_files = sorted(raw_dir.glob("*.csv"))
    if not raw_files:
        raise FileNotFoundError(f"No raw weather files found in {raw_dir}. Run `uv run weather.py fetch` first.")

    monthly = {}
    for path in raw_files:
        for row in _parse_raw_csv(path):
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            day = datetime.strptime(row["YYYY-MM-DD"], "%Y-%m-%d").date()
            key = (lat, lon, day.year, day.month)
            bucket = monthly.setdefault(
                key,
                {
                    "n_days": 0,
                    "daily_rain": [],
                    "max_temp": [],
                    "min_temp": [],
                    "vp": [],
                    "radiation": [],
                    "et_short_crop": [],
                },
            )
            bucket["n_days"] += 1
            for column in RAW_VARIABLE_COLUMNS:
                value = row[column]
                bucket[column].append(float(value) if value else np.nan)

    records = []
    for (lat, lon, year, month), values in sorted(monthly.items()):
        record = {
            "weather_grid_lat": lat,
            "weather_grid_lon": lon,
            "year": year,
            "month": month,
            "n_days": values["n_days"],
        }
        for column, (reduction, output_name) in RAW_VARIABLE_COLUMNS.items():
            arr = np.asarray(values[column], dtype=np.float64)
            if reduction == "sum":
                record[output_name] = float(np.nansum(arr))
            elif reduction == "mean":
                record[output_name] = float(np.nanmean(arr))
            else:
                raise ValueError(f"Unsupported reduction: {reduction}")
        records.append(record)

    if not records:
        raise ValueError("No monthly weather records were built from the raw SILO files.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records)
    pq.write_table(table, output_path)
    print(f"Monthly weather written to {output_path} with {len(records)} rows")


def _monthly_lookup(monthly_table) -> dict[tuple[float, float, int, int], dict[str, float]]:
    lookup = {}
    columns = {name: monthly_table[name].to_pylist() for name in monthly_table.column_names}
    for index in range(monthly_table.num_rows):
        key = (
            float(columns["weather_grid_lat"][index]),
            float(columns["weather_grid_lon"][index]),
            int(columns["year"][index]),
            int(columns["month"][index]),
        )
        lookup[key] = {
            "rain_mm": float(columns["rain_mm"][index]),
            "tmax_mean_c": float(columns["tmax_mean_c"][index]),
            "tmin_mean_c": float(columns["tmin_mean_c"][index]),
            "vp_mean_hpa": float(columns["vp_mean_hpa"][index]),
            "radiation_sum_mj_m2": float(columns["radiation_sum_mj_m2"][index]),
            "et_short_crop_sum_mm": float(columns["et_short_crop_sum_mm"][index]),
        }
    return lookup


def _month_values(
    lookup: dict[tuple[float, float, int, int], dict[str, float]], lat: float, lon: float, harvest_year: int
) -> dict[str, dict[str, float]]:
    values = {}
    for key_name, year_offset, month in MONTH_KEYS:
        target_year = harvest_year + year_offset
        bucket = lookup.get((lat, lon, target_year, month))
        if bucket is None:
            raise KeyError(f"Missing monthly weather for lat={lat}, lon={lon}, year={target_year}, month={month}")
        values[key_name] = bucket
    return values


def _seasonal_feature_rows(base_table, monthly_lookup, daily_wa_lookup):
    columns = {name: base_table[name].to_pylist() for name in base_table.column_names}
    weather_columns = defaultdict(list)

    for index in range(base_table.num_rows):
        lat = float(columns["weather_grid_lat"][index])
        lon = float(columns["weather_grid_lon"][index])
        harvest_year = int(columns["year"][index])
        monthly_values = _month_values(monthly_lookup, lat, lon, harvest_year)

        for month_name, metric_map in monthly_values.items():
            for metric_name, metric_value in metric_map.items():
                weather_columns[f"weather_{month_name}_{metric_name}"].append(metric_value)

        for season_name, keys in {
            "inseason": IN_SEASON_MONTH_KEYS,
            "outseason": OUT_SEASON_MONTH_KEYS,
        }.items():
            for metric_name in next(iter(monthly_values.values())).keys():
                values = [monthly_values[key][metric_name] for key in keys]
                if metric_name.endswith("_sum_mm") or metric_name.endswith("_sum_mj_m2") or metric_name == "rain_mm":
                    aggregate = float(sum(values))
                else:
                    aggregate = float(sum(values) / len(values))
                weather_columns[f"weather_{season_name}_{metric_name}"].append(aggregate)

        daily_feature_map = daily_wa_lookup.get((lat, lon, harvest_year))
        if daily_feature_map is None:
            raise KeyError(f"Missing daily WA weather features for lat={lat}, lon={lon}, harvest_year={harvest_year}")
        for feature_name in _daily_feature_names():
            weather_columns[feature_name].append(float(daily_feature_map[feature_name]))

    return weather_columns


def build_v2_dataset(
    data_path: Path = DATA_V1_PATH,
    monthly_path: Path = MONTHLY_WEATHER_PATH,
    raw_dir: Path = WEATHER_CACHE_DIR,
    output_path: Path = DATA_V2_PATH,
    allow_partial: bool = False,
) -> None:
    base_table, _ = load_base_with_grid(data_path)
    monthly_table = pq.read_table(monthly_path)
    monthly_lookup = _monthly_lookup(monthly_table)
    harvest_years = tuple(sorted({int(value) for value in base_table["year"].to_pylist()}))
    daily_wa_lookup = _daily_wa_feature_lookup(raw_dir, harvest_years)
    if allow_partial:
        available_cells = {(key[0], key[1]) for key in monthly_lookup}
        available_daily = {(key[0], key[1]) for key in daily_wa_lookup}
        available_cells &= available_daily
        lat = np.asarray(base_table["weather_grid_lat"].to_numpy(zero_copy_only=False), dtype=np.float64)
        lon = np.asarray(base_table["weather_grid_lon"].to_numpy(zero_copy_only=False), dtype=np.float64)
        mask = np.asarray([(float(a), float(b)) in available_cells for a, b in zip(lat, lon)], dtype=bool)
        base_table = base_table.filter(pa.array(mask))
        if base_table.num_rows == 0:
            raise ValueError("Partial build requested, but no base rows matched the available monthly weather.")
    weather_columns = _seasonal_feature_rows(base_table, monthly_lookup, daily_wa_lookup)

    enriched = base_table
    for name, values in weather_columns.items():
        enriched = enriched.append_column(name, pa.array(values, type=pa.float64()))

    pq.write_table(enriched, output_path)
    print(f"Enriched v2 dataset written to {output_path} with {enriched.num_columns} columns")


def main() -> None:
    parser = argparse.ArgumentParser(description="SILO DataDrill weather pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch_parser = subparsers.add_parser("fetch", help="Fetch raw daily SILO DataDrill weather by snapped grid cell")
    fetch_parser.add_argument("--username", default=None, help="Optional SILO username/email override")
    fetch_parser.add_argument("--password", default=None, help="Optional SILO password override")
    fetch_parser.add_argument("--limit-grids", type=int, default=None, help="Optional cap for sample verification")
    fetch_parser.add_argument("--overwrite", action="store_true", help="Refetch cached raw weather files")
    fetch_parser.add_argument("--pause-seconds", type=float, default=0.0, help="Pause between requests")
    fetch_parser.add_argument("--max-workers", type=int, default=8, help="Concurrent SILO fetch workers")

    subparsers.add_parser("monthly", help="Aggregate cached daily SILO files into monthly weather summaries")
    build_parser = subparsers.add_parser("build-v2", help="Join monthly weather features back to the base parquet")
    build_parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Build only rows whose grid cells exist in the monthly weather cache",
    )
    build_parser.add_argument(
        "--output-path",
        type=Path,
        default=DATA_V2_PATH,
        help="Parquet path for the enriched dataset output",
    )

    all_parser = subparsers.add_parser("all", help="Run fetch, monthly aggregation, and v2 build")
    all_parser.add_argument("--username", default=None, help="Optional SILO username/email override")
    all_parser.add_argument("--password", default=None, help="Optional SILO password override")
    all_parser.add_argument("--limit-grids", type=int, default=None, help="Optional cap for sample verification")
    all_parser.add_argument("--overwrite", action="store_true", help="Refetch cached raw weather files")
    all_parser.add_argument("--pause-seconds", type=float, default=0.0, help="Pause between requests")
    all_parser.add_argument("--max-workers", type=int, default=8, help="Concurrent SILO fetch workers")
    all_parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Build only rows whose grid cells exist in the monthly weather cache",
    )
    all_parser.add_argument(
        "--output-path",
        type=Path,
        default=DATA_V2_PATH,
        help="Parquet path for the enriched dataset output",
    )

    args = parser.parse_args()

    if args.command == "fetch":
        fetch_raw_weather(
            username=args.username,
            password=args.password,
            limit_grids=args.limit_grids,
            overwrite=args.overwrite,
            pause_seconds=args.pause_seconds,
            max_workers=args.max_workers,
        )
    elif args.command == "monthly":
        build_monthly_weather()
    elif args.command == "build-v2":
        build_v2_dataset(output_path=args.output_path, allow_partial=args.allow_partial)
    elif args.command == "all":
        fetch_raw_weather(
            username=args.username,
            password=args.password,
            limit_grids=args.limit_grids,
            overwrite=args.overwrite,
            pause_seconds=args.pause_seconds,
            max_workers=args.max_workers,
        )
        build_monthly_weather()
        build_v2_dataset(output_path=args.output_path, allow_partial=args.allow_partial)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
