"""
ETL pipeline — Pakistan Air Quality and Weather (Phase 01)

EXTRACT   live API calls (etl/extract.py): OpenWeather air pollution (free key from .env) + Open-Meteo weather;
          an untouched raw copy is saved to data/raw/
TRANSFORM remove duplicates -> fix types -> handle missing values -> validate with Pydantic (etl/schema.py)
          -> add calendar features + AQI -> outlier analysis
LOAD      cleaned CSV (index=False, overwritten every run, so a rerun never adds duplicates) + SQLite table

Usage
    python etl/etl_pipeline.py                        # live API call (default)
    python etl/etl_pipeline.py --past-days 30
    python etl/etl_pipeline.py --source saved         # reuse data/raw/api_raw.csv (no internet)
    python etl/etl_pipeline.py --source csv --input path/to/dataset.csv
"""
import argparse
import json
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from etl.extract import (CORE_AIR_COLS, NUMERIC_BASE, OPTIONAL_AIR_COLS, WEATHER_COLS,  # noqa: E402
                         fetch_dataset, read_csv_source)
from etl.http_client import ApiError, AuthError  # noqa: E402
from etl.schema import validate_records  # noqa: E402

SEASON_BY_MONTH = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                   6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}

# US EPA PM2.5 AQI breakpoints (2024 revision): (conc_low, conc_high, aqi_low, aqi_high), µg/m³.
# Check against the EPA "Technical Assistance Document for the Reporting of Daily Air Quality" if needed.
PM25_BREAKPOINTS = [
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),
]


# =========================================================================== helpers
def pm25_to_aqi(pm25: pd.Series) -> pd.Series:
    """Piece-wise linear conversion of PM2.5 (µg/m³) to the US EPA AQI."""
    conc = pm25.astype(float).clip(lower=0).round(1)
    aqi = pd.Series(np.nan, index=conc.index, dtype="float64")
    for c_lo, c_hi, i_lo, i_hi in PM25_BREAKPOINTS:
        mask = (conc >= c_lo) & (conc <= c_hi)
        aqi[mask] = (i_hi - i_lo) / (c_hi - c_lo) * (conc[mask] - c_lo) + i_lo
    aqi[conc > PM25_BREAKPOINTS[-1][1]] = 500
    return aqi.round().astype("Int64")


def aqi_to_category(aqi: pd.Series) -> pd.Series:
    cats = pd.cut(aqi.astype(float), bins=[-1, 50, 100, 150, 200, 300, 500], labels=config.AQI_CATEGORIES)
    return cats.astype("object")


# =========================================================================== EXTRACT
def extract(source: str = "api", past_days: int = config.settings.past_days,
            input_path: Path | None = None, provider: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Get the raw data.

    source='api'   live API calls (default). Needs OPENWEATHER_API_KEY when the provider is OpenWeather.
    source='saved' reuse data/raw/api_raw.csv (no internet).
    source='csv'   read a supplied CSV file (--input).
    """
    fallback_reason = None
    air_provider = "n/a"
    if source == "api":
        air_provider = config.resolve_air_provider(provider)
        if air_provider == "openweather" and not config.openweather_key():
            raise AuthError("OPENWEATHER_API_KEY is empty. Copy .env.example to .env and paste your free key "
                            "(https://home.openweathermap.org/api_keys), or set AIR_PROVIDER=open-meteo.")
        try:
            df = fetch_dataset(past_days, air_provider)
            config.RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(config.RAW_PATH, index=False)            # untouched copy of what the API returned
            origin = "Live API call"
        except AuthError:
            raise                                              # a wrong key must be fixed, not hidden by a fallback
        except ApiError as exc:
            if not config.RAW_PATH.exists():
                raise
            fallback_reason = str(exc)
            print(f"[EXTRACT] API unavailable ({exc}); falling back to the saved raw copy.", file=sys.stderr)
            df = pd.read_csv(config.RAW_PATH, parse_dates=["timestamp"])
            origin = "Saved raw copy (API unavailable)"
    elif source == "saved":
        if not config.RAW_PATH.exists():
            raise FileNotFoundError(f"{config.RAW_PATH} not found. Run once with --source api first.")
        df = pd.read_csv(config.RAW_PATH, parse_dates=["timestamp"])
        origin = "Saved raw copy (requested)"
    elif source == "csv":
        if input_path is None or not Path(input_path).exists():
            raise FileNotFoundError("--source csv needs --input path/to/file.csv")
        df = read_csv_source(Path(input_path))
        config.CSV_COPY_PATH.parent.mkdir(parents=True, exist_ok=True)
        if Path(input_path).resolve() != config.CSV_COPY_PATH.resolve():
            shutil.copy2(input_path, config.CSV_COPY_PATH)      # keep the original untouched in data/raw/
        origin = f"CSV file: {Path(input_path).name}"
    else:
        raise ValueError(f"Unknown source '{source}'")

    uses_ow = air_provider == "openweather"
    info = {
        "origin": origin,
        "fallback_reason": fallback_reason,
        "air_provider": {"openweather": "OpenWeather Air Pollution API (free key)",
                         "open-meteo": "Open-Meteo Air Quality API (keyless)",
                         "n/a": "as in the saved/supplied file"}[air_provider],
        "weather_provider": "Open-Meteo Weather API (keyless)" if source == "api" else "as in the saved/supplied file",
        "endpoints": {"Air quality": config.OPENWEATHER_AIR_HISTORY_URL if uses_ow else config.OPEN_METEO_AIR_URL,
                      "Weather": config.OPEN_METEO_WEATHER_URL} if source == "api" else {},
        "query_parameters": {
            "lat / lon (latitude / longitude)": "coordinates of each city",
            "start / end" if uses_ow else "past_days": ("UNIX time window, requested in 30-day chunks" if uses_ow
                                                       else f"{past_days} days of history"),
            "hourly": "variables requested (pollutants / weather)",
            "timezone": config.TIMEZONE,
            "appid": "API key from .env via pydantic-settings" if uses_ow else "not used (keyless provider)",
        } if source == "api" else {},
        "api_key_configured": bool(config.openweather_key()),
        "past_days": past_days,
        "cities": sorted(df["city"].unique().tolist()),
        "original_rows": int(len(df)),
        "original_columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "attribution": "Air quality: OpenWeather (ODbL) or Open-Meteo/CAMS (CC BY 4.0); weather: Open-Meteo.com (CC BY 4.0)",
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
    }
    print(f"[EXTRACT] {origin}: {info['original_rows']:,} rows x {info['original_columns']} columns")
    return df, info


# =========================================================================== TRANSFORM
def remove_duplicates(df: pd.DataFrame, log: list) -> tuple[pd.DataFrame, dict]:
    full = int(df.duplicated().sum())
    key = int(df.duplicated(subset=["city", "timestamp"]).sum())
    out = df.drop_duplicates().drop_duplicates(subset=["city", "timestamp"], keep="first")
    info = {"full_row_duplicates": full, "city_timestamp_duplicates": key,
            "removed": int(len(df) - len(out)), "remaining": int(len(out))}
    log.append(f"Duplicates: {info['removed']} removed (a city can have only one reading per hour); {info['remaining']:,} rows remain")
    print(f"[TRANSFORM] duplicates removed: {info['removed']}")
    return out, info


def numeric_columns(df: pd.DataFrame) -> list[str]:
    """Measurement columns present in this dataset (the optional pollutants depend on the provider)."""
    return [c for c in [*NUMERIC_BASE, *OPTIONAL_AIR_COLS] if c in df.columns]


def drop_empty_optional_columns(df: pd.DataFrame, log: list) -> pd.DataFrame:
    empty = [c for c in OPTIONAL_AIR_COLS if c in df.columns and df[c].isna().all()]
    if empty:
        log.append(f"Columns dropped because the source had no values: {', '.join(empty)}")
    return df.drop(columns=empty)


def convert_types(df: pd.DataFrame, log: list) -> tuple[pd.DataFrame, dict]:
    """timestamp -> datetime, measurements -> numbers. Unparseable values become NaN and are counted."""
    df = df.copy()
    cols = numeric_columns(df)
    before_na = df[cols].isna().sum().sum()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["city"] = df["city"].astype("string").str.strip().str.title()
    coerced = int(df[cols].isna().sum().sum() - before_na)
    log.append(f"Types: timestamp -> datetime, {len(cols)} measurement columns -> float, city text trimmed. "
               f"{coerced} unparseable values became missing")
    return df, {"unparseable_values_set_to_missing": coerced,
                "dtypes_after": {c: str(t) for c, t in df.dtypes.items()}}


def handle_missing(df: pd.DataFrame, log: list) -> tuple[pd.DataFrame, dict]:
    """Per-city time interpolation (max 6 h), then city median. Never a blind zero-fill."""
    df = df.sort_values(["city", "timestamp"]).reset_index(drop=True)
    decisions = {}
    for col in numeric_columns(df):
        n_missing = int(df[col].isna().sum())
        if n_missing == 0:
            continue
        df[col] = df.groupby("city")[col].transform(lambda s: s.interpolate(limit=6, limit_direction="both"))
        df[col] = df[col].fillna(df.groupby("city")[col].transform("median"))
        df[col] = df[col].fillna(df[col].median())
        decisions[col] = f"{n_missing} filled (city interpolation up to 6 h, then city median)"
    log.append("Missing values: " + ("; ".join(f"{k}: {v}" for k, v in decisions.items()) if decisions
                                      else "none found - no imputation needed"))
    return df, decisions


def add_features(df: pd.DataFrame, log: list) -> pd.DataFrame:
    df = df.copy()
    ts = df["timestamp"]
    df["date"] = ts.dt.normalize()
    df["year"], df["month"], df["day"] = ts.dt.year, ts.dt.month, ts.dt.day
    df["week"] = ts.dt.isocalendar().week.astype(int)
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.day_name()
    df["month_name"] = ts.dt.month_name()
    df["is_weekend"] = (ts.dt.day_of_week >= 5).astype(int)
    df["season"] = ts.dt.month.map(SEASON_BY_MONTH)
    df["aqi"] = pm25_to_aqi(df["pm2_5"])
    df["aqi_category"] = aqi_to_category(df["aqi"])
    log.append("Features: date, year, month, day, week, hour, day_of_week, month_name, is_weekend, season; "
               "numeric AQI derived from PM2.5 (US EPA breakpoints) plus its category")
    return df


def analyse_outliers(df: pd.DataFrame, log: list) -> list[dict]:
    """IQR and Z-score screening. Extremes are kept: they passed the physical limits, so they are real events."""
    rows = []
    pollutants = [c for c in [*CORE_AIR_COLS, *OPTIONAL_AIR_COLS] if c in df.columns]
    for col in [*pollutants, "temperature", "humidity", "precipitation", "wind_speed", "pressure"]:
        s = df[col].astype(float)
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        std = s.std(ddof=0)
        z = (s - s.mean()) / std if std > 0 else s * 0
        rows.append({"variable": col, "q1": round(q1, 2), "q3": round(q3, 2),
                     "iqr_lower": round(lo, 2), "iqr_upper": round(hi, 2),
                     "iqr_outliers": int(((s < lo) | (s > hi)).sum()),
                     "zscore_outliers": int((z.abs() > 3).sum()), "max": round(s.max(), 2),
                     "decision": "Kept - inside physical limits, treated as a genuine extreme"})
    log.append("Outliers: IQR and |z|>3 screening done; none deleted (pollution spikes are real events)")
    return rows


def transform(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    log: list[str] = []
    missing_before = df_raw.isna().sum()

    df_raw = drop_empty_optional_columns(df_raw, log)
    df, duplicates = remove_duplicates(df_raw, log)                 # 1
    df, types = convert_types(df, log)                              # 2
    df, missing_decisions = handle_missing(df, log)                 # 3 (before validation: gaps are imputed, not rejected)
    df, rejected, validation = validate_records(df)                 # 4 Pydantic
    log.append(f"Validation (Pydantic): {validation['rows_rejected']} rows broke a constraint and were quarantined "
               f"in rejected_records.csv; the pipeline continued")
    if df.empty:
        raise ValueError("Every row was rejected by validation - check the data source.")
    df = add_features(df, log)                                      # 5
    outliers = analyse_outliers(df, log)                            # 6

    counts = df.groupby("city").size()
    full_range = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h")
    gaps = {c: int(len(full_range) - n) for c, n in counts.items()}

    ordered = ["timestamp", "date", "city", "latitude", "longitude", "aqi", "aqi_category", "pm2_5", "pm10",
               "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone",
               *[c for c in OPTIONAL_AIR_COLS if c in df.columns], *WEATHER_COLS,
               "year", "month", "month_name", "day", "week", "day_of_week", "hour", "is_weekend", "season"]
    df = df[ordered].sort_values(["city", "timestamp"]).reset_index(drop=True)

    details = {
        "rows_in": int(len(df_raw)), "rows_out": int(len(df)),
        "missing_before": {c: int(v) for c, v in missing_before.items()},
        "missing_before_total": int(missing_before.sum()),
        "missing_after": {c: int(v) for c, v in df.isna().sum().items()},
        "missing_after_total": int(df.isna().sum().sum()),
        "missing_decisions": missing_decisions,
        "duplicates": duplicates, "types": types, "validation": validation,
        "outliers": outliers, "missing_hours_per_city": gaps, "transformations": log,
    }
    return df, rejected, details


# =========================================================================== LOAD
def load(df: pd.DataFrame, rejected: pd.DataFrame, path: Path = config.PROCESSED_PATH,
         rejected_path: Path = config.REJECTED_PATH, db_path: Path | None = config.DB_PATH) -> dict:
    """Write the cleaned CSV (and a SQLite table).

    * to_csv(..., index=False) -> pandas' row numbers are not written as a useless extra column.
    * The CSV is OVERWRITTEN (mode 'w'), never appended, and rows are unique per (city, timestamp);
      the SQLite table is replaced (if_exists='replace'). Running the pipeline twice cannot add duplicates.
    * The CSV is read back with read_csv to prove it round-trips and holds no duplicate keys.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    if len(rejected):
        rejected.to_csv(rejected_path, index=False)
    elif rejected_path.exists():
        rejected_path.unlink()                                       # stale file from an older run

    check = pd.read_csv(path)
    dup_keys = int(check.duplicated(subset=["city", "timestamp"]).sum())

    db_rows = None
    if db_path is not None:
        with sqlite3.connect(db_path) as con:
            df.to_sql(config.DB_TABLE, con, if_exists="replace", index=False)
            db_rows = int(con.execute(f"SELECT COUNT(*) FROM {config.DB_TABLE}").fetchone()[0])

    shown = path.relative_to(config.BASE_DIR) if path.is_relative_to(config.BASE_DIR) else path
    print(f"[LOAD] {len(df):,} rows -> {shown} (reloaded: {len(check):,} rows, {dup_keys} duplicate keys)"
          + (f"; SQLite table '{config.DB_TABLE}': {db_rows:,} rows" if db_rows is not None else ""))
    ok = len(check) == len(df) and dup_keys == 0 and (db_rows is None or db_rows == len(df))
    return {"csv_path": str(shown), "final_rows": int(len(df)), "final_columns": int(df.shape[1]),
            "reloaded_rows": int(len(check)), "duplicate_keys_after_reload": dup_keys,
            "sqlite_table": config.DB_TABLE if db_rows is not None else None, "sqlite_rows": db_rows,
            "rejected_rows_written": int(len(rejected)), "status": "Ready" if ok else "Check required"}


def quality_scores(info: dict, details: dict, loaded: dict) -> dict:
    cells = info["original_rows"] * info["original_columns"]
    completeness = 100 * (1 - details["missing_before_total"] / cells) if cells else 0
    v = details["validation"]
    validity = 100 * v["rows_valid"] / max(v["rows_checked"], 1)
    uniqueness = 100 * (1 - details["duplicates"]["removed"] / max(info["original_rows"], 1))
    return {"completeness_pct": round(completeness, 2), "validity_pct": round(validity, 2),
            "uniqueness_pct": round(uniqueness, 2),
            "overall_quality_pct": round(float(np.mean([completeness, validity, uniqueness])), 2),
            "rows_retained_pct": round(100 * loaded["final_rows"] / max(info["original_rows"], 1), 2)}


def run(source: str = "api", past_days: int = config.settings.past_days,
        input_path: Path | None = None, provider: str | None = None) -> dict:
    raw_df, extract_info = extract(source, past_days, input_path, provider)
    clean_df, rejected, details = transform(raw_df)
    loaded = load(clean_df, rejected)
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "extract": extract_info, "transform": details, "load": loaded,
        "quality": quality_scores(extract_info, details, loaded),
        "date_range": {"start": str(clean_df["timestamp"].min()), "end": str(clean_df["timestamp"].max())},
        "cities": sorted(clean_df["city"].unique().tolist()),
    }
    config.ETL_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.ETL_REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"[REPORT] {config.ETL_REPORT_PATH.relative_to(config.BASE_DIR)}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Phase-01 ETL pipeline")
    parser.add_argument("--source", choices=["api", "saved", "csv"], default="api",
                        help="api = live API calls (default); saved = reuse data/raw/api_raw.csv; csv = a supplied file")
    parser.add_argument("--input", type=Path, help="CSV path (with --source csv)")
    parser.add_argument("--past-days", type=int, default=config.settings.past_days, help="days of history, 1-92")
    parser.add_argument("--air-provider", choices=["auto", "openweather", "open-meteo"], default=None,
                        help="pollutant data source (default: AIR_PROVIDER from .env, i.e. auto)")
    args = parser.parse_args()
    try:
        run(args.source, args.past_days, args.input, args.air_provider)
    except (AuthError, FileNotFoundError, ValueError) as exc:
        sys.exit(f"ERROR: {exc}")
