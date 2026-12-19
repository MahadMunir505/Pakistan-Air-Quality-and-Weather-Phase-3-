"""
FEATURES — turn the cleaned Phase-01 CSV into a supervised-learning table.

Task      : at hour t, predict PM2.5 at hour t + 24 (regression).
Target    : `target_pm2_5_24h`  (the PM2.5 value of the same city 24 hours later)
Features  : current pollutants and weather, PM2.5 lags (1, 3, 6, 12, 24 h), a 24-hour rolling mean, hour of day,
            wind direction, weekend flag and the city.

Every lag looks only at the PAST and the target looks only at the FUTURE, so a row never contains information
that would not be known at prediction time. Lags and the target are matched by timestamp (not by row position),
so a missing hour leaves a NaN instead of silently shifting the data.

The scalers / imputers / encoders are NOT applied here. They live inside the scikit-learn Pipeline
(ml/pipeline.py) so they are fitted on training data only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

KEY = ["city", "timestamp"]

# Columns that are always used when present (the optional pollutants depend on the API provider).
POLLUTANT_FEATURES = ["pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone",
                      "nitrogen_monoxide", "ammonia", "dust"]
WEATHER_FEATURES = ["temperature", "humidity", "precipitation", "wind_speed", "pressure"]
CYCLICAL_FEATURES = ["hour", "wind_direction"]           # angles: 23:00 is next to 00:00, 359° is next to 0°
CATEGORICAL_FEATURES = ["city"]
BINARY_FEATURES = ["is_weekend"]


def lag_names() -> list[str]:
    return [f"pm2_5_lag_{h}h" for h in config.LAG_HOURS] + [f"pm2_5_mean_{config.ROLLING_HOURS}h"]


def _value_at_offset(df: pd.DataFrame, col: str, hours: int, new_name: str) -> pd.DataFrame:
    """For every (city, timestamp) return `col` as it was `hours` hours earlier (negative hours = later)."""
    shifted = df[[*KEY, col]].copy()
    shifted["timestamp"] = shifted["timestamp"] + pd.Timedelta(hours=hours)
    return shifted.rename(columns={col: new_name})


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add PM2.5 lags and the 24-hour rolling mean (past values only)."""
    out = df.copy()
    for h in config.LAG_HOURS:
        out = out.merge(_value_at_offset(df, "pm2_5", h, f"pm2_5_lag_{h}h"), on=KEY, how="left")
    roll = (df.sort_values(KEY).set_index("timestamp").groupby("city")["pm2_5"]
              .rolling(f"{config.ROLLING_HOURS}h", min_periods=1).mean()
              .rename(f"pm2_5_mean_{config.ROLLING_HOURS}h").reset_index())
    return out.merge(roll, on=KEY, how="left")


def add_target(df: pd.DataFrame, horizon: int = config.HORIZON_HOURS) -> pd.DataFrame:
    """Add the target: PM2.5 of the same city `horizon` hours LATER (NaN for the last `horizon` hours)."""
    future = _value_at_offset(df, "pm2_5", -horizon, config.TARGET)
    return df.merge(future, on=KEY, how="left")


def feature_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Group the model inputs by how the pipeline must treat them (only columns that exist are returned)."""
    has = lambda cols: [c for c in cols if c in df.columns]  # noqa: E731
    numeric = has(POLLUTANT_FEATURES) + has(WEATHER_FEATURES) + lag_names() + has(BINARY_FEATURES)
    return {"numeric": numeric, "cyclical": has(CYCLICAL_FEATURES), "categorical": has(CATEGORICAL_FEATURES)}


def all_feature_names(df: pd.DataFrame) -> list[str]:
    groups = feature_columns(df)
    return groups["numeric"] + groups["cyclical"] + groups["categorical"]


def build_feature_frame(clean: pd.DataFrame) -> pd.DataFrame:
    """All rows with their features (the target is NaN where the future is unknown). Used for forecasting too."""
    df = clean.sort_values(KEY).reset_index(drop=True)
    df = add_lag_features(df)
    df = add_target(df)
    return df.sort_values(["timestamp", "city"]).reset_index(drop=True)      # time order: needed for time splits


def build_ml_dataset(clean: pd.DataFrame) -> pd.DataFrame:
    """Rows that have a known target. `aqi` is deliberately NOT a feature: it is a function of PM2.5."""
    df = build_feature_frame(clean)
    return df[df[config.TARGET].notna()].reset_index(drop=True)


def load_ml_dataset(path: Path = config.PROCESSED_PATH) -> tuple[pd.DataFrame, int]:
    """Reload the Phase-01 cleaned CSV and build the ML table. Returns (ml_table, rows_in_cleaned_csv)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run Phase 01 first: python etl/etl_pipeline.py")
    clean = pd.read_csv(path, parse_dates=["timestamp", "date"])
    return build_ml_dataset(clean), int(len(clean))


class CyclicalEncoder(BaseEstimator, TransformerMixin):
    """Encode angle-like columns as (sin, cos) pairs, e.g. hour (period 24) and wind direction (period 360).

    Without this, a model would think hour 23 and hour 0 are far apart. It learns nothing from the data
    (the periods are fixed constants), so it can never leak information from the test set.
    """

    def __init__(self, columns=("hour", "wind_direction"), periods=(24, 360)):
        self.columns = columns
        self.periods = periods

    def fit(self, X, y=None):
        self.n_features_in_ = len(self.columns)
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        X = pd.DataFrame(X, columns=list(self.columns)) if not isinstance(X, pd.DataFrame) else X[list(self.columns)]
        parts = []
        for col, period in zip(self.columns, self.periods):
            angle = 2 * np.pi * X[col].astype(float).to_numpy() / period
            parts += [np.sin(angle), np.cos(angle)]
        return np.column_stack(parts)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_{fn}" for c in self.columns for fn in ("sin", "cos")])
