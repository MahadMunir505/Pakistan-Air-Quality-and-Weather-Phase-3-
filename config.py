"""
Central configuration: paths, API settings and variable metadata.

Secrets are read with **pydantic-settings** (class `Settings`): it loads OPENWEATHER_API_KEY from a local
`.env` file or from a real environment variable. The key is never written in the code and never committed
(`.env` is in `.gitignore`); `SecretStr` also keeps it out of repr() and logs.
"""
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Typed settings loaded from the environment / .env file."""

    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore")

    # Free key from https://home.openweathermap.org/api_keys (Air Pollution API). Leave empty to use Open-Meteo.
    openweather_api_key: SecretStr = SecretStr("")
    # auto = OpenWeather when a key is set, otherwise keyless Open-Meteo air quality.
    air_provider: Literal["auto", "openweather", "open-meteo"] = "auto"
    past_days: int = Field(default=60, ge=1, le=92)   # Open-Meteo weather allows at most 92 past days


settings = Settings()


def openweather_key() -> str:
    """The OpenWeather key as a plain string ('' when none is configured)."""
    return settings.openweather_api_key.get_secret_value().strip()


def resolve_air_provider(requested: str | None = None) -> str:
    """Which service supplies the pollutant data: 'openweather' (needs a key) or 'open-meteo' (keyless)."""
    choice = requested or settings.air_provider
    if choice == "auto":
        return "openweather" if openweather_key() else "open-meteo"
    return choice


# ------------------------------------------------------------------ paths
RAW_PATH = BASE_DIR / "data" / "raw" / "api_raw.csv"                   # untouched API response (saved copy)
CSV_COPY_PATH = BASE_DIR / "data" / "raw" / "original_dataset.csv"     # copy of a supplied CSV (--source csv)
PROCESSED_PATH = BASE_DIR / "data" / "processed" / "cleaned_dataset.csv"
REJECTED_PATH = BASE_DIR / "data" / "processed" / "rejected_records.csv"
DB_PATH = BASE_DIR / "data" / "processed" / "air_quality.db"
DB_TABLE = "air_quality"
ETL_REPORT_PATH = BASE_DIR / "reports" / "etl_report.json"

# ------------------------------------------------------------------ APIs
OPENWEATHER_AIR_HISTORY_URL = "https://api.openweathermap.org/data/2.5/air_pollution/history"  # key required
OPEN_METEO_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"                               # keyless
OPEN_METEO_AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"                    # keyless
TIMEZONE = "Asia/Karachi"
MAX_PAST_DAYS = 92

# City name -> (latitude, longitude)
CITIES = {
    "Lahore": (31.5204, 74.3587),
    "Karachi": (24.8607, 67.0011),
    "Islamabad": (33.6844, 73.0479),
    "Rawalpindi": (33.5651, 73.0169),
    "Faisalabad": (31.4504, 73.1350),
    "Multan": (30.1575, 71.5249),
    "Peshawar": (34.0151, 71.5249),
    "Quetta": (30.1798, 66.9750),
    "Rahim Yar Khan": (28.4202, 70.2952),
    "Sialkot": (32.4945, 74.5229),
}

# ------------------------------------------------------------------ variable metadata
# The dashboard shows only the columns that exist in the loaded dataset (the last three depend on the provider).
POLLUTANTS = {
    "aqi": "AQI (from PM2.5)",
    "pm2_5": "PM2.5 (µg/m³)",
    "pm10": "PM10 (µg/m³)",
    "carbon_monoxide": "CO (µg/m³)",
    "nitrogen_dioxide": "NO₂ (µg/m³)",
    "sulphur_dioxide": "SO₂ (µg/m³)",
    "ozone": "O₃ (µg/m³)",
    "nitrogen_monoxide": "NO (µg/m³)",     # OpenWeather only
    "ammonia": "NH₃ (µg/m³)",              # OpenWeather only
    "dust": "Dust (µg/m³)",                # Open-Meteo only
}
WEATHER = {
    "temperature": "Temperature (°C)",
    "humidity": "Humidity (%)",
    "precipitation": "Precipitation (mm)",
    "wind_speed": "Wind speed (km/h)",
    "wind_direction": "Wind direction (°)",
    "pressure": "Pressure (hPa)",
}
AQI_CATEGORIES = ["Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy", "Hazardous"]


# =====================================================================================================
# PHASE 02 — scikit-learn machine-learning pipeline
# =====================================================================================================
# Task: from what is known at hour t, predict PM2.5 at hour t + HORIZON_HOURS (regression).
HORIZON_HOURS = 24
TARGET = f"target_pm2_5_{HORIZON_HOURS}h"
LAG_HOURS = [1, 3, 6, 12, 24]          # PM2.5 as it was this many hours ago (same city)
ROLLING_HOURS = 24                      # mean PM2.5 over the last 24 hours (same city)
TEST_FRACTION = 0.20                    # the LAST 20 % of the time line is the held-out test set
CV_SPLITS = 5                           # TimeSeriesSplit folds inside the training period
RANDOM_STATE = 42

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"                                     # fitted sklearn Pipeline
ML_REPORT_PATH = BASE_DIR / "reports" / "ml_report.json"                         # every number shown in the app
CV_RESULTS_PATH = BASE_DIR / "reports" / "cv_results.csv"                        # one row per hyper-parameter candidate
TEST_PREDICTIONS_PATH = BASE_DIR / "data" / "processed" / "test_predictions.csv"  # held-out rows + predictions


# =====================================================================================================
# PHASE 03 — PyTorch model, Optuna tuning and MLflow tracking
# =====================================================================================================
# Same task and the SAME held-out test set as Phase 02 (so the two phases can be compared fairly).
DL_SEED = 42
DL_VAL_FRACTION = 0.15                  # the last 15 % of the TRAINING period (in time) = validation set
DL_MAX_EPOCHS = 60                      # upper limit for one training run (early stopping usually stops sooner)
DL_PATIENCE = 8                         # stop when the validation loss has not improved for this many epochs
DL_N_TRIALS = 20                        # Optuna trials (= tuning runs)
DL_LOSS = "huber"                       # huber | mse | mae   (see dl/train.py make_loss for the reasoning)
DL_HUBER_DELTA = 1.0                    # in standard deviations of the target (the loss works on standardised PM2.5)

MLFLOW_EXPERIMENT = "air-quality-pm25-pytorch"
MLFLOW_DB = BASE_DIR / "mlflow.db"                                    # tracking store (parameters, metrics, run info)
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"
MLFLOW_ARTIFACT_DIR = BASE_DIR / "mlartifacts"                        # artifact store (plots, files, the logged model)
MLFLOW_UI_URL = "http://127.0.0.1:5000"

DL_REPORT_PATH = BASE_DIR / "reports" / "dl_report.json"                          # every number shown in the app
DL_TRIALS_PATH = BASE_DIR / "reports" / "dl_trials.csv"                           # one row per Optuna trial
DL_TEST_PREDICTIONS_PATH = BASE_DIR / "data" / "processed" / "dl_test_predictions.csv"
