"""
Open-Meteo client (free, no API key, non-commercial use).

  Weather      GET https://api.open-meteo.com/v1/forecast
  Air quality  GET https://air-quality-api.open-meteo.com/v1/air-quality   (fallback provider)

Query parameters
  latitude, longitude  the city's coordinates
  hourly               comma-separated variables wanted
  timezone             Asia/Karachi, so timestamps are local time
  past_days            days of history to include (max 92)
  forecast_days        1 (hours that have not happened yet are dropped later)

Attribution: Open-Meteo.com (CC BY 4.0). Air quality is CAMS (Copernicus) model data on a coarse grid.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from etl.http_client import ApiError, get_json  # noqa: E402

# Open-Meteo variable name -> column name used in this project
WEATHER_VARS = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "precipitation": "precipitation",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
    "pressure_msl": "pressure",
}
AIR_VARS = {"pm10": "pm10", "pm2_5": "pm2_5", "carbon_monoxide": "carbon_monoxide",
            "nitrogen_dioxide": "nitrogen_dioxide", "sulphur_dioxide": "sulphur_dioxide",
            "ozone": "ozone", "dust": "dust"}


def _base(lat: float, lon: float, past_days: int) -> dict:
    return {"latitude": lat, "longitude": lon, "timezone": config.TIMEZONE,
            "past_days": past_days, "forecast_days": 1}


def _hourly_frame(payload: dict, rename: dict) -> pd.DataFrame:
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise ApiError("Open-Meteo response contains no hourly data.")
    df = pd.DataFrame(hourly).rename(columns={"time": "timestamp", **rename})
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def fetch_weather(lat: float, lon: float, past_days: int) -> pd.DataFrame:
    """Hourly weather columns for one location (local time)."""
    payload = get_json(config.OPEN_METEO_WEATHER_URL,
                       {**_base(lat, lon, past_days), "hourly": ",".join(WEATHER_VARS)}, name="Open-Meteo weather")
    return _hourly_frame(payload, WEATHER_VARS)


def fetch_air(lat: float, lon: float, past_days: int) -> pd.DataFrame:
    """Hourly pollutant columns for one location (keyless fallback provider)."""
    payload = get_json(config.OPEN_METEO_AIR_URL,
                       {**_base(lat, lon, past_days), "hourly": ",".join(AIR_VARS)}, name="Open-Meteo air quality")
    return _hourly_frame(payload, AIR_VARS)
