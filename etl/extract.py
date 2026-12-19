"""
EXTRACT — combine the providers into one raw hourly DataFrame.

  weather    Open-Meteo (keyless)                         -> temperature, humidity, precipitation, wind, pressure
  pollutants OpenWeather (free key)  or  Open-Meteo (keyless fallback)   chosen by config.resolve_air_provider()

One city that fails (after retries) is skipped with a warning. An AuthError (bad or missing key) stops the run,
because every city would fail the same way.
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from etl import open_meteo_client as om  # noqa: E402
from etl import openweather_client as ow  # noqa: E402
from etl.http_client import ApiError, AuthError  # noqa: E402

WEATHER_COLS = list(om.WEATHER_VARS.values())
CORE_AIR_COLS = ["pm10", "pm2_5", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone"]
OPTIONAL_AIR_COLS = ["nitrogen_monoxide", "ammonia", "dust"]       # depends on the provider
NUMERIC_BASE = ["latitude", "longitude", *CORE_AIR_COLS, *WEATHER_COLS]
REQUIRED_COLUMNS = ["timestamp", "city", *NUMERIC_BASE]


def fetch_city(city: str, lat: float, lon: float, past_days: int, provider: str) -> pd.DataFrame:
    weather = om.fetch_weather(lat, lon, past_days)
    air = ow.fetch_air(lat, lon, past_days) if provider == "openweather" else om.fetch_air(lat, lon, past_days)
    df = weather.merge(air, on="timestamp", how="inner")
    df["city"], df["latitude"], df["longitude"] = city, lat, lon
    return df


def fetch_dataset(past_days: int = config.settings.past_days, provider: str | None = None,
                  cities: dict | None = None) -> pd.DataFrame:
    """Download every city and return one raw DataFrame (hours that have not happened yet are dropped)."""
    provider = config.resolve_air_provider(provider)
    past_days = min(max(int(past_days), 1), config.MAX_PAST_DAYS)
    frames = []
    for name, (lat, lon) in (cities or config.CITIES).items():
        try:
            frames.append(fetch_city(name, lat, lon, past_days, provider))
            print(f"[API] {name}: {len(frames[-1]):,} hourly rows")
        except AuthError:
            raise
        except ApiError as exc:
            print(f"[API] WARNING - {name} skipped: {exc}", file=sys.stderr)
        time.sleep(0.3)  # stay well inside the free rate limits
    if not frames:
        raise ApiError("No city could be downloaded. Check the internet connection.")
    df = pd.concat(frames, ignore_index=True)
    now_local = pd.Timestamp.now(tz=config.TIMEZONE).tz_localize(None)
    cols = ["timestamp", "city", "latitude", "longitude", *CORE_AIR_COLS,
            *[c for c in OPTIONAL_AIR_COLS if c in df.columns], *WEATHER_COLS]
    return df[df["timestamp"] <= now_local][cols].sort_values(["city", "timestamp"]).reset_index(drop=True)


def read_csv_source(path: Path) -> pd.DataFrame:
    """Read a supplied CSV (e.g. the original course dataset) and check that the required columns exist."""
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Could not decode {path}")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {', '.join(missing)}")
    keep = [*REQUIRED_COLUMNS, *[c for c in OPTIONAL_AIR_COLS if c in df.columns]]
    return df[keep]
