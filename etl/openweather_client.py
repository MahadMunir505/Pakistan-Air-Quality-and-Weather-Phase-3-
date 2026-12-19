"""
OpenWeather Air Pollution client — needs a FREE API key.

  GET https://api.openweathermap.org/data/2.5/air_pollution/history

Query parameters
  lat, lon   the city's coordinates
  start,end  UNIX time in UTC; history is available from 27 Nov 2020 (we ask in 30-day windows)
  appid      the API key. It is read from .env by pydantic-settings (config.py), never hard-coded.

Response: {"list": [{"dt": <unix>, "main": {"aqi": 1-5}, "components": {co, no, no2, o3, so2, pm2_5, pm10, nh3}}]}
All concentrations are in µg/m³. Free plan: 60 calls/minute, 1,000,000 calls/month.
Get a key: https://home.openweathermap.org/users/sign_up  ->  "My API keys". New keys can take up to ~2 hours to activate.
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from etl.http_client import ApiError, AuthError, get_json  # noqa: E402

CHUNK_DAYS = 30
COMPONENTS = {"pm2_5": "pm2_5", "pm10": "pm10", "co": "carbon_monoxide", "no2": "nitrogen_dioxide",
              "so2": "sulphur_dioxide", "o3": "ozone", "no": "nitrogen_monoxide", "nh3": "ammonia"}
AUTH_HINT = ("Check OPENWEATHER_API_KEY in your .env file. A key created in the last ~2 hours may not be active yet. "
             "Keys are listed at https://home.openweathermap.org/api_keys")


def fetch_air(lat: float, lon: float, past_days: int) -> pd.DataFrame:
    """Hourly pollutant columns for one location, with timestamps converted to local (Asia/Karachi) time."""
    key = config.openweather_key()
    if not key:
        raise AuthError("OPENWEATHER_API_KEY is empty. Add it to .env, or set AIR_PROVIDER=open-meteo.")
    end = int(time.time())
    start = end - past_days * 86400
    rows = []
    for window_start in range(start, end, CHUNK_DAYS * 86400):
        window_end = min(window_start + CHUNK_DAYS * 86400, end)
        payload = get_json(config.OPENWEATHER_AIR_HISTORY_URL,
                           {"lat": lat, "lon": lon, "start": window_start, "end": window_end, "appid": key},
                           name="OpenWeather air pollution", secret=key, auth_hint=AUTH_HINT)
        rows += [{"dt": item["dt"], **item.get("components", {})} for item in payload.get("list", [])]
    if not rows:
        raise ApiError("OpenWeather returned no air-pollution records for this location and period.")
    df = pd.DataFrame(rows).rename(columns=COMPONENTS)
    utc = pd.to_datetime(df.pop("dt"), unit="s", utc=True)
    df.insert(0, "timestamp", utc.dt.tz_convert(config.TIMEZONE).dt.tz_localize(None).dt.floor("h"))
    return df.drop_duplicates(subset="timestamp", keep="last")[["timestamp", *COMPONENTS.values()]]


if __name__ == "__main__":
    # Quick key check:  python etl/openweather_client.py
    try:
        sample = fetch_air(*config.CITIES["Lahore"], past_days=1)
    except ApiError as exc:
        sys.exit(f"KEY CHECK FAILED: {exc}")
    print(f"Key works. Received {len(sample)} hourly rows for Lahore; latest PM2.5 = {sample['pm2_5'].iloc[-1]:.1f} µg/m³")
