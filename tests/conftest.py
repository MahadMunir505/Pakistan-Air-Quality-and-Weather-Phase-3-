import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    """Small synthetic raw dataset: 3 cities x 72 hours, OpenWeather-style optional pollutants."""
    rng = np.random.default_rng(0)
    ts = pd.date_range("2026-11-01", periods=72, freq="h")
    frames = []
    for city, (lat, lon) in list(config.CITIES.items())[:3]:
        pm25 = np.clip(80 + 30 * np.sin(np.arange(72) / 5) + rng.normal(0, 5, 72), 5, None)
        frames.append(pd.DataFrame({
            "timestamp": ts, "city": city, "latitude": lat, "longitude": lon,
            "pm10": pm25 * 1.5, "pm2_5": pm25, "carbon_monoxide": 500 + pm25, "nitrogen_dioxide": 20 + pm25 * .1,
            "sulphur_dioxide": 8 + rng.random(72), "ozone": 40 + rng.random(72) * 20,
            "nitrogen_monoxide": rng.random(72) * 5, "ammonia": rng.random(72) * 3,
            "temperature": 15 + rng.normal(0, 2, 72), "humidity": 55 + rng.normal(0, 5, 72),
            "precipitation": np.zeros(72), "wind_speed": 6 + rng.random(72) * 3,
            "wind_direction": rng.uniform(0, 360, 72), "pressure": 1015 + rng.normal(0, 2, 72)}))
    return pd.concat(frames, ignore_index=True)
