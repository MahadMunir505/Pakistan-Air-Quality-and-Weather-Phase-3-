"""
PREDICT — use the saved pipeline to forecast PM2.5 24 hours ahead.

The saved file is the WHOLE pipeline (preprocessing + model), so raw feature columns go in and a PM2.5 value
comes out: no scaler or encoder has to be re-created by hand.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from etl.etl_pipeline import aqi_to_category, pm25_to_aqi  # noqa: E402  (reuse the Phase-01 AQI code)
from ml import features as ft  # noqa: E402


def load_model(path: Path | None = None):
    path = path or config.MODEL_PATH                       # looked up at call time, not at import time
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Train first: python ml/train.py")
    _warn_if_version_differs()
    return joblib.load(path)


def _warn_if_version_differs() -> None:
    """A joblib file is only guaranteed to load with the scikit-learn version that saved it (that is what requirements.txt pins)."""
    try:
        import json
        import warnings

        import sklearn
        saved = json.loads(config.ML_REPORT_PATH.read_text(encoding="utf-8"))["versions"]["scikit-learn"]
        if saved != sklearn.__version__:
            warnings.warn(f"model was trained with scikit-learn {saved} but {sklearn.__version__} is installed; "
                          f"retrain (python ml/train.py) or install the versions in requirements-lock.txt", stacklevel=3)
    except (OSError, KeyError, ValueError):
        pass


def latest_rows(clean: pd.DataFrame) -> pd.DataFrame:
    """The most recent hour of every city, with its lag features (the target is unknown for these rows)."""
    frame = ft.build_feature_frame(clean)
    return frame.sort_values("timestamp").groupby("city").tail(1).sort_values("city").reset_index(drop=True)


def _with_aqi(out: pd.DataFrame, col: str, prefix: str) -> pd.DataFrame:
    out[f"{prefix}_aqi"] = pm25_to_aqi(out[col].clip(lower=0))
    out[f"{prefix}_category"] = aqi_to_category(out[f"{prefix}_aqi"])
    return out


def forecast_latest(model, clean: pd.DataFrame) -> pd.DataFrame:
    """24-hour-ahead PM2.5 forecast for every city, starting from its latest reading."""
    rows = latest_rows(clean)
    pred = model.predict(rows[ft.all_feature_names(rows)])
    out = pd.DataFrame({"city": rows["city"], "as_of": rows["timestamp"],
                        "forecast_for": rows["timestamp"] + pd.Timedelta(hours=config.HORIZON_HOURS),
                        "pm2_5_now": rows["pm2_5"], "pm2_5_forecast": pred})
    out = _with_aqi(out, "pm2_5_now", "now")
    out = _with_aqi(out, "pm2_5_forecast", "forecast")
    return out.sort_values("pm2_5_forecast", ascending=False).reset_index(drop=True).round({"pm2_5_forecast": 1, "pm2_5_now": 1})


def what_if(model, row: pd.Series, overrides: dict) -> float:
    """Forecast for one city's latest row after changing some inputs (e.g. wind_speed, temperature).
    Lag features stay as observed, so this shows how the forecast reacts to the changed inputs only."""
    r = row.copy()
    for k, v in overrides.items():
        r[k] = v
    X = pd.DataFrame([r])[ft.all_feature_names(pd.DataFrame([r]))]
    return float(model.predict(X)[0])
