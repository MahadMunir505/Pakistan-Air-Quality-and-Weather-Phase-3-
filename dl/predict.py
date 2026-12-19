"""
PREDICT — load the model that was LOGGED TO MLFLOW and forecast PM2.5 24 hours ahead.

    model = mlflow.pytorch.load_model("runs:/<run_id>/model")      # what the viva asks for
    model.predict_pm25(x_num, x_cyc, city)                         # RAW feature tensors in, µg/m³ out

The standardisation statistics and the angle encoding live inside the model, so no separate scaler is needed.
"""
import json
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from dl import tracking as tr  # noqa: E402
from etl.etl_pipeline import aqi_to_category, pm25_to_aqi  # noqa: E402
from ml import features as ft  # noqa: E402
from ml import predict as ml_predict  # noqa: E402


def best_run_id() -> str:
    """Run id of the final model: from the last report, otherwise the newest run tagged stage=final."""
    try:
        return json.loads(config.DL_REPORT_PATH.read_text(encoding="utf-8"))["mlflow"]["run_ids"]["final"]
    except (OSError, KeyError, ValueError):
        runs = tr.runs_table()
        final = runs[runs["tags.stage"] == "final"] if "tags.stage" in runs else runs.iloc[0:0]
        if final.empty:
            raise FileNotFoundError("No trained PyTorch model found. Train first: python dl/run.py")
        return final.iloc[0]["run_id"]


def load_logged_model(run_id: str | None = None):
    """Download the logged model from the MLflow artifact store and rebuild it in memory (eval mode)."""
    tr.setup_mlflow()
    run_id = run_id or best_run_id()
    model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")
    return model.eval()


def to_tensors(model, rows: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Feature rows (raw, un-scaled) -> the three tensors the model expects. Missing numbers become the training mean."""
    num_cols, cyc_cols = model.columns["numeric"], model.columns["cyclical"]
    num = rows[num_cols].to_numpy(dtype=np.float32)
    mean = model.standardize.mean.cpu().numpy()
    num = np.where(np.isnan(num), mean, num)
    cyc = rows[cyc_cols].to_numpy(dtype=np.float32)
    unknown = sorted(set(rows["city"]) - set(model.city_to_idx))
    if unknown:
        raise ValueError(f"The model has never seen these cities: {', '.join(unknown)}")
    city = rows["city"].map(model.city_to_idx).to_numpy(dtype=np.int64)
    return torch.tensor(num), torch.tensor(cyc), torch.tensor(city)


def predict_rows(model, rows: pd.DataFrame) -> np.ndarray:
    """PM2.5 (µg/m³) for each feature row."""
    return model.predict_pm25(*to_tensors(model, rows)).numpy().astype(float)


def forecast_latest(model, clean: pd.DataFrame) -> pd.DataFrame:
    """24-hour-ahead PM2.5 for every city from its latest reading (same table layout as Phase 02's forecast)."""
    rows = ml_predict.latest_rows(clean)
    pred = predict_rows(model, rows)
    out = pd.DataFrame({"city": rows["city"], "as_of": rows["timestamp"],
                        "forecast_for": rows["timestamp"] + pd.Timedelta(hours=config.HORIZON_HOURS),
                        "pm2_5_now": rows["pm2_5"], "pm2_5_forecast": pred})
    out["forecast_aqi"] = pm25_to_aqi(out["pm2_5_forecast"].clip(lower=0))
    out["forecast_category"] = aqi_to_category(out["forecast_aqi"])
    return out.sort_values("pm2_5_forecast", ascending=False).reset_index(drop=True).round({"pm2_5_forecast": 1, "pm2_5_now": 1})
