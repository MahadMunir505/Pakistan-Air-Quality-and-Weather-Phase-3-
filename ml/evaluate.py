"""
EVALUATE — metrics, baselines and diagnostics for the held-out test set.

MAE   mean absolute error in µg/m³ (easy to explain: "on average the forecast is off by X µg/m³")
RMSE  like MAE but large misses count more (pollution spikes)
R²    share of the variance explained (1 = perfect, 0 = no better than always predicting the mean)
"""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict:
    return {"mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
            "r2": round(float(r2_score(y_true, y_pred)), 4)}


def residual_summary(y_true, y_pred, tolerance: float = 10.0) -> dict:
    """Plain-language residual facts. residual = actual - predicted.
    bias > 0 means the model under-predicts on average; share_within_tol = forecasts within ± `tolerance` µg/m³."""
    resid = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return {"bias": round(float(resid.mean()), 2), "share_within_tol": round(float((np.abs(resid) <= tolerance).mean() * 100), 1),
            "tolerance": tolerance, "mae_pct_of_mean": round(float(np.abs(resid).mean() / np.mean(y_true) * 100), 1)}


def target_balance(y) -> dict:
    """'Class balance' for a continuous target: summary statistics plus the share of hours in each AQI category
    (Good, Moderate, ...). A regression target has no classes, so this is how its distribution is described."""
    from etl.etl_pipeline import aqi_to_category, pm25_to_aqi          # Phase-01 AQI code
    y = pd.Series(np.asarray(y, dtype=float))
    share = aqi_to_category(pm25_to_aqi(y.clip(lower=0))).value_counts(normalize=True) * 100
    import config
    ordered = {c: round(float(share.get(c, 0.0)), 1) for c in config.AQI_CATEGORIES}
    return {"mean": round(float(y.mean()), 1), "median": round(float(y.median()), 1), "std": round(float(y.std()), 1),
            "min": round(float(y.min()), 1), "p90": round(float(y.quantile(.9)), 1), "max": round(float(y.max()), 1),
            "category_share_pct": ordered}


def persistence_baseline(X_test: pd.DataFrame, y_test) -> dict:
    """'Tomorrow will be like now': predict PM2.5 in 24 h = PM2.5 now. Hard to beat for slowly changing air."""
    return regression_metrics(y_test, X_test["pm2_5"])


def per_city_metrics(frame: pd.DataFrame) -> list[dict]:
    """`frame` needs columns city, y_true, y_pred."""
    rows = []
    for city, g in frame.groupby("city"):
        m = regression_metrics(g["y_true"], g["y_pred"])
        rows.append({"city": city, "rows": int(len(g)), **m})
    return sorted(rows, key=lambda r: r["mae"])


def importance_table(fitted_pipeline, X_test: pd.DataFrame, y_test, n_repeats: int = 5, seed: int = 42) -> list[dict]:
    """Permutation importance on the TEST set: shuffle one raw column at a time and see how much MAE gets worse.

    Because the whole pipeline is passed in, importance is reported per ORIGINAL column (city, hour, pm2_5…),
    not per one-hot column, which is much easier to read.
    """
    result = permutation_importance(fitted_pipeline, X_test, y_test, scoring="neg_mean_absolute_error",
                                    n_repeats=n_repeats, random_state=seed, n_jobs=1)
    table = pd.DataFrame({"feature": X_test.columns, "mae_increase": result.importances_mean,
                          "std": result.importances_std})
    return table.sort_values("mae_increase", ascending=False).round(4).to_dict("records")
