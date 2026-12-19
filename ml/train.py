"""
TRAIN — Phase 02: end-to-end scikit-learn pipeline with cross-validated hyper-parameter search.

    1. LOAD      reload the cleaned CSV written by the Phase-01 ETL and build features + the 24-hour-ahead target
    2. SPLIT     chronological hold-out: the LAST 20 % of the time line is the test set, never used for tuning.
                 A 24-hour gap is removed between train and test because a training row's target lies 24 h ahead.
    3. SEARCH    GridSearchCV (or RandomizedSearchCV) over Pipeline(preprocess -> model) with TimeSeriesSplit,
                 comparing Ridge, RandomForest and HistGradientBoosting. Best candidate = lowest mean CV MAE.
    4. EVALUATE  the winning pipeline (already refit on the whole training period) is scored ONCE on the test set,
                 next to two baselines: "always the training mean" and "same as now" (persistence)
    5. SAVE      models/best_model.joblib, reports/ml_report.json, reports/cv_results.csv, test_predictions.csv

Usage
    python ml/train.py                       # full grid search (about 80 pipeline fits)
    python ml/train.py --fast                # tiny grid, a few seconds
    python ml/train.py --search random --n-iter 10
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ml import evaluate as ev  # noqa: E402
from ml import features as ft  # noqa: E402
from ml import pipeline as pl  # noqa: E402

SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
REFIT = "mae"      # the metric that picks the winner (and is reported as "best CV score")


# =========================================================================== split
def time_split(ml: pd.DataFrame, test_fraction: float = config.TEST_FRACTION,
               horizon: int = config.HORIZON_HOURS) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Chronological split with a `horizon`-hour gap. Returns (train, test, info).

    A random split would put hour 14:00 in train and 15:00 in test, so the model could 'look into the future'.
    Here every test row is later than every training row, and no training target falls inside the test period.
    """
    times = np.sort(ml["timestamp"].unique())
    cutoff = pd.Timestamp(times[int(len(times) * (1 - test_fraction))])
    gap_start = cutoff - pd.Timedelta(hours=horizon)
    train = ml[ml["timestamp"] < gap_start]
    gap = ml[(ml["timestamp"] >= gap_start) & (ml["timestamp"] < cutoff)]
    test = ml[ml["timestamp"] >= cutoff]
    if train.empty or test.empty:
        raise ValueError("Not enough data for a train/test split. Run the ETL with more days (--past-days).")
    info = {"split_type": "chronological hold-out", "test_fraction": test_fraction,
            "rows_train": int(len(train)), "rows_test": int(len(test)), "rows_gap_dropped": int(len(gap)),
            "train_start": str(train["timestamp"].min()), "train_end": str(train["timestamp"].max()),
            "test_start": str(test["timestamp"].min()), "test_end": str(test["timestamp"].max()),
            "gap_hours": horizon}
    return train, test, info


def make_cv(train: pd.DataFrame, n_splits: int = config.CV_SPLITS, horizon: int = config.HORIZON_HOURS) -> TimeSeriesSplit:
    """Expanding-window CV: each fold trains on the past and validates on the next block of time.
    `gap` (in rows) = 24 h x number of cities, so a fold's training targets never reach into its validation block."""
    return TimeSeriesSplit(n_splits=n_splits, gap=horizon * train["city"].nunique())


def describe_folds(cv: TimeSeriesSplit, train: pd.DataFrame) -> list[dict]:
    rows = []
    for i, (tr, va) in enumerate(cv.split(train), start=1):
        rows.append({"fold": i, "train_rows": int(len(tr)), "validation_rows": int(len(va)),
                     "train_period": f"{train['timestamp'].iloc[tr[0]]:%d %b %H:%M} → {train['timestamp'].iloc[tr[-1]]:%d %b %H:%M}",
                     "validation_period": f"{train['timestamp'].iloc[va[0]]:%d %b %H:%M} → {train['timestamp'].iloc[va[-1]]:%d %b %H:%M}"})
    return rows


# =========================================================================== search
def make_search(pipe, grid, cv, search: str = "grid", n_iter: int = 10, n_jobs: int = -1):
    common = dict(scoring=SCORING, refit=REFIT, cv=cv, n_jobs=n_jobs, return_train_score=True)
    if search == "grid":
        return GridSearchCV(pipe, grid, **common)
    if search == "random":
        return RandomizedSearchCV(pipe, grid, n_iter=min(n_iter, pl.count_candidates(grid)),
                                  random_state=config.RANDOM_STATE, **common)
    raise ValueError("search must be 'grid' or 'random'")


def tidy_cv_results(search) -> pd.DataFrame:
    """One readable row per candidate, best first."""
    r = pd.DataFrame(search.cv_results_)
    out = pd.DataFrame({
        "rank": r["rank_test_mae"],
        "model": r["param_model"].map(pl.model_name),
        "params": r["params"].map(lambda p: ", ".join(f"{k}={v}" for k, v in p.items() if k != "model")),   # e.g. model__alpha=10.0
        "mean_cv_mae": -r["mean_test_mae"], "std_cv_mae": r["std_test_mae"],
        "mean_cv_rmse": -r["mean_test_rmse"], "mean_cv_r2": r["mean_test_r2"],
        "mean_train_mae": -r["mean_train_mae"], "mean_fit_seconds": r["mean_fit_time"],
    })
    return out.sort_values("rank").reset_index(drop=True).round(4)


# =========================================================================== core
def fit_and_evaluate(ml: pd.DataFrame, rows_in_clean_csv: int | None = None, search: str = "grid", n_iter: int = 10,
                     fast: bool = False, test_fraction: float = config.TEST_FRACTION,
                     cv_splits: int = config.CV_SPLITS, n_jobs: int = -1):
    """Split -> search -> evaluate on the test set. Returns (report, fitted_pipeline, cv_results_df, test_predictions_df)."""
    t0 = time.time()
    groups = ft.feature_columns(ml)
    feature_cols = ft.all_feature_names(ml)

    train, test, split_info = time_split(ml, test_fraction)
    X_train, y_train = train[feature_cols], train[config.TARGET]
    X_test, y_test = test[feature_cols], test[config.TARGET]
    print(f"[SPLIT] train {len(train):,} rows ({split_info['train_start'][:16]} → {split_info['train_end'][:16]}) | "
          f"test {len(test):,} rows ({split_info['test_start'][:16]} → {split_info['test_end'][:16]}) | "
          f"{split_info['rows_gap_dropped']:,} gap rows dropped")

    grid = pl.param_grid(fast)
    cv = make_cv(train, cv_splits)
    gs = make_search(pl.build_pipeline(groups), grid, cv, search, n_iter, n_jobs)
    n_cand = pl.count_candidates(grid) if search == "grid" else min(n_iter, pl.count_candidates(grid))
    print(f"[SEARCH] {search} search: {n_cand} candidates x {cv_splits} folds = {n_cand * cv_splits} fits (TimeSeriesSplit)")
    t_search = time.time()
    gs.fit(X_train, y_train)
    search_seconds = time.time() - t_search

    cv_df = tidy_cv_results(gs)
    best = gs.best_estimator_                                   # refit on ALL training rows (refit=True)
    best_row = cv_df.iloc[0]
    per_model = (cv_df.sort_values("rank").groupby("model", sort=False).head(1)
                 [["model", "params", "mean_cv_mae", "std_cv_mae", "mean_cv_rmse", "mean_cv_r2"]]
                 .to_dict("records"))
    print(f"[SEARCH] best: {best_row['model']} ({best_row['params'] or 'default settings'})  CV MAE {best_row['mean_cv_mae']:.2f} ± {best_row['std_cv_mae']:.2f}")

    # ---- the ONE look at the test set
    y_pred = best.predict(X_test)
    test_metrics = ev.regression_metrics(y_test, y_pred)
    mean_model = pl.baseline_pipeline(groups).fit(X_train, y_train)
    baselines = {"Training mean": ev.regression_metrics(y_test, mean_model.predict(X_test)),
                 "Persistence (PM2.5 now)": ev.persistence_baseline(X_test, y_test)}
    print(f"[TEST] MAE {test_metrics['mae']:.2f}  RMSE {test_metrics['rmse']:.2f}  R² {test_metrics['r2']:.3f}   "
          f"(persistence MAE {baselines['Persistence (PM2.5 now)']['mae']:.2f})")

    preds = pd.DataFrame({"timestamp": test["timestamp"].to_numpy(), "city": test["city"].to_numpy(),
                          "pm2_5_now": test["pm2_5"].to_numpy(), "y_true": y_test.to_numpy(), "y_pred": y_pred})
    preds["residual"] = preds["y_true"] - preds["y_pred"]
    importance = ev.importance_table(best, X_test, y_test)

    persist_mae = baselines["Persistence (PM2.5 now)"]["mae"]
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "task": {"type": "regression", "target": config.TARGET, "horizon_hours": config.HORIZON_HOURS,
                 "description": f"Predict PM2.5 (µg/m³) {config.HORIZON_HOURS} hours ahead for a city, from current "
                                f"pollutants, weather, PM2.5 lags and the hour of day."},
        "data": {"rows_in_cleaned_csv": rows_in_clean_csv, "rows_ml_table": int(len(ml)),
                 "rows_without_target_dropped": (rows_in_clean_csv - len(ml)) if rows_in_clean_csv else None,
                 "cities": sorted(ml["city"].unique().tolist()), **split_info,
                 "target_balance": {"all": ev.target_balance(ml[config.TARGET]), "train": ev.target_balance(y_train),
                                    "test": ev.target_balance(y_test)}},
        "seed": {"random_state": config.RANDOM_STATE,
                 "used_by": "RandomForestRegressor, HistGradientBoostingRegressor, RandomizedSearchCV, permutation importance. "
                            "Ridge and the chronological split are deterministic."},
        "features": {**groups, "n_input_columns": len(feature_cols),
                     "n_after_preprocessing": int(len(best.named_steps["preprocess"].get_feature_names_out())),
                     "excluded": "aqi (it is computed from PM2.5), date/year/month (not predictive in a 3-month window)"},
        "search": {"type": "GridSearchCV" if search == "grid" else "RandomizedSearchCV",
                   "cv": {"splitter": "TimeSeriesSplit", "n_splits": cv_splits, "gap_rows": cv.gap,
                          "folds": describe_folds(cv, train)},
                   "scoring": SCORING, "refit_on": REFIT, "n_candidates": int(len(cv_df)),
                   "n_fits": int(len(cv_df) * cv_splits), "n_fits_with_refit": int(len(cv_df) * cv_splits + 1), "grid": pl.describe_grid(grid),
                   "best_model": best_row["model"], "best_params": best_row["params"],
                   "best_cv_mae": float(best_row["mean_cv_mae"]), "best_cv_mae_std": float(best_row["std_cv_mae"]),
                   "best_cv_rmse": float(best_row["mean_cv_rmse"]), "best_cv_r2": float(best_row["mean_cv_r2"]),
                   "best_train_mae": float(best_row["mean_train_mae"]),
                   "search_seconds": round(search_seconds, 1), "per_model": per_model},
        "test": {**test_metrics, "rows": int(len(test)), **ev.residual_summary(y_test, y_pred)},
        "baselines": baselines,
        "improvement_vs_persistence_pct": round(100 * (persist_mae - test_metrics["mae"]) / persist_mae, 1),
        "per_city": ev.per_city_metrics(preds),
        "importance": importance,
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "total_seconds": round(time.time() - t0, 1),
    }
    return report, best, cv_df, preds


def save_artifacts(report: dict, model, cv_df: pd.DataFrame, preds: pd.DataFrame) -> None:
    """Write the fitted pipeline and all reports (every file is overwritten, so a rerun never duplicates anything)."""
    for p in (config.MODEL_PATH, config.ML_REPORT_PATH, config.CV_RESULTS_PATH, config.TEST_PREDICTIONS_PATH):
        p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    config.ML_REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    cv_df.to_csv(config.CV_RESULTS_PATH, index=False)
    preds.to_csv(config.TEST_PREDICTIONS_PATH, index=False)
    rel = lambda p: p.relative_to(config.BASE_DIR) if p.is_relative_to(config.BASE_DIR) else p  # noqa: E731
    print(f"[SAVE] {rel(config.MODEL_PATH)} · {rel(config.ML_REPORT_PATH)} · {rel(config.CV_RESULTS_PATH)} · "
          f"{rel(config.TEST_PREDICTIONS_PATH)}")


def run(path: Path = config.PROCESSED_PATH, save: bool = True, **kwargs) -> dict:
    """Phase-01 cleaned CSV -> features -> search -> evaluate -> save. Returns the report dict."""
    ml, rows_in = ft.load_ml_dataset(path)
    print(f"[LOAD] {rows_in:,} cleaned rows from Phase 01 -> {len(ml):,} rows with a known {config.HORIZON_HOURS}-hour-ahead target")
    report, model, cv_df, preds = fit_and_evaluate(ml, rows_in, **kwargs)
    if save:
        save_artifacts(report, model, cv_df, preds)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 02: train and evaluate the scikit-learn pipeline")
    ap.add_argument("--search", choices=["grid", "random"], default="grid")
    ap.add_argument("--n-iter", type=int, default=10, help="candidates for --search random")
    ap.add_argument("--fast", action="store_true", help="tiny grid (demo / smoke test)")
    ap.add_argument("--test-fraction", type=float, default=config.TEST_FRACTION)
    ap.add_argument("--cv-splits", type=int, default=config.CV_SPLITS)
    args = ap.parse_args()
    try:
        run(search=args.search, n_iter=args.n_iter, fast=args.fast, test_fraction=args.test_fraction,
            cv_splits=args.cv_splits)
    except FileNotFoundError as exc:
        sys.exit(f"ERROR: {exc}")
