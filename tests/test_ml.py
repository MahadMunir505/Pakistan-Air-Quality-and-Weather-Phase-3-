"""Phase-02 tests (run with: pytest -q). No internet, API key or pre-built data needed."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

import config
from etl import etl_pipeline as etl
from ml import features as ft
from ml import pipeline as pl
from ml import predict, train


@pytest.fixture(scope="module")
def clean() -> pd.DataFrame:
    """Cleaned data made by the real Phase-01 transform: 3 cities x 20 days of hourly readings."""
    rng = np.random.default_rng(0)
    ts = pd.date_range("2026-11-01", periods=20 * 24, freq="h")
    frames = []
    for city, (lat, lon) in list(config.CITIES.items())[:3]:
        pm25 = np.clip(80 + 30 * np.sin(np.arange(len(ts)) / 9) + rng.normal(0, 5, len(ts)), 5, None)
        frames.append(pd.DataFrame({
            "timestamp": ts, "city": city, "latitude": lat, "longitude": lon, "pm10": pm25 * 1.5, "pm2_5": pm25,
            "carbon_monoxide": 500 + pm25, "nitrogen_dioxide": 20 + pm25 * .1, "sulphur_dioxide": 8 + rng.random(len(ts)),
            "ozone": 40 + rng.random(len(ts)) * 20, "temperature": 15 + rng.normal(0, 2, len(ts)),
            "humidity": 55 + rng.normal(0, 5, len(ts)), "precipitation": 0.0, "wind_speed": 6 + rng.random(len(ts)) * 3,
            "wind_direction": rng.uniform(0, 360, len(ts)), "pressure": 1015 + rng.normal(0, 2, len(ts))}))
    cleaned, _, _ = etl.transform(pd.concat(frames, ignore_index=True))
    return cleaned


@pytest.fixture(scope="module")
def ml(clean) -> pd.DataFrame:
    return ft.build_ml_dataset(clean)


# ------------------------------------------------------------------ features
def test_target_is_pm25_24_hours_later(clean, ml):
    row = ml.iloc[100]
    later = clean[(clean["city"] == row["city"]) & (clean["timestamp"] == row["timestamp"] + pd.Timedelta(hours=24))]
    assert row[config.TARGET] == pytest.approx(later["pm2_5"].iloc[0])


def test_lags_look_only_at_the_past(clean, ml):
    row = ml.iloc[500]
    for h in config.LAG_HOURS:
        past = clean[(clean["city"] == row["city"]) & (clean["timestamp"] == row["timestamp"] - pd.Timedelta(hours=h))]
        assert row[f"pm2_5_lag_{h}h"] == pytest.approx(past["pm2_5"].iloc[0])


def test_missing_hour_gives_nan_not_a_shifted_value(clean):
    holed = clean.drop(clean[(clean["city"] == "Lahore")].index[50])         # remove one hour of one city
    frame = ft.build_feature_frame(holed)
    lahore = frame[frame["city"] == "Lahore"].set_index("timestamp")
    missing_ts = clean[clean["city"] == "Lahore"]["timestamp"].iloc[50]
    assert np.isnan(lahore.loc[missing_ts + pd.Timedelta(hours=1), "pm2_5_lag_1h"])


def test_last_24_hours_have_no_target_and_are_dropped(clean, ml):
    assert len(ml) == len(clean) - 24 * clean["city"].nunique()
    assert ml[config.TARGET].notna().all()


def test_aqi_is_not_a_model_input(ml):
    assert "aqi" not in ft.all_feature_names(ml) and config.TARGET not in ft.all_feature_names(ml)


def test_cyclical_encoder_wraps_around():
    enc = ft.CyclicalEncoder().fit(None)
    out = enc.transform(pd.DataFrame({"hour": [0, 6, 24], "wind_direction": [0, 90, 360]}))
    assert out[0] == pytest.approx(out[2])                         # hour 0 == hour 24
    assert out[1, 0] == pytest.approx(1.0)                         # sin(6/24 * 2pi) = 1
    assert list(enc.get_feature_names_out()) == ["hour_sin", "hour_cos", "wind_direction_sin", "wind_direction_cos"]


# ------------------------------------------------------------------ split (no leakage)
def test_time_split_is_chronological_with_a_gap(ml):
    tr, te, info = train.time_split(ml)
    assert tr["timestamp"].max() + pd.Timedelta(hours=config.HORIZON_HOURS) <= te["timestamp"].min()
    assert len(tr) + len(te) + info["rows_gap_dropped"] == len(ml)
    assert abs(len(te) / len(ml) - config.TEST_FRACTION) < 0.05


def test_cv_folds_validate_strictly_after_they_train(ml):
    tr, _, _ = train.time_split(ml)
    cv = train.make_cv(tr, 3)
    for a, b in cv.split(tr):
        assert tr["timestamp"].iloc[a].max() < tr["timestamp"].iloc[b].min()


# ------------------------------------------------------------------ pipeline
def test_pipeline_has_preprocessing_and_model_in_one_object(ml):
    pipe = pl.build_pipeline(ft.feature_columns(ml))
    assert isinstance(pipe, Pipeline) and [n for n, _ in pipe.steps] == ["preprocess", "model"]


def test_scaler_is_learned_from_training_rows_only(ml):
    tr, te, _ = train.time_split(ml)
    cols = ft.all_feature_names(ml)
    pipe = pl.build_pipeline(ft.feature_columns(ml)).fit(tr[cols], tr[config.TARGET])
    scaler = pipe.named_steps["preprocess"].named_transformers_["num"].named_steps["scale"]
    idx = ft.feature_columns(ml)["numeric"].index("temperature")
    assert scaler.mean_[idx] == pytest.approx(tr["temperature"].mean())
    assert scaler.mean_[idx] != pytest.approx(ml["temperature"].mean())


def test_unseen_city_does_not_crash(ml):
    cols = ft.all_feature_names(ml)
    pipe = pl.build_pipeline(ft.feature_columns(ml)).fit(ml[cols], ml[config.TARGET])
    X = ml[cols].head(3).copy()
    X["city"] = "Atlantis"
    assert np.isfinite(pipe.predict(X)).all()


def test_grid_counts():
    assert pl.count_candidates(pl.param_grid(fast=True)) == 4
    assert pl.count_candidates(pl.param_grid()) == 16


# ------------------------------------------------------------------ end to end
@pytest.fixture(scope="module")
def result(ml):
    return train.fit_and_evaluate(ml, rows_in_clean_csv=len(ml) + 72, fast=True, cv_splits=3, n_jobs=1)


def test_fit_and_evaluate_report(result):
    report, model, cv_df, preds = result
    assert report["search"]["n_fits"] == 4 * 3 and report["search"]["best_cv_mae"] == cv_df["mean_cv_mae"].min()
    assert report["test"]["mae"] > 0 and np.isfinite(report["test"]["r2"])
    assert set(report["baselines"]) == {"Training mean", "Persistence (PM2.5 now)"}
    assert len(preds) == report["test"]["rows"] and report["data"]["rows_without_target_dropped"] == 72
    assert report["search"]["best_model"] in {"Ridge", "RandomForestRegressor", "HistGradientBoostingRegressor"}


def test_run_saves_files_and_rerun_overwrites(result, clean, tmp_path, monkeypatch):
    csv = tmp_path / "cleaned.csv"
    clean.to_csv(csv, index=False)
    for name, rel in {"MODEL_PATH": "m/model.joblib", "ML_REPORT_PATH": "r/ml.json", "CV_RESULTS_PATH": "r/cv.csv",
                      "TEST_PREDICTIONS_PATH": "p/pred.csv"}.items():
        monkeypatch.setattr(config, name, tmp_path / rel)
    for _ in range(2):
        train.run(csv, fast=True, cv_splits=3, n_jobs=1)
    assert json.loads(config.ML_REPORT_PATH.read_text())["task"]["horizon_hours"] == 24
    assert len(pd.read_csv(config.CV_RESULTS_PATH)) == 4                 # overwritten, not appended
    saved = predict.load_model()                                         # the model written to the temp path
    assert len(predict.forecast_latest(saved, clean)) == clean["city"].nunique()


def test_forecast_gives_one_row_per_city(result, clean):
    _, model, _, _ = result
    out = predict.forecast_latest(model, clean)
    assert len(out) == clean["city"].nunique() and out["pm2_5_forecast"].notna().all()
    assert (out["forecast_for"] - out["as_of"] == pd.Timedelta(hours=24)).all()
    assert set(out["forecast_category"]) <= set(config.AQI_CATEGORIES)


def test_what_if_changes_the_forecast(result, clean):
    _, model, _, _ = result
    row = predict.latest_rows(clean).iloc[0]
    base = predict.what_if(model, row, {})
    assert predict.what_if(model, row, {"pm2_5": row["pm2_5"] + 100, "pm2_5_mean_24h": row["pm2_5"] + 100}) != base


# ------------------------------------------------------------------ viva-rubric details
def test_search_space_uses_step_double_underscore_param_names():
    for g in pl.describe_grid(pl.param_grid()):
        assert all(k.startswith("model__") for k in g["hyper_parameters"])          # step__param, e.g. model__alpha


def test_best_params_are_reported_with_the_step_prefix(result):
    report, _, cv_df, _ = result
    assert all(p.startswith("model__") for p in cv_df["params"] if p)
    assert report["search"]["n_fits_with_refit"] == report["search"]["n_fits"] + 1


def test_target_balance_shares_sum_to_100():
    from ml import evaluate as ev
    out = ev.target_balance(pd.Series([5.0, 20.0, 40.0, 80.0, 150.0, 300.0]))
    assert abs(sum(out["category_share_pct"].values()) - 100) < 0.5
    assert set(out["category_share_pct"]) == set(config.AQI_CATEGORIES)


def test_residual_summary_known_values():
    from ml import evaluate as ev
    out = ev.residual_summary([100, 100, 100, 100], [90, 110, 105, 70], tolerance=10)
    assert out["bias"] == pytest.approx(6.25) and out["share_within_tol"] == 75.0 and out["mae_pct_of_mean"] == pytest.approx(13.75, abs=0.1)


def test_report_has_balance_seed_and_residual_facts(result):
    report = result[0]
    assert set(report["data"]["target_balance"]) == {"all", "train", "test"}
    assert report["seed"]["random_state"] == config.RANDOM_STATE
    assert {"bias", "share_within_tol", "mae_pct_of_mean"} <= set(report["test"])


def test_warns_when_scikit_learn_version_differs(tmp_path, monkeypatch):
    rep = tmp_path / "ml.json"
    rep.write_text(json.dumps({"versions": {"scikit-learn": "0.0.1"}}))
    monkeypatch.setattr(config, "ML_REPORT_PATH", rep)
    with pytest.warns(UserWarning, match="scikit-learn"):
        predict._warn_if_version_differs()
