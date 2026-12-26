"""Phase-03 tests (run with: pytest -q). No internet, API key or pre-built data needed.
They are skipped automatically when PyTorch, MLflow or Optuna are not installed (pip install -r requirements-dl.txt)."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mlflow")
pytest.importorskip("optuna")

import config  # noqa: E402
from dl import data as dd  # noqa: E402
from dl import model as dm  # noqa: E402
from dl import predict as dp  # noqa: E402
from dl import run as dl_run  # noqa: E402
from dl import train as dt  # noqa: E402
from etl import etl_pipeline as etl  # noqa: E402
from ml import features as ft  # noqa: E402

HP = {"lr": 3e-3, "weight_decay": 1e-4, "dropout": 0.2, "n_layers": 2, "hidden_size": 32, "batch_size": 64, "city_emb_dim": 4}


@pytest.fixture(scope="module")
def clean() -> pd.DataFrame:
    """Cleaned data made by the real Phase-01 transform: 3 cities x 30 days of hourly readings."""
    rng = np.random.default_rng(0)
    ts = pd.date_range("2026-11-01", periods=30 * 24, freq="h")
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
def prepared(clean):
    ml = ft.build_ml_dataset(clean)
    splits, info = dd.make_splits(ml)
    groups = dd.feature_groups(ml)
    c2i = dd.city_index(ml)
    return ml, splits, info, groups, c2i, dd.fit_statistics(splits["train"], groups)


def make_model(prepared, hp=HP):
    ml, splits, info, groups, c2i, stats = prepared
    m = dm.build_model(hp, len(groups["numeric"]), len(c2i), stats, tuple(groups["cyclical"]), dd.base_index(groups))
    m.city_to_idx, m.columns = dict(c2i), {"numeric": groups["numeric"], "cyclical": groups["cyclical"]}
    return m


# ------------------------------------------------------------------ data
def test_splits_are_chronological_and_test_matches_phase2(prepared):
    ml, splits, info, *_ = prepared
    tr, va, te = splits["train"], splits["val"], splits["test"]
    assert tr["timestamp"].max() < va["timestamp"].min() <= va["timestamp"].max() < te["timestamp"].min()
    assert va["timestamp"].min() - tr["timestamp"].max() >= pd.Timedelta(hours=config.HORIZON_HOURS)     # gap
    from ml import train as ml_train
    _, p2_test, _ = ml_train.time_split(ml)
    assert te["timestamp"].min() == p2_test["timestamp"].min()                                           # same test hours as Phase 02


def test_statistics_come_from_training_rows_only(prepared):
    _, splits, _, groups, _, stats = prepared
    expected = splits["train"][groups["numeric"]].to_numpy(dtype=float).mean(axis=0)
    assert np.allclose(stats["x_mean"], expected, rtol=1e-4)
    change = splits["train"][config.TARGET] - splits["train"]["pm2_5"]            # the network predicts the 24 h CHANGE
    assert stats["y_mean"] == pytest.approx(change.mean())


def test_prediction_is_pm25_now_plus_the_predicted_change(prepared):
    _, splits, _, groups, c2i, _ = prepared
    model = make_model(prepared)
    batch = next(iter(dd.make_loaders(splits, groups, c2i, 16)["val"]))
    x_num, x_cyc, city, y = batch
    with torch.no_grad():
        for p in model.head.parameters():
            p.zero_()                                                       # network says "no change"
        model.y_mean.zero_()
        out = model.predict_pm25(x_num, x_cyc, city)
    assert torch.allclose(out, x_num[:, model.base_index].clamp_min(0))      # persistence is built in
    back = model.to_pm25(model.standardize_target(y, x_num), x_num)          # the two conversions are inverses
    assert torch.allclose(back, y.clamp_min(0), atol=1e-3)


def test_dataset_and_dataloader_shapes(prepared):
    _, splits, _, groups, c2i, _ = prepared
    loaders = dd.make_loaders(splits, groups, c2i, batch_size=32)
    x_num, x_cyc, city, y = next(iter(loaders["train"]))
    assert x_num.shape == (32, len(groups["numeric"])) and x_cyc.shape == (32, 2) and city.shape == (32,) and y.shape == (32,)
    assert x_num.dtype == torch.float32 and city.dtype == torch.int64
    assert len(loaders["train"].dataset) == len(splits["train"])


# ------------------------------------------------------------------ model
def test_forward_shape_and_shape_trace(prepared):
    _, splits, _, groups, c2i, _ = prepared
    model = make_model(prepared)
    batch = next(iter(dd.make_loaders(splits, groups, c2i, 16)["val"]))
    out = model(*batch[:3])
    assert out.shape == (batch[0].shape[0],)
    trace = {r["step"]: r["shape"] for r in dm.trace_shapes(model, batch)}
    n = batch[0].shape[0]
    assert trace["cyclic"] == (n, 4) and trace["city_emb"] == (n, 4)
    assert trace["concat"] == (n, len(groups["numeric"]) + 4 + 4) and trace["head"] == (n, 1) and trace["output"] == (n,)


def test_eval_mode_switches_dropout_off(prepared):
    _, splits, _, groups, c2i, _ = prepared
    model = make_model(prepared, {**HP, "dropout": 0.5})
    batch = next(iter(dd.make_loaders(splits, groups, c2i, 64)["val"]))[:3]
    model.train()
    assert not torch.allclose(model(*batch), model(*batch))          # dropout: two passes differ
    model.eval()
    assert torch.allclose(model(*batch), model(*batch))              # deterministic


def test_no_grad_builds_no_graph(prepared):
    _, splits, _, groups, c2i, _ = prepared
    model = make_model(prepared)
    batch = next(iter(dd.make_loaders(splits, groups, c2i, 16)["val"]))[:3]
    assert model(*batch).requires_grad
    with torch.no_grad():
        assert not model(*batch).requires_grad


# ------------------------------------------------------------------ training
def test_loss_functions():
    big = torch.tensor([10.0]), torch.tensor([0.0])
    assert dt.make_loss("mse")(*big) > dt.make_loss("huber")(*big) > 0          # huber grows linearly, mse quadratically
    assert dt.make_loss("huber")(torch.tensor([0.1]), torch.tensor([0.0])) == pytest.approx(0.005, abs=1e-6)   # quadratic zone
    with pytest.raises(ValueError):
        dt.make_loss("cross_entropy")


def test_zero_grad_matters():
    w = torch.nn.Linear(1, 1)
    opt = torch.optim.SGD(w.parameters(), lr=0.1)
    x, y = torch.ones(4, 1), torch.zeros(4, 1)
    for _ in range(2):
        torch.nn.functional.mse_loss(w(x), y).backward()                       # no zero_grad: gradients pile up
    accumulated = w.weight.grad.clone()
    opt.zero_grad()
    torch.nn.functional.mse_loss(w(x), y).backward()
    assert torch.allclose(accumulated, 2 * w.weight.grad)


def test_training_reduces_loss_and_early_stopping_restores_best(prepared):
    _, splits, _, groups, c2i, _ = prepared
    dt.set_seed(1)
    model = make_model(prepared)
    loaders = dd.make_loaders(splits, groups, c2i, 64)
    h = dt.fit(model, loaders, HP, max_epochs=30, patience=3)
    assert h["train_loss"][-1] < h["train_loss"][0]
    assert h["epochs_run"] <= 30 and 1 <= h["best_epoch"] <= h["epochs_run"]
    after = dt.evaluate(model, loaders["val"], dt.make_loss(), "cpu")
    assert after["loss"] == pytest.approx(h["best_val_loss"], rel=1e-4)       # the best weights are back in the model


def test_training_is_reproducible_with_a_seed(prepared):
    _, splits, _, groups, c2i, _ = prepared
    results = []
    for _ in range(2):
        dt.set_seed(7)
        m = make_model(prepared)
        results.append(dt.fit(m, dd.make_loaders(splits, groups, c2i, 64), HP, max_epochs=3, patience=None)["val_loss"])
    assert results[0] == results[1]


def test_overfitting_summary():
    rising = {"train_loss": [1.0, .6, .4, .3, .2], "val_loss": [.9, .7, .8, .9, 1.0]}
    s = dt.overfitting_summary(rising)
    assert s["best_epoch"] == 2 and s["overfits"] and s["val_rise_after_best_pct"] > 40
    healthy = {"train_loss": [1.0, .8, .6], "val_loss": [1.0, .8, .7]}
    assert not dt.overfitting_summary(healthy)["overfits"]


# ------------------------------------------------------------------ end to end with MLflow
@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Send every output (MLflow store, reports, CSVs) to a temporary folder."""
    monkeypatch.setattr(config, "MLFLOW_DB", tmp_path / "mlflow.db")
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(config, "MLFLOW_ARTIFACT_DIR", tmp_path / "mlartifacts")
    monkeypatch.setattr(config, "DL_REPORT_PATH", tmp_path / "dl_report.json")
    monkeypatch.setattr(config, "DL_TRIALS_PATH", tmp_path / "dl_trials.csv")
    monkeypatch.setattr(config, "DL_TEST_PREDICTIONS_PATH", tmp_path / "dl_preds.csv")
    monkeypatch.setattr(config, "ML_REPORT_PATH", tmp_path / "no_ml_report.json")
    return tmp_path


def test_full_run_logs_everything_to_mlflow_and_the_model_reloads(clean, isolated):
    import mlflow
    csv = isolated / "clean.csv"
    clean.to_csv(csv, index=False)
    report = dl_run.run_all(n_trials=3, max_epochs=6, patience=2, path=csv, log=lambda s: None)

    assert report["tuning"]["n_trials"] == 3 and report["final"]["test"]["rows"] > 0
    runs = mlflow.search_runs(experiment_names=[config.MLFLOW_EXPERIMENT], output_format="pandas")
    names = set(runs["tags.mlflow.runName"])
    assert {"baseline-overfit", "tuning", "final-best", "trial-00", "trial-02"} <= names
    final = runs[runs["tags.mlflow.runName"] == "final-best"].iloc[0]
    assert float(final["metrics.test_mae"]) == pytest.approx(report["final"]["test"]["mae"])
    assert {"params.lr", "params.dropout", "params.seed", "metrics.best_val_mae"} <= set(runs.columns)
    trial = runs[runs["tags.mlflow.runName"] == "trial-00"].iloc[0]
    assert trial["tags.mlflow.parentRunId"] == runs[runs["tags.mlflow.runName"] == "tuning"].iloc[0]["run_id"]   # nested run

    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(final["run_id"])}
    assert {"loss_curves.png", "history.json", "test_predictions.csv", "shape_trace.txt"} <= artifacts

    # every run (baseline, tuning, each trial, final) has parameters, metrics AND a logged model
    logged = mlflow.search_logged_models(experiment_ids=[final["experiment_id"]], output_format="list")
    with_model = {m.source_run_id for m in logged}
    for run_id in runs["run_id"]:
        data = mlflow.get_run(run_id).data
        assert data.params and data.metrics and run_id in with_model

    model = dp.load_logged_model(final["run_id"])                    # reload FROM MLflow
    fc = dp.forecast_latest(model, clean)
    assert len(fc) == 3 and (fc["pm2_5_forecast"] >= 0).all()
    assert config.DL_REPORT_PATH.exists() and config.DL_TRIALS_PATH.exists()


def test_validation_runs_in_eval_mode_without_gradients(prepared):
    _, splits, _, groups, c2i, _ = prepared
    model = make_model(prepared)
    loader = dd.make_loaders(splits, groups, c2i, 64)["val"]
    seen = []
    model.register_forward_hook(lambda m, i, o: seen.append((m.training, o.requires_grad)))
    model.train()
    dt.evaluate(model, loader, dt.make_loss(), "cpu")
    assert seen and all(state == (False, False) for state in seen)
