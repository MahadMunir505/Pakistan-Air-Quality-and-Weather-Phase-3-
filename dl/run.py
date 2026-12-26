"""
RUN — Phase 03 end to end: PyTorch model + Optuna tuning + MLflow tracking.

    1. LOAD      Phase-01 cleaned CSV -> Phase-02 feature table -> chronological train / validation / test splits
                 (the test set is the same as in Phase 02)
    2. BASELINE  a big network with NO protection (no dropout, no weight decay, no early stopping): its loss curves show
                 OVERFITTING (training loss keeps falling, validation loss turns upward). Logged as its own MLflow run.
    3. TUNE      Optuna searches 7 hyper-parameters; every trial is a nested MLflow run; score = validation MAE.
    4. FINAL     the best settings are trained once more with early stopping, then scored ONCE on the test set.
                 Parameters, metrics, loss curves, predictions and the model are logged to MLflow.
    5. REPORT    reports/dl_report.json (+ dl_trials.csv, dl_test_predictions.csv) feed the dashboard.

Usage
    python dl/run.py                    # 20 trials, up to 60 epochs per run
    python dl/run.py --fast             # 4 trials, 15 epochs (smoke test, about a minute)
    python dl/run.py --trials 30 --max-epochs 80
    python dl/run.py --skip-baseline
Browse the tracked runs:  python mlflow_ui.py
"""
import argparse
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import mlflow
import numpy as np
import optuna
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from dl import data as dd  # noqa: E402
from dl import model as dm  # noqa: E402
from dl import tracking as tr  # noqa: E402
from dl import train as dt  # noqa: E402
from dl import tune  # noqa: E402
from ml import evaluate as ev  # noqa: E402
from ml import features as ft  # noqa: E402

# Deliberately unprotected settings for the overfitting demonstration run.
BASELINE_HP = {"lr": 3e-3, "weight_decay": 0.0, "dropout": 0.0, "n_layers": 3, "hidden_size": 256, "batch_size": 128, "city_emb_dim": 8}

LOSS_REASON = ("PM2.5 is a continuous number, so this is regression (the network predicts the 24-hour change from PM2.5 now). MSE squares errors, so a few extreme pollution spikes "
               "would dominate the gradient; MAE ignores size but its gradient does not shrink near zero. Huber loss is "
               "quadratic for small errors and linear for errors above delta = %.1f standard deviations: smooth and robust. "
               "The reported metric is MAE, which Huber follows closely." % config.DL_HUBER_DELTA)


def _curves(history: dict) -> dict:
    return {k: [round(float(x), 5) for x in history[k]] for k in ("epoch", "train_loss", "val_loss", "val_mae", "lr")} | {
        k: history[k] for k in ("best_epoch", "best_val_loss", "epochs_run", "stopped_early", "seconds", "restored_best")}


def _log_run_files(history: dict, title: str, extra: dict | None = None) -> None:
    """Loss-curve plot and history JSON as artifacts of the active run."""
    import matplotlib.pyplot as plt
    fig = tr.loss_figure(history, title)
    mlflow.log_figure(fig, "loss_curves.png")
    plt.close(fig)
    mlflow.log_dict(_curves(history) | (extra or {}), "history.json")


def run_all(n_trials: int = config.DL_N_TRIALS, max_epochs: int = config.DL_MAX_EPOCHS, patience: int = config.DL_PATIENCE,
            skip_baseline: bool = False, path: Path = config.PROCESSED_PATH, save: bool = True, log=print) -> dict:
    t0 = time.time()
    dt.set_seed(config.DL_SEED)
    device = dt.get_device()

    # ------------------------------------------------------------------ 1. data
    ml, rows_in = ft.load_ml_dataset(path)
    splits, split_info = dd.make_splits(ml)
    groups = dd.feature_groups(ml)
    c2i = dd.city_index(ml)
    stats = dd.fit_statistics(splits["train"], groups)
    n_numeric = len(groups["numeric"])
    log(f"[LOAD] {rows_in:,} cleaned rows -> {len(ml):,} rows with a target | train {len(splits['train']):,} · "
        f"validation {len(splits['val']):,} · test {len(splits['test']):,} (test = same hours as Phase 02) | device: {device}")

    def make_model(hp: dict) -> dm.AirQualityNet:
        m = dm.build_model(hp, n_numeric, len(c2i), stats, tuple(groups["cyclical"]), dd.base_index(groups))
        m.city_to_idx = dict(c2i)
        m.columns = {"numeric": list(groups["numeric"]), "cyclical": list(groups["cyclical"])}
        return m

    def make_loaders(batch_size: int):
        return dd.make_loaders(splits, groups, c2i, batch_size)

    exp_id = tr.setup_mlflow()
    pipeline_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    base_tags = {"pipeline_id": pipeline_id}
    shared_params = {"seed": config.DL_SEED, "loss": config.DL_LOSS, "huber_delta": config.DL_HUBER_DELTA, "optimizer": "AdamW",
                     "horizon_hours": config.HORIZON_HOURS, "n_numeric_features": n_numeric, "rows_train": len(splits["train"]),
                     "rows_val": len(splits["val"]), "rows_test": len(splits["test"])}
    run_ids: dict = {}

    # ------------------------------------------------------------------ 2. baseline that overfits
    baseline = None
    if not skip_baseline:
        dt.set_seed(config.DL_SEED)
        with mlflow.start_run(run_name="baseline-overfit", tags={"stage": "baseline", **base_tags,
                              "mlflow.note.content": "Unprotected network: no dropout, no weight decay, no early stopping. Shows overfitting."}) as run:
            hp = dict(BASELINE_HP)
            mlflow.log_params({**shared_params, **hp, "max_epochs": max_epochs, "early_stopping": "off"})
            loaders = make_loaders(hp["batch_size"])
            base_model = make_model(hp)
            h = dt.fit(base_model, loaders, hp, max_epochs, None, False, config.DL_LOSS, lambda e, r: tr.log_epoch(e, r))
            summary = dt.overfitting_summary(h)
            mlflow.log_metrics({"best_val_loss": h["best_val_loss"], "best_val_mae": h["val_mae"][h["best_epoch"] - 1],
                                "final_val_loss": summary["final_val_loss"], "best_epoch": h["best_epoch"],
                                "val_rise_after_best_pct": summary["val_rise_after_best_pct"]})
            _log_run_files(h, "Baseline: no dropout, no weight decay, no early stopping", {"overfitting": summary})
            tr.log_model(base_model, n_numeric)
            run_ids["baseline"] = run.info.run_id
        baseline = {"run_id": run_ids["baseline"], "hyperparameters": hp, "history": _curves(h), "overfitting": summary}
        log(f"[BASELINE] {h['epochs_run']} epochs, lowest validation loss at epoch {h['best_epoch']}, "
            f"then {summary['val_rise_after_best_pct']:+.1f}% -> overfits: {summary['overfits']}")

    # ------------------------------------------------------------------ 3. tuning
    with mlflow.start_run(run_name="tuning", tags={"stage": "tuning", **base_tags}) as parent:
        mlflow.log_params({"n_trials": n_trials, "sampler": "TPE (seeded)", "pruner": "MedianPruner",
                           "objective": "validation MAE (µg/m³)", "max_epochs": max_epochs, "patience": patience})
        study = tune.run_study(make_loaders, make_model, n_trials, max_epochs, patience, config.DL_LOSS, pipeline_id, log)
        run_ids["tuning"] = parent.info.run_id
        if not any(t.state.name == "COMPLETE" for t in study.trials):
            raise RuntimeError("Every trial was pruned or failed. Increase --trials or --max-epochs.")
        best_params, best_val_mae = dict(study.best_params), float(study.best_value)
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("best_val_mae", best_val_mae)
        mlflow.log_dict({"search_space": tune.SEARCH_SPACE}, "search_space.json")
        trials_df = tune.trials_table(study)
        mlflow.log_text(trials_df.to_csv(index=False), "trials.csv")
    states = trials_df["state"].value_counts().to_dict()
    log(f"[TUNE] {len(trials_df)} trials ({states.get('COMPLETE', 0)} complete, {states.get('PRUNED', 0)} pruned) | best validation MAE "
        f"{best_val_mae:.2f} µg/m³ | {best_params}")

    # ------------------------------------------------------------------ 4. final model, ONE look at the test set
    dt.set_seed(config.DL_SEED)
    with mlflow.start_run(run_name="final-best", tags={"stage": "final", "best": "true", **base_tags,
                          "mlflow.note.content": "Best Optuna settings, early stopping, scored once on the held-out test set."}) as run:
        hp = dict(best_params)
        mlflow.log_params({**shared_params, **hp, "max_epochs": max_epochs, "patience": patience, "early_stopping": "on",
                           "scheduler": "ReduceLROnPlateau(factor=0.5, patience=3)", "tuned_by": "Optuna TPE",
                           "n_trials": n_trials})
        model = make_model(hp)
        loaders = make_loaders(hp["batch_size"])
        sample_batch = next(iter(loaders["val"]))
        trace = dm.trace_shapes(model, sample_batch)
        n_params = dm.count_parameters(model)
        history = dt.fit(model, loaders, hp, max_epochs, patience, True, config.DL_LOSS, lambda e, r: tr.log_epoch(e, r))
        final_over = dt.overfitting_summary(history)
        loss_fn = dt.make_loss(config.DL_LOSS)
        val = dt.evaluate(model, loaders["val"], loss_fn, device)
        test = dt.evaluate(model, loaders["test"], loss_fn, device)               # <- the one look at the test set
        test_frame = splits["test"]
        persist = ev.persistence_baseline(test_frame[groups["numeric"]], test_frame[config.TARGET])
        mean_pred = np.full(len(test_frame), splits["train"][config.TARGET].mean())
        mean_base = ev.regression_metrics(test_frame[config.TARGET], mean_pred)
        improvement = round(100 * (persist["mae"] - test["mae"]) / persist["mae"], 1)

        preds = pd.DataFrame({"timestamp": test_frame["timestamp"].to_numpy(), "city": test_frame["city"].to_numpy(),
                              "pm2_5_now": test_frame["pm2_5"].to_numpy(), "y_true": test["y_true"], "y_pred": test["y_pred"]})
        preds["residual"] = preds["y_true"] - preds["y_pred"]
        per_city = ev.per_city_metrics(preds)

        mlflow.log_metrics({"best_val_mae": val["mae"], "val_rmse": val["rmse"], "val_r2": val["r2"], "best_val_loss": history["best_val_loss"],
                            "best_epoch": history["best_epoch"], "epochs_run": history["epochs_run"],
                            "test_mae": test["mae"], "test_rmse": test["rmse"], "test_r2": test["r2"],
                            "persistence_test_mae": persist["mae"], "improvement_vs_persistence_pct": improvement,
                            "n_parameters": n_params["trainable"], "train_seconds": history["seconds"]})
        _log_run_files(history, "Final model: Optuna settings, dropout, weight decay, early stopping", {"overfitting": final_over})
        mlflow.log_text(preds.to_csv(index=False), "test_predictions.csv")
        mlflow.log_text("\n".join(f"{r['step']:<14}{r['layer']:<42}{str(r['shape']):<16}{r['dtype']}" for r in trace), "shape_trace.txt")
        mlflow.log_text(str(model), "model_architecture.txt")
        mlflow.log_dict({"features": groups, "city_to_idx": c2i, "split": split_info, "target": config.TARGET}, "data_description.json")
        mlflow.log_dict({"torch": torch.__version__, "mlflow": mlflow.__version__, "optuna": optuna.__version__,
                         "pandas": pd.__version__, "numpy": np.__version__}, "environment.json")
        model_uri = tr.log_model(model, n_numeric)
        run_ids["final"] = run.info.run_id
    log(f"[TEST] MAE {test['mae']:.2f}  RMSE {test['rmse']:.2f}  R² {test['r2']:.3f}   (persistence MAE {persist['mae']:.2f}, "
        f"best epoch {history['best_epoch']} of {history['epochs_run']})")

    # ------------------------------------------------------------------ 5. report
    phase2 = None
    if config.ML_REPORT_PATH.exists():
        try:
            m = json.loads(config.ML_REPORT_PATH.read_text(encoding="utf-8"))
            phase2 = {"model": m["search"]["best_model"], "test_mae": m["test"]["mae"], "test_r2": m["test"]["r2"],
                      "test_rmse": m["test"]["rmse"], "persistence_mae": m["baselines"]["Persistence (PM2.5 now)"]["mae"]}
        except (KeyError, ValueError):
            phase2 = None
    n_complete = states.get("COMPLETE", 0)
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"), "pipeline_id": pipeline_id,
        "task": {"type": "regression", "target": config.TARGET, "horizon_hours": config.HORIZON_HOURS,
                 "description": f"Same task as Phase 02: PM2.5 {config.HORIZON_HOURS} hours ahead, now with a PyTorch network that predicts the change from PM2.5 now."},
        "data": {"rows_in_cleaned_csv": rows_in, "rows_ml_table": int(len(ml)), "cities": sorted(c2i), **split_info,
                 "features": {**groups, "n_numeric": n_numeric}},
        "seed": config.DL_SEED, "device": str(device),
        "model": {"architecture": str(model), "parameters": n_params, "shape_trace": [{**r, "shape": list(r["shape"])} for r in trace],
                  "batch_size_traced": int(sample_batch[0].shape[0]), "loss": config.DL_LOSS, "loss_reason": LOSS_REASON,
                  "optimizer": "AdamW", "scheduler": "ReduceLROnPlateau(factor=0.5, patience=3)"},
        "baseline": baseline,
        "tuning": {"sampler": "TPESampler(seed=%d)" % config.DL_SEED, "pruner": "MedianPruner(n_startup_trials=5, n_warmup_steps=5)",
                   "objective": "validation MAE of the best epoch (µg/m³)", "n_trials": int(len(trials_df)), "n_complete": int(n_complete),
                   "n_pruned": int(states.get("PRUNED", 0)), "search_space": tune.SEARCH_SPACE, "best_params": best_params,
                   "best_val_mae": round(best_val_mae, 3), "max_epochs": max_epochs, "patience": patience},
        "final": {"run_id": run_ids["final"], "hyperparameters": best_params, "history": _curves(history), "overfitting": final_over,
                  "val": {k: val[k] for k in ("mae", "rmse", "r2")},
                  "test": {**{k: test[k] for k in ("mae", "rmse", "r2")}, "rows": int(len(test_frame)),
                           **ev.residual_summary(test["y_true"], test["y_pred"])},
                  "baselines": {"Training mean": mean_base, "Persistence (PM2.5 now)": persist},
                  "improvement_vs_persistence_pct": improvement, "per_city": per_city},
        "phase2": phase2,
        "mlflow": {"tracking_uri": config.MLFLOW_TRACKING_URI, "experiment": config.MLFLOW_EXPERIMENT, "experiment_id": exp_id,
                   "artifact_root": config.MLFLOW_ARTIFACT_DIR.as_uri(), "ui_command": tr.ui_command(), "ui_url": config.MLFLOW_UI_URL,
                   "run_ids": run_ids, "model_uri": model_uri, "load_uri": f"runs:/{run_ids['final']}/model"},
        "versions": {"torch": torch.__version__, "mlflow": mlflow.__version__, "optuna": optuna.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "total_seconds": round(time.time() - t0, 1),
    }
    if save:
        for p in (config.DL_REPORT_PATH, config.DL_TRIALS_PATH, config.DL_TEST_PREDICTIONS_PATH):
            p.parent.mkdir(parents=True, exist_ok=True)
        config.DL_REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        trials_df.to_csv(config.DL_TRIALS_PATH, index=False)
        preds.to_csv(config.DL_TEST_PREDICTIONS_PATH, index=False)
        log(f"[SAVE] reports/dl_report.json · reports/dl_trials.csv · data/processed/dl_test_predictions.csv · MLflow runs in "
            f"{config.MLFLOW_DB.name} / {config.MLFLOW_ARTIFACT_DIR.name}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 03: PyTorch model, Optuna tuning and MLflow tracking")
    ap.add_argument("--trials", type=int, default=config.DL_N_TRIALS, help="Optuna trials (tuning runs)")
    ap.add_argument("--max-epochs", type=int, default=config.DL_MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=config.DL_PATIENCE, help="early-stopping patience (epochs)")
    ap.add_argument("--fast", action="store_true", help="4 trials, 15 epochs (smoke test)")
    ap.add_argument("--skip-baseline", action="store_true", help="skip the overfitting demonstration run")
    args = ap.parse_args()
    trials, epochs, patience = (4, 15, 4) if args.fast else (args.trials, args.max_epochs, args.patience)
    try:
        run_all(trials, epochs, patience, args.skip_baseline)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        sys.exit(f"ERROR: {exc}")
