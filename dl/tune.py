"""
TUNE — hyper-parameter search with Optuna, every trial tracked as a nested MLflow run.

A HYPER-parameter is chosen before training (learning rate, width ...); a parameter (weight) is learned by training.
Optuna's TPE sampler proposes the next trial from the results of the earlier ones (smarter than a blind grid), and a
MedianPruner stops a trial early when its validation MAE is worse than the median of earlier trials at the same epoch.
The score of a trial is the VALIDATION MAE (µg/m³) of its best epoch. The test set is never used here.
"""
import sys
from pathlib import Path

import mlflow
import optuna

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from dl import model as dm  # noqa: E402
from dl import tracking as tr  # noqa: E402
from dl import train as dt  # noqa: E402

SEARCH_SPACE = [   # (name, kind, range / choices, meaning)
    {"name": "lr", "kind": "log-uniform", "range": [1e-4, 1e-2], "meaning": "AdamW step size"},
    {"name": "weight_decay", "kind": "log-uniform", "range": [1e-6, 1e-2], "meaning": "L2-style penalty on the weights"},
    {"name": "dropout", "kind": "uniform (step 0.05)", "range": [0.0, 0.5], "meaning": "share of units switched off in training"},
    {"name": "n_layers", "kind": "integer", "range": [1, 3], "meaning": "hidden layers"},
    {"name": "hidden_size", "kind": "choice", "range": [32, 64, 128, 256], "meaning": "units per hidden layer"},
    {"name": "batch_size", "kind": "choice", "range": [128, 256, 512], "meaning": "rows per training step"},
    {"name": "city_emb_dim", "kind": "choice", "range": [2, 4, 8], "meaning": "size of the city embedding vector"},
]


def suggest(trial: optuna.Trial) -> dict:
    """Ask Optuna for one value of every hyper-parameter (keep in sync with SEARCH_SPACE)."""
    return {"lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5, step=0.05),
            "n_layers": trial.suggest_int("n_layers", 1, 3),
            "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128, 256]),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
            "city_emb_dim": trial.suggest_categorical("city_emb_dim", [2, 4, 8])}


def run_study(make_loaders, make_model, n_trials: int, max_epochs: int, patience: int, loss_name: str = config.DL_LOSS,
              pipeline_id: str = "", log=print) -> optuna.Study:
    """Run `n_trials` trials. `make_loaders(batch_size)` and `make_model(hp)` come from dl/run.py.
    Must be called inside an active MLflow run (the 'tuning' parent run): each trial becomes a nested child run."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=config.DL_SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))

    best = {"mae": float("inf"), "model": None}     # best completed trial's network, logged on the parent run

    def objective(trial: optuna.Trial) -> float:
        hp = suggest(trial)
        dt.set_seed(config.DL_SEED + trial.number)
        mlflow.start_run(run_name=f"trial-{trial.number:02d}", nested=True,
                         tags={"stage": "trial", "pipeline_id": pipeline_id})
        trial.set_user_attr("mlflow_run_id", mlflow.active_run().info.run_id)
        model, seen = None, []                                    # seen = validation MAE of every epoch
        try:
            mlflow.log_params({**hp, "loss": loss_name, "max_epochs": max_epochs, "patience": patience, "optimizer": "AdamW"})

            def on_epoch(epoch: int, row: dict) -> None:
                tr.log_epoch(epoch, row)
                seen.append(row["val_mae"])
                trial.report(row["val_mae"], epoch)               # lets the pruner compare this trial with earlier ones
                if trial.should_prune():
                    raise optuna.TrialPruned()

            model = make_model(hp)
            loaders = make_loaders(hp["batch_size"])
            history = dt.fit(model, loaders, hp, max_epochs, patience, True, loss_name, on_epoch)
            val = dt.evaluate(model, loaders["val"], dt.make_loss(loss_name), dt.get_device())
            mlflow.log_metrics({"best_val_mae": val["mae"], "best_val_loss": history["best_val_loss"],
                                "best_epoch": history["best_epoch"], "epochs_run": history["epochs_run"]})
            tr.log_model(model, len(model.columns["numeric"]))     # every run keeps its model
            if val["mae"] < best["mae"]:
                best.update(mae=val["mae"], model=model)
            trial.set_user_attr("best_epoch", history["best_epoch"])
            trial.set_user_attr("epochs_run", history["epochs_run"])
            trial.set_user_attr("seconds", history["seconds"])
            mlflow.set_tag("optuna_state", "COMPLETE")
            mlflow.end_run()
            log(f"[TUNE] trial {trial.number:02d}  val MAE {val['mae']:.2f}  (epochs {history['epochs_run']}, best {history['best_epoch']})  "
                + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in hp.items()))
            return val["mae"]
        except optuna.TrialPruned:
            # a stopped trial still gets its scores and its model (as it was when it was stopped)
            mlflow.log_metrics({"best_val_mae": min(seen), "epochs_run": len(seen)})
            tr.log_model(model, len(model.columns["numeric"]))
            mlflow.set_tag("optuna_state", "PRUNED")
            mlflow.end_run(status="KILLED")
            log(f"[TUNE] trial {trial.number:02d}  pruned (worse than the median of earlier trials)")
            raise
        except Exception:
            mlflow.end_run(status="FAILED")
            raise

    study.optimize(objective, n_trials=n_trials)
    if best["model"] is not None:
        tr.log_model(best["model"], len(best["model"].columns["numeric"]))     # the parent 'tuning' run is active again
    return study


def trials_table(study: optuna.Study):
    """One row per trial: state, score, settings, epochs and the MLflow run id."""
    rows = []
    for t in study.trials:
        rows.append({"trial": t.number, "state": t.state.name, "val_mae": t.value, **t.params,
                     "best_epoch": t.user_attrs.get("best_epoch"), "epochs_run": t.user_attrs.get("epochs_run"),
                     "seconds": t.user_attrs.get("seconds"), "mlflow_run_id": t.user_attrs.get("mlflow_run_id")})
    import pandas as pd
    df = pd.DataFrame(rows)
    return df.sort_values(["state", "val_mae"], ascending=[True, True]).reset_index(drop=True) if len(df) else df
