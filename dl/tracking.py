"""
TRACKING — MLflow helpers.

MLflow stores two things:
    tracking store   mlflow.db        (SQLite)  run names, parameters, metrics (per epoch), tags, status
    artifact store   mlartifacts/     files: loss-curve plots, history JSON, predictions CSV, and the logged model

Browse everything in the web UI:      python mlflow_ui.py        (then open http://127.0.0.1:5000)
"""
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def setup_mlflow() -> str:
    """Point MLflow at the project's local store and return the experiment id (created on first use)."""
    config.MLFLOW_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    exp = mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT)
    exp_id = exp.experiment_id if exp is not None else mlflow.create_experiment(
        config.MLFLOW_EXPERIMENT, artifact_location=config.MLFLOW_ARTIFACT_DIR.as_uri())
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def ui_command() -> str:
    return "python mlflow_ui.py"


def log_epoch(epoch: int, row: dict, prefix: str = "") -> None:
    """One point per epoch on every curve (MLflow draws them as line charts)."""
    mlflow.log_metrics({f"{prefix}train_loss": row["train_loss"], f"{prefix}val_loss": row["val_loss"],
                        f"{prefix}val_mae": row["val_mae"], f"{prefix}lr": row["lr"]}, step=epoch)


def loss_figure(history: dict, title: str):
    """Train vs validation loss per epoch, with the best epoch marked (matplotlib figure for the MLflow artifact)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4), dpi=110)
    ax.plot(history["epoch"], history["train_loss"], label="training loss", color="#1F7A8C", lw=2)
    ax.plot(history["epoch"], history["val_loss"], label="validation loss", color="#C9772E", lw=2)
    best = history["best_epoch"]
    ax.axvline(best, color="#555", ls="--", lw=1)
    ax.annotate(f"lowest validation loss\n(epoch {best})", (best, history["val_loss"][best - 1]), xytext=(8, 18),
                textcoords="offset points", fontsize=8, color="#555")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (standardised 24 h change)")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    return fig


def log_model(model, n_numeric: int) -> str:
    """Log the trained network with its input/output signature. Returns the model URI.

    Saved as a pickled nn.Module together with the dl/ source (code_paths), so it can be loaded later, in another process,
    with mlflow.pytorch.load_model(...) and called with RAW feature tensors."""
    from mlflow.models import ModelSignature
    from mlflow.types import Schema, TensorSpec
    n_cyc = len(model.columns["cyclical"])
    signature = ModelSignature(
        inputs=Schema([TensorSpec(np.dtype("float32"), (-1, n_numeric), "x_num"),
                       TensorSpec(np.dtype("float32"), (-1, n_cyc), "x_cyc"),
                       TensorSpec(np.dtype("int64"), (-1,), "city")]),
        outputs=Schema([TensorSpec(np.dtype("float32"), (-1,), "change_standardised")]))
    cpu_model = model.to("cpu").eval()
    info = mlflow.pytorch.log_model(cpu_model, name="model", signature=signature, serialization_format="pickle",
                                    pip_requirements=[f"torch=={torch.__version__.split('+')[0]}", f"numpy=={np.__version__}"],
                                    code_paths=[str(config.BASE_DIR / "dl")])
    return info.model_uri


def runs_table(pipeline_id: str | None = None) -> pd.DataFrame:
    """All runs of the project's experiment as one tidy table (newest first). Optionally only one pipeline execution."""
    setup_mlflow()
    runs = mlflow.search_runs(experiment_names=[config.MLFLOW_EXPERIMENT], output_format="pandas",
                              order_by=["attributes.start_time DESC"])
    if runs.empty:
        return runs
    if pipeline_id and "tags.pipeline_id" in runs:
        runs = runs[runs["tags.pipeline_id"] == pipeline_id]
    return runs.reset_index(drop=True)


def list_artifacts(run_id: str) -> list[dict]:
    """File names and sizes stored for one run."""
    setup_mlflow()
    out = []
    for a in mlflow.MlflowClient().list_artifacts(run_id):
        out.append({"artifact": a.path + ("/" if a.is_dir else ""), "size_kb": None if a.is_dir else round((a.file_size or 0) / 1024, 1)})
    return out
