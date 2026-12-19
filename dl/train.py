"""
TRAIN — the training loop, written out step by step.

One training STEP (one batch)                              Why
    1. optimizer.zero_grad()    clear the old gradients     PyTorch ADDS new gradients to the old ones; without this a step
                                                            would use the sum of all earlier batches
    2. pred = model(...)        forward pass                the model turns the batch into predictions
    3. loss = loss_fn(pred, y)  loss                        one number: how wrong the batch was
    4. loss.backward()          backward pass               autograd computes d(loss)/d(weight) for every weight
    5. optimizer.step()         update                      each weight moves a little against its gradient (AdamW)

VALIDATION (after every epoch)
    model.eval()        Dropout is switched off and BatchNorm uses its running statistics, so the answer is deterministic
    torch.no_grad()     no computation graph is built: less memory, faster, and no gradient can leak into the weights
    (model.train() is switched back on at the start of the next epoch)

Early stopping: training stops when the validation loss has not improved for `patience` epochs, and the weights of the
BEST epoch are restored. Together with Dropout and weight decay this is what we do about overfitting.
"""
import copy
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ml import evaluate as ev  # noqa: E402  (same metrics as Phase 02)


def set_seed(seed: int = config.DL_SEED) -> None:
    """Make a run repeatable: Python, NumPy and PyTorch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loss(name: str = config.DL_LOSS, delta: float = config.DL_HUBER_DELTA) -> nn.Module:
    """Loss function for a CONTINUOUS target (PM2.5). It works on the standardised 24-hour change of PM2.5 (mean 0, std 1).

    mse    squares the error: very sensitive to the few huge pollution spikes, which then dominate the gradient
    mae    absolute error: robust, but its gradient does not shrink near zero, so training is noisy at the end
    huber  quadratic for small errors (smooth, like MSE), linear for errors above `delta` standard deviations (robust,
           like MAE). Spikes are real data, but one spike should not rule the weights. Our reported metric is MAE.
    """
    if name == "huber":
        return nn.HuberLoss(delta=delta)
    if name == "mse":
        return nn.MSELoss()
    if name == "mae":
        return nn.L1Loss()
    raise ValueError("loss must be huber, mse or mae")


def train_one_epoch(model: nn.Module, loader, optimizer, loss_fn, device) -> float:
    """One pass over the training data. Returns the mean loss per row."""
    model.train()                                         # Dropout on, BatchNorm uses batch statistics
    total, rows = 0.0, 0
    for x_num, x_cyc, city, y in loader:
        x_num, x_cyc, city, y = x_num.to(device), x_cyc.to(device), city.to(device), y.to(device)
        optimizer.zero_grad()                             # 1. clear old gradients
        pred = model(x_num, x_cyc, city)                  # 2. forward pass
        loss = loss_fn(pred, model.standardize_target(y, x_num))  # 3. loss (on the standardised 24 h change)
        loss.backward()                                   # 4. backward pass: gradients
        optimizer.step()                                  # 5. update the weights
        total += loss.item() * len(y)
        rows += len(y)
    return total / rows


@torch.no_grad()                                          # no graph, no gradients
def evaluate(model: nn.Module, loader, loss_fn, device) -> dict:
    """Loss and predictions on a validation / test loader. y_true and y_pred are in µg/m³."""
    model.eval()                                          # Dropout off, BatchNorm uses running statistics
    total, rows, preds, trues = 0.0, 0, [], []
    for x_num, x_cyc, city, y in loader:
        x_num, x_cyc, city, y = x_num.to(device), x_cyc.to(device), city.to(device), y.to(device)
        out = model(x_num, x_cyc, city)
        total += loss_fn(out, model.standardize_target(y, x_num)).item() * len(y)
        rows += len(y)
        preds.append(model.to_pm25(out, x_num).cpu().numpy())
        trues.append(y.cpu().numpy())
    y_true, y_pred = np.concatenate(trues), np.concatenate(preds)
    return {"loss": total / rows, "y_true": y_true, "y_pred": y_pred, **ev.regression_metrics(y_true, y_pred)}


def fit(model: nn.Module, loaders: dict, hp: dict, max_epochs: int = config.DL_MAX_EPOCHS, patience: int | None = config.DL_PATIENCE,
        restore_best: bool = True, loss_name: str = config.DL_LOSS, on_epoch=None, device=None) -> dict:
    """Train with AdamW + ReduceLROnPlateau. Returns the history.

    patience=None   no early stopping: run all `max_epochs` (used for the deliberately unprotected baseline run).
    restore_best    put back the weights of the epoch with the lowest validation loss when training ends.
    on_epoch        optional callback(epoch, row) -> may raise to stop (used by Optuna pruning and MLflow logging).
    """
    device = device or get_device()
    model.to(device)
    loss_fn = make_loss(loss_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_mae": [], "lr": []}
    best = {"val_loss": float("inf"), "epoch": 0, "state": None}
    started = time.time()
    stopped_early = False
    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], optimizer, loss_fn, device)
        val = evaluate(model, loaders["val"], loss_fn, device)
        scheduler.step(val["loss"])
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val["loss"], "val_mae": val["mae"],
               "lr": optimizer.param_groups[0]["lr"]}
        for k, v in row.items():
            history[k].append(v)
        if val["loss"] < best["val_loss"]:
            best.update(val_loss=val["loss"], epoch=epoch, state=copy.deepcopy(model.state_dict()))
        if on_epoch is not None:
            on_epoch(epoch, row)
        if patience is not None and epoch - best["epoch"] >= patience:
            stopped_early = True
            break
    if restore_best and best["state"] is not None:
        model.load_state_dict(best["state"])
    history.update(best_epoch=best["epoch"], best_val_loss=best["val_loss"], epochs_run=len(history["epoch"]),
                   stopped_early=stopped_early, seconds=round(time.time() - started, 2), restored_best=restore_best)
    return history


def overfitting_summary(history: dict, tolerance: float = 0.02) -> dict:
    """Read the loss curves.

    Overfitting = the training loss keeps falling while the validation loss turns upward. The turning point is the epoch of
    the LOWEST validation loss (`best_epoch`); every epoch after it is overfitting if the validation loss ends clearly above
    that minimum (more than `tolerance` = 2 % higher)."""
    val, train = np.asarray(history["val_loss"]), np.asarray(history["train_loss"])
    best_epoch = int(np.argmin(val)) + 1
    best_val = float(val.min())
    final_val, final_train = float(val[-1]), float(train[-1])
    rise = (final_val - best_val) / best_val if best_val > 0 else 0.0
    return {"best_epoch": best_epoch, "epochs_run": int(len(val)), "best_val_loss": round(best_val, 4),
            "final_val_loss": round(final_val, 4), "final_train_loss": round(final_train, 4),
            "val_rise_after_best_pct": round(100 * rise, 1), "overfits": bool(rise > tolerance and best_epoch < len(val)),
            "train_val_gap_at_end": round(final_val - final_train, 4),
            "train_val_gap_at_best": round(float(val[best_epoch - 1] - train[best_epoch - 1]), 4)}
