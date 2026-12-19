"""
DATA — from the Phase-02 feature table to PyTorch `Dataset` and `DataLoader` objects.

Splits (all CHRONOLOGICAL, never random: neighbouring hours are almost identical, a random split would put them on both
sides and flatter the score)
    test        the last 20 % of the time line. IDENTICAL to Phase 02 (same function), so the two phases are comparable.
                Used once, for the final score.
    validation  the last 15 % of what is left. Used to tune hyper-parameters and for early stopping.
    train       everything earlier. The only data the weights and the standardisation statistics are fitted on.
    A 24-hour gap is dropped before validation and before test, because a row's target lies 24 hours in its future.

Dataset     `AirQualityDataset` holds tensors and returns ONE row: (x_num, x_cyc, city, y).
DataLoader  groups rows into batches (B rows) and stacks them: x_num (B, n_numeric), x_cyc (B, 2), city (B,), y (B,).
            Only the training loader shuffles (so each epoch sees the batches in a new order).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ml import features as ft  # noqa: E402
from ml import train as ml_train  # noqa: E402  (its time_split gives the same test set as Phase 02)


def feature_groups(ml: pd.DataFrame) -> dict[str, list[str]]:
    """Columns by role: numeric (standardised), cyclical (sin/cos) and the city."""
    g = ft.feature_columns(ml)
    return {"numeric": g["numeric"], "cyclical": g["cyclical"], "categorical": g["categorical"]}


def make_splits(ml: pd.DataFrame, val_fraction: float = config.DL_VAL_FRACTION, test_fraction: float = config.TEST_FRACTION,
                horizon: int = config.HORIZON_HOURS) -> tuple[dict[str, pd.DataFrame], dict]:
    """train / val / test DataFrames plus a description of the split. Rows with a missing input value are dropped."""
    train_all, test, info = ml_train.time_split(ml, test_fraction, horizon)           # same call as Phase 02
    times = np.sort(train_all["timestamp"].unique())
    val_start = pd.Timestamp(times[int(len(times) * (1 - val_fraction))])
    gap_start = val_start - pd.Timedelta(hours=horizon)
    train = train_all[train_all["timestamp"] < gap_start]
    val = train_all[train_all["timestamp"] >= val_start]
    if train.empty or val.empty:
        raise ValueError("Not enough data for train / validation / test splits. Run the ETL with more days (--past-days).")

    groups = feature_groups(ml)
    inputs = groups["numeric"] + groups["cyclical"] + groups["categorical"]
    sizes_before = {"train": len(train), "val": len(val), "test": len(test)}
    splits = {name: df.dropna(subset=inputs + [config.TARGET]).reset_index(drop=True)
              for name, df in {"train": train, "val": val, "test": test}.items()}
    describe = {
        **info,
        "validation_fraction_of_training_period": val_fraction,
        "rows_train": int(len(splits["train"])), "rows_val": int(len(splits["val"])), "rows_test": int(len(splits["test"])),
        "rows_dropped_missing_input": {k: int(sizes_before[k] - len(v)) for k, v in splits.items()},
        "gap_rows_dropped_before_validation": int(len(train_all) - len(train) - len(val)),
        "val_start": str(splits["val"]["timestamp"].min()), "val_end": str(splits["val"]["timestamp"].max()),
        "train_start": str(splits["train"]["timestamp"].min()), "train_end": str(splits["train"]["timestamp"].max()),
        "test_start": str(splits["test"]["timestamp"].min()), "test_end": str(splits["test"]["timestamp"].max()),
    }
    return splits, describe


def fit_statistics(train: pd.DataFrame, groups: dict[str, list[str]]) -> dict:
    """Standardisation statistics from the TRAINING rows only (so nothing leaks from validation or test).
    y_mean / y_std describe the 24-hour CHANGE of PM2.5 (target minus PM2.5 now): that is what the network predicts."""
    x = train[groups["numeric"]].to_numpy(dtype=np.float64)
    y = (train[config.TARGET] - train["pm2_5"]).to_numpy(dtype=np.float64)
    return {"x_mean": x.mean(axis=0).astype(np.float32), "x_std": x.std(axis=0).astype(np.float32),
            "y_mean": float(y.mean()), "y_std": float(y.std())}


class AirQualityDataset(Dataset):
    """One row = (x_num, x_cyc, city_index, y). The tensors are created once, `__getitem__` only indexes them."""

    def __init__(self, frame: pd.DataFrame, groups: dict[str, list[str]], city_to_idx: dict[str, int]):
        self.x_num = torch.tensor(frame[groups["numeric"]].to_numpy(dtype=np.float32))
        self.x_cyc = torch.tensor(frame[groups["cyclical"]].to_numpy(dtype=np.float32))
        self.city = torch.tensor(frame["city"].map(city_to_idx).to_numpy(dtype=np.int64))
        self.y = torch.tensor(frame[config.TARGET].to_numpy(dtype=np.float32))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.x_num[i], self.x_cyc[i], self.city[i], self.y[i]


def make_loaders(splits: dict[str, pd.DataFrame], groups: dict[str, list[str]], city_to_idx: dict[str, int],
                 batch_size: int, seed: int = config.DL_SEED) -> dict[str, DataLoader]:
    """One DataLoader per split. Training: shuffled (seeded) and the last incomplete batch dropped, because BatchNorm
    cannot learn statistics from a batch of one row. Validation and test: fixed order, larger batches (no gradients)."""
    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = (AirQualityDataset(splits[k], groups, city_to_idx) for k in ("train", "val", "test"))
    return {"train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=gen),
            "val": DataLoader(val_ds, batch_size=1024, shuffle=False),
            "test": DataLoader(test_ds, batch_size=1024, shuffle=False)}


def base_index(groups: dict[str, list[str]]) -> int:
    """Position of 'PM2.5 now' among the numeric columns (the model adds the predicted change to it)."""
    return groups["numeric"].index("pm2_5")


def city_index(ml: pd.DataFrame) -> dict[str, int]:
    return {c: i for i, c in enumerate(sorted(ml["city"].unique()))}
