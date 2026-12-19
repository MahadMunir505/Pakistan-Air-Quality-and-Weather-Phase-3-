"""
MODEL — the PyTorch network (nn.Module).

    x_num  (B, n_numeric)   pollutants, weather, PM2.5 lags, weekend flag ──► Standardize ───────────────┐
    x_cyc  (B, 2)           hour of day, wind direction (angles)          ──► CyclicEncode (sin, cos) ───┤ Concat
    city   (B,)             city index (integer)                          ──► Embedding ─────────────────┘   │
                                                                                                             ▼
                          (B, hidden) ◄── [Linear → BatchNorm1d → ReLU → Dropout] × n_layers ◄──── (B, n_numeric + 4 + emb)
                                  │
                                  ▼  Linear(hidden → 1), squeeze
                              (B,)   the 24-hour CHANGE of PM2.5, standardised
                                  │  to_pm25():  × std + mean  +  PM2.5 now   (never below 0)
                                  ▼
                              PM2.5 in µg/m³ 24 hours ahead

The network predicts the CHANGE from the current PM2.5, not the level. "Tomorrow = now" (persistence) is therefore built in and the
network only has to learn the correction, which is a smaller, steadier target and copes better with the level shift between
the training and the later periods.

B = batch size. Standardisation and angle encoding are layers INSIDE the model: their statistics (training mean and
standard deviation) are stored as buffers (saved with the model, never trained), so the logged model takes RAW feature
values and the live prediction needs no separate scaler.

This file imports nothing from the rest of the project, so MLflow can save and load the model on its own.
"""
from __future__ import annotations

import torch
from torch import nn

CYCLIC_PERIOD = {"hour": 24.0, "wind_direction": 360.0}   # one full turn of each angle-like column


class Standardize(nn.Module):
    """(x - mean) / std, with the mean and std of the TRAINING rows (fixed buffers, not parameters)."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class CyclicEncode(nn.Module):
    """Angle-like columns -> (sin, cos), so hour 23 is next to hour 0 and 359° is next to 0°.  (B, k) -> (B, 2k)."""

    def __init__(self, periods):
        super().__init__()
        self.register_buffer("periods", torch.as_tensor(periods, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angle = 2 * torch.pi * x / self.periods
        return torch.cat([torch.sin(angle), torch.cos(angle)], dim=1)


class Concat(nn.Module):
    """Glue the three input branches together along the feature axis."""

    def forward(self, *parts: torch.Tensor) -> torch.Tensor:
        return torch.cat(parts, dim=1)


class AirQualityNet(nn.Module):
    """Multi-layer perceptron with a city embedding. Predicts standardised PM2.5 24 hours ahead."""

    def __init__(self, n_numeric: int, n_cities: int, cyclic_columns=("hour", "wind_direction"), hidden_size: int = 64,
                 n_layers: int = 2, dropout: float = 0.1, city_emb_dim: int = 4, x_mean=None, x_std=None,
                 y_mean: float = 0.0, y_std: float = 1.0, base_index: int = 0):
        super().__init__()
        n_cyc = len(cyclic_columns)
        self.standardize = Standardize(torch.zeros(n_numeric) if x_mean is None else x_mean,
                                       torch.ones(n_numeric) if x_std is None else x_std)
        self.cyclic = CyclicEncode([CYCLIC_PERIOD[c] for c in cyclic_columns])
        self.city_emb = nn.Embedding(n_cities, city_emb_dim)
        self.concat = Concat()
        layers, width = [], n_numeric + 2 * n_cyc + city_emb_dim
        for _ in range(n_layers):
            layers += [nn.Linear(width, hidden_size), nn.BatchNorm1d(hidden_size), nn.ReLU(), nn.Dropout(dropout)]
            width = hidden_size
        self.hidden = nn.Sequential(*layers)
        self.head = nn.Linear(width, 1)
        self.register_buffer("y_mean", torch.tensor(float(y_mean)))      # statistics of the 24-hour CHANGE (training rows)
        self.register_buffer("y_std", torch.tensor(max(float(y_std), 1e-6)))
        self.base_index = int(base_index)                                # column of x_num that holds PM2.5 now
        # plain Python metadata, saved with the model so a loaded model knows how to be called
        self.city_to_idx: dict[str, int] = {}
        self.columns: dict[str, list[str]] = {"numeric": [], "cyclical": list(cyclic_columns)}

    def forward(self, x_num: torch.Tensor, x_cyc: torch.Tensor, city: torch.Tensor) -> torch.Tensor:
        z = self.concat(self.standardize(x_num), self.cyclic(x_cyc), self.city_emb(city))
        return self.head(self.hidden(z)).squeeze(-1)

    def standardize_target(self, y: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        """PM2.5 24 h ahead (µg/m³) -> the standardised CHANGE from PM2.5 now. This is what the loss compares with the output."""
        return ((y - x_num[:, self.base_index]) - self.y_mean) / self.y_std

    def to_pm25(self, out: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        """Standardised change -> PM2.5 24 h ahead in µg/m³ (PM2.5 now + change, never below zero)."""
        return (out * self.y_std + self.y_mean + x_num[:, self.base_index]).clamp_min(0.0)

    @torch.no_grad()
    def predict_pm25(self, x_num: torch.Tensor, x_cyc: torch.Tensor, city: torch.Tensor) -> torch.Tensor:
        """RAW feature tensors in, PM2.5 µg/m³ out. Switches to eval mode for the call and restores the old mode."""
        was_training = self.training
        self.eval()
        try:
            return self.to_pm25(self(x_num, x_cyc, city), x_num)
        finally:
            self.train(was_training)


def build_model(hp: dict, n_numeric: int, n_cities: int, stats: dict | None = None, cyclic_columns=("hour", "wind_direction"),
                base_index: int = 0):
    """Create the network from a hyper-parameter dict (keys: hidden_size, n_layers, dropout, city_emb_dim)."""
    stats = stats or {}
    return AirQualityNet(n_numeric=n_numeric, n_cities=n_cities, cyclic_columns=cyclic_columns,
                         hidden_size=int(hp["hidden_size"]), n_layers=int(hp["n_layers"]), dropout=float(hp["dropout"]),
                         city_emb_dim=int(hp["city_emb_dim"]), x_mean=stats.get("x_mean"), x_std=stats.get("x_std"),
                         y_mean=stats.get("y_mean", 0.0), y_std=stats.get("y_std", 1.0), base_index=base_index)


def count_parameters(model: nn.Module) -> dict:
    """Trainable parameters (weights the optimiser changes) and buffers (fixed statistics)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    buffers = sum(b.numel() for b in model.buffers())
    return {"trainable": int(trainable), "buffers": int(buffers)}


def _describe(module: nn.Module) -> str:
    if isinstance(module, nn.Linear):
        return f"Linear({module.in_features} → {module.out_features})"
    if isinstance(module, nn.Embedding):
        return f"Embedding({module.num_embeddings} cities → {module.embedding_dim})"
    if isinstance(module, nn.BatchNorm1d):
        return f"BatchNorm1d({module.num_features})"
    if isinstance(module, nn.Dropout):
        return f"Dropout(p={module.p})"
    return type(module).__name__


def trace_shapes(model: nn.Module, batch) -> list[dict]:
    """Send ONE batch through the model and record the tensor shape after every layer (forward hooks).

    `batch` is what a DataLoader yields: (x_num, x_cyc, city, y). Runs in eval mode under no_grad: it only observes
    shapes and changes nothing in the model."""
    x_num, x_cyc, city = batch[0], batch[1], batch[2]
    rows = [{"step": "input x_num", "layer": "raw numeric features", "dtype": str(x_num.dtype).replace("torch.", ""), "shape": tuple(x_num.shape)},
            {"step": "input x_cyc", "layer": "hour, wind direction", "dtype": str(x_cyc.dtype).replace("torch.", ""), "shape": tuple(x_cyc.shape)},
            {"step": "input city", "layer": "city index", "dtype": str(city.dtype).replace("torch.", ""), "shape": tuple(city.shape)}]
    hooks = []

    def make_hook(name):
        def hook(module, inputs, output):
            rows.append({"step": name, "layer": _describe(module), "dtype": str(output.dtype).replace("torch.", ""),
                         "shape": tuple(output.shape)})
        return hook

    for name, module in model.named_modules():
        if name and not list(module.children()):          # leaf layers only (skip the Sequential container)
            hooks.append(module.register_forward_hook(make_hook(name)))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = model(x_num, x_cyc, city)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    rows.append({"step": "output", "layer": "standardised 24 h change, one number per row", "dtype": str(out.dtype).replace("torch.", ""),
                 "shape": tuple(out.shape)})
    return rows
