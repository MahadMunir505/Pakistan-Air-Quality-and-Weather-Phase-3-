"""
PIPELINE — preprocessing + model in ONE scikit-learn Pipeline, and the hyper-parameter search space.

    Pipeline
      ├─ preprocess : ColumnTransformer
      │     ├─ numeric      SimpleImputer(median) -> StandardScaler
      │     ├─ cyclical     CyclicalEncoder        (hour, wind direction -> sin / cos)
      │     └─ categorical  SimpleImputer(most_frequent) -> OneHotEncoder(handle_unknown="ignore")   (city)
      └─ model      : Ridge | RandomForestRegressor | HistGradientBoostingRegressor   (chosen by the search)

Why one Pipeline? During cross-validation scikit-learn re-fits the WHOLE pipeline on each training fold, so the
imputer medians, scaler means and encoder categories are learned from the training fold only. Fitting a scaler
on all the data before splitting would leak information from the validation / test rows (data leakage).
"""
import sys
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ml.features import CyclicalEncoder  # noqa: E402


def build_preprocessor(groups: dict[str, list[str]]) -> ColumnTransformer:
    """`groups` = {"numeric": [...], "cyclical": [...], "categorical": [...]} from features.feature_columns()."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    transformers = [("num", numeric, groups["numeric"])]
    if groups["cyclical"]:
        transformers.append(("cyc", CyclicalEncoder(columns=tuple(groups["cyclical"]),
                                                    periods=tuple({"hour": 24, "wind_direction": 360}[c]
                                                                  for c in groups["cyclical"])),
                             groups["cyclical"]))
    if groups["categorical"]:
        transformers.append(("cat", categorical, groups["categorical"]))
    return ColumnTransformer(transformers, remainder="drop")


def build_pipeline(groups: dict[str, list[str]], model=None) -> Pipeline:
    """Full pipeline. `model` is a placeholder: the grid search swaps in the candidate estimators."""
    return Pipeline([("preprocess", build_preprocessor(groups)),
                     ("model", model if model is not None else Ridge())])


def baseline_pipeline(groups: dict[str, list[str]]) -> Pipeline:
    """Predicts the training mean for everything: the score a model must beat to be worth anything."""
    return build_pipeline(groups, DummyRegressor(strategy="mean"))


# --------------------------------------------------------------------------- hyper-parameter search space
def param_grid(fast: bool = False) -> list[dict]:
    """Three model families, each with its own hyper-parameters. 'model' is a pipeline step, so the search can
    replace it: `model__alpha` only applies when the model is Ridge, and so on.

    fast=True is a small grid for demos and tests.
    """
    rs = config.RANDOM_STATE
    if fast:
        return [
            {"model": [Ridge()], "model__alpha": [1.0, 10.0]},
            {"model": [RandomForestRegressor(random_state=rs, n_jobs=1)],
             "model__n_estimators": [60], "model__max_depth": [8], "model__min_samples_leaf": [5]},
            {"model": [HistGradientBoostingRegressor(random_state=rs)],
             "model__learning_rate": [0.1], "model__max_iter": [100], "model__max_depth": [4]},
        ]
    return [
        {"model": [Ridge()],
         "model__alpha": [0.1, 1.0, 10.0, 100.0]},
        {"model": [RandomForestRegressor(random_state=rs, n_jobs=1)],
         "model__n_estimators": [150],
         "model__max_depth": [8, 16],
         "model__min_samples_leaf": [2, 5]},
        {"model": [HistGradientBoostingRegressor(random_state=rs)],
         "model__learning_rate": [0.03, 0.1],
         "model__max_iter": [200, 400],
         "model__max_depth": [3, 6]},
    ]


def count_candidates(grid: list[dict]) -> int:
    total = 0
    for g in grid:
        n = 1
        for values in g.values():
            n *= len(values)
        total += n
    return total


def describe_grid(grid: list[dict]) -> list[dict]:
    """Readable rows for the Streamlit page and the viva: model, searched parameters, number of candidates."""
    rows = []
    for g in grid:
        model = g["model"][0]
        params = {k: v for k, v in g.items() if k != "model"}          # keep the 'model__' step prefix (step__param)
        n = 1
        for v in params.values():
            n *= len(v)
        rows.append({"model": type(model).__name__, "hyper_parameters": params, "candidates": n})
    return rows


def model_name(estimator) -> str:
    return type(estimator).__name__
