"""
Viva helper for Phase 02 — one live demo per rubric part (run `python ml/train.py` once before the viva).

    python viva_demo_ml.py problem      # 1. target, task type, class balance, split, baseline score
    python viva_demo_ml.py preprocess   # 2. ColumnTransformer inside the Pipeline, and what leaks if it is not
    python viva_demo_ml.py search       # 3. search space (step__param), folds, scoring, total fits, best params, CV score
    python viva_demo_ml.py test         # 4. held-out test score, residuals, CV-vs-test gap, how often the test set was used
    python viva_demo_ml.py saved        # 5. reload the saved Pipeline with joblib, predict one new row, seeds, requirements
    python viva_demo_ml.py              # all five
"""
import json
import sys

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

import config
from ml import features as ft
from ml import pipeline as pl
from ml import predict, train


def _report() -> dict:
    return json.loads(config.ML_REPORT_PATH.read_text(encoding="utf-8"))


def _data():
    return ft.load_ml_dataset()


# ------------------------------------------------------------------------------------------------ 1
def demo_problem() -> None:
    print("\n=== 1. Problem and data split ===")
    R = _report()
    ml, rows_in = _data()
    d = R["data"]
    print(f"Target   : {R['task']['target']}  (PM2.5 in µg/m³, {config.HORIZON_HOURS} hours after the row's hour)")
    print("Task type: REGRESSION (the target is a continuous number, so there are no classes)")
    tb = d["target_balance"]
    print("\n'Class balance' for a regression target = its distribution:")
    for part in ("all", "train", "test"):
        t = tb[part]
        print(f"  {part:5s} mean {t['mean']:6.1f}  median {t['median']:6.1f}  std {t['std']:6.1f}  p90 {t['p90']:6.1f}  max {t['max']:6.1f}")
    print("  share of hours per AQI category (all rows):",
          {k: f"{v}%" for k, v in tb["all"]["category_share_pct"].items() if v})
    print(f"\nRows: cleaned CSV {d['rows_in_cleaned_csv']:,} -> with target {d['rows_ml_table']:,} -> "
          f"train {d['rows_train']:,} | gap {d['rows_gap_dropped']:,} dropped | test {d['rows_test']:,}")
    print(f"Split happens BEFORE any fitting: train {d['train_start'][:16]} → {d['train_end'][:16]}, test {d['test_start'][:16]} → {d['test_end'][:16]}")

    print("\nWhy chronological and not random_state + stratify? Same pipeline, two ways of splitting:")
    cols = ft.all_feature_names(ml)
    y = ml[config.TARGET]
    bins = pd.qcut(y, 4, labels=False)                                   # stratify a continuous target by its quartiles
    Xa, Xb, ya, yb = train_test_split(ml[cols], y, test_size=config.TEST_FRACTION, random_state=config.RANDOM_STATE, stratify=bins)
    tr, te, _ = train.time_split(ml)
    candidates = {f"{type(predict.load_model().named_steps["model"]).__name__} (our winner)": clone(predict.load_model()),
                  "RandomForest (flexible)": pl.build_pipeline(ft.feature_columns(ml), RandomForestRegressor(
                      n_estimators=100, random_state=config.RANDOM_STATE, n_jobs=-1))}
    for name, model in candidates.items():
        rnd = mean_absolute_error(yb, clone(model).fit(Xa, ya).predict(Xb))
        chrono = mean_absolute_error(te[config.TARGET], clone(model).fit(tr[cols], tr[config.TARGET]).predict(te[cols]))
        print(f"  {name:28s} random stratified split (random_state={config.RANDOM_STATE}) MAE {rnd:6.2f} | chronological MAE {chrono:6.2f} "
              f"| random is {'more optimistic' if rnd < chrono else 'not better here'} by {chrono - rnd:+.2f}")
    print("  Hourly air quality is autocorrelated: in a random split the hours right before and after a test hour are in TRAIN, so a flexible")
    print("  model can almost look them up. stratify is for class labels, random_state only matters when something is random;")
    print("  a chronological split is deterministic and needs neither.")
    print("\nBaseline scores (test MAE; a model must beat them):")
    for name, m in R["baselines"].items():
        print(f"  {name:26s} MAE {m['mae']:6.2f}   R² {m['r2']:.3f}")


# ------------------------------------------------------------------------------------------------ 2
def demo_preprocess() -> None:
    print("\n=== 2. Preprocessing inside the Pipeline ===")
    ml, _ = _data()
    groups = ft.feature_columns(ml)
    pipe = pl.build_pipeline(groups)
    print("Pipeline steps:", [name for name, _ in pipe.steps])
    print("\nColumnTransformer branches:")
    for name, transformer, cols in pipe.named_steps["preprocess"].transformers:
        inner = [n for n, _ in transformer.steps] if hasattr(transformer, "steps") else type(transformer).__name__
        print(f"  {name:4s} {str(inner):34s} {len(cols)} columns: {', '.join(cols[:4])}{' …' if len(cols) > 4 else ''}")
    tr, te, info = train.time_split(ml)
    print("\nLeakage check: the scaler must learn its mean from TRAIN rows only")
    for col in ("temperature", "pm2_5"):
        print(f"  {col:12s} mean(train) = {tr[col].mean():8.3f}    mean(all rows, WRONG) = {ml[col].mean():8.3f}")
    print("  Inside GridSearchCV the whole Pipeline is re-fitted on each training fold, so imputer medians, scaler means and")
    print("  one-hot categories never see the validation fold. A scaler fitted on all data BEFORE splitting leaks test information.")
    print(f"  Features built before the split (lags, target) use only past / future values, they learn nothing from the data.")


# ------------------------------------------------------------------------------------------------ 3
def demo_search() -> None:
    print("\n=== 3. Cross-validated search ===")
    S = _report()["search"]
    print(f"{S['type']} | CV: {S['cv']['splitter']}, {S['cv']['n_splits']} folds, gap {S['cv']['gap_rows']} rows | scoring: {S['refit_on'].upper()} "
          f"(neg_mean_absolute_error; also RMSE and R² recorded)")
    print("\nSearch space. 'model__alpha' = step name 'model', two underscores, then the parameter; the search swaps the step itself:")
    for g in S["grid"]:
        print(f"  {g['model']:32s} {g['hyper_parameters']}  -> {g['candidates']} candidates")
    pipe = pl.build_pipeline(ft.feature_columns(_data()[0]))
    try:
        pipe.set_params(alpha=1.0)                                       # what happens WITHOUT the step prefix?
    except ValueError as exc:
        print(f"\nWithout the prefix: pipe.set_params(alpha=1.0) -> ValueError: {str(exc).splitlines()[0][:95]}…")
    pipe.set_params(model__alpha=1.0)
    print("With the prefix   : pipe.set_params(model__alpha=1.0) works, because the Pipeline routes it to the step named 'model'.")
    print(f"\nTotal: {S['n_candidates']} candidates x {S['cv']['n_splits']} folds = {S['n_fits']} fits, plus 1 final refit on all training rows = {S['n_fits_with_refit']}")
    print("\nFolds (each trains on the past, validates on the next block):")
    print(pd.DataFrame(S["cv"]["folds"]).to_string(index=False))
    print(f"\nBEST: {S['best_model']}  {S['best_params'] or '(default settings)'}")
    print(f"Best CV MAE {S['best_cv_mae']:.2f} ± {S['best_cv_mae_std']:.2f} µg/m³   (RMSE {S['best_cv_rmse']:.2f}, R² {S['best_cv_r2']:.3f})")
    print("\nTop 5 candidates:")
    print(pd.read_csv(config.CV_RESULTS_PATH).head(5)[["rank", "model", "params", "mean_cv_mae", "std_cv_mae"]].to_string(index=False))


# ------------------------------------------------------------------------------------------------ 4
def demo_test() -> None:
    print("\n=== 4. Held-out test evaluation ===")
    R = _report()
    T, S = R["test"], R["search"]
    print(f"Test MAE {T['mae']:.2f}   RMSE {T['rmse']:.2f}   R² {T['r2']:.3f}   on {T['rows']:,} later hours never used for any choice")
    for name, m in R["baselines"].items():
        print(f"  baseline {name:26s} MAE {m['mae']:.2f}")
    print(f"  improvement over persistence: {R['improvement_vs_persistence_pct']:+.1f}%")
    print("\nResiduals (actual − predicted):")
    print(f"  on average the forecast is off by {T['mae']:.1f} µg/m³ ({T['mae_pct_of_mean']}% of the mean PM2.5); bias {T['bias']:+.2f} "
          f"({'under' if T['bias'] > 0 else 'over'}-predicts slightly); {T['share_within_tol']}% of forecasts are within ±{T['tolerance']:.0f} µg/m³")
    print(f"\nCV vs test: CV MAE {S['best_cv_mae']:.2f} (train-fold MAE {S['best_train_mae']:.2f}) vs test MAE {T['mae']:.2f}, gap {T['mae'] - S['best_cv_mae']:+.2f}")
    gap = T["mae"] - S["best_cv_mae"]
    if gap < -0.05 * S["best_cv_mae"]:
        print("  Test is BETTER than CV: fine. The early expanding-window folds train on little data (pessimistic CV), or the test weeks were easier.")
    elif gap > 0.10 * S["best_cv_mae"]:
        print("  Test is clearly WORSE than CV: signs of over-fitting to the CV folds, or the pollution pattern changed over time.")
    else:
        print("  Small gap: the model generalises. (CV picked the winner, so a slightly worse test score than CV is the usual direction.)")
    print("\nHow often was the test set used? The model was selected and scored ONCE: best.predict(X_test) in ml/train.py, after the search finished.")
    print("Baselines, per-city MAE and permutation importance read the same test rows afterwards, only to REPORT; none of them changed any choice.")


# ------------------------------------------------------------------------------------------------ 5
def demo_saved() -> None:
    print("\n=== 5. Saved model ===")
    model = joblib.load(config.MODEL_PATH)                                 # the whole Pipeline: preprocessing + model
    R = _report()
    print(f"Loaded {config.MODEL_PATH.name}: {type(model).__name__} with steps {[n for n, _ in model.steps]} ({type(model.named_steps['model']).__name__})")
    print(f"scikit-learn now {sklearn.__version__} | trained with {R['versions']['scikit-learn']}  "
          f"({'same' if sklearn.__version__ == R['versions']['scikit-learn'] else 'DIFFERENT, retrain or install requirements-lock.txt'})")

    clean = pd.read_csv(config.PROCESSED_PATH, parse_dates=["timestamp", "date"])
    row = predict.latest_rows(clean).iloc[0]
    cols = ft.all_feature_names(pd.DataFrame([row]))
    new_row = pd.DataFrame([{c: row[c] for c in cols}])                       # ONE new row with raw, un-scaled values
    print(f"\nOne new row ({row['city']}, {row['timestamp']:%d %b %H:%M}), raw values straight from the data:")
    print(new_row.T.rename(columns={0: "value"}).head(12).to_string())
    print(f"  ... ({len(cols)} columns in total)")
    p1 = float(model.predict(new_row)[0])
    new_row2 = new_row.assign(wind_speed=25.0)
    p2 = float(model.predict(new_row2)[0])
    print(f"\nPredicted PM2.5 in {config.HORIZON_HOURS} h: {p1:.1f} µg/m³   | same row with wind_speed = 25 km/h: {p2:.1f} µg/m³")
    print("No scaler or encoder is applied by hand: they are inside the saved Pipeline.")

    print(f"\nSeeds: random_state = {R['seed']['random_state']} in {R['seed']['used_by']}")
    print("Same data + same seed = same model, so results can be reproduced.")
    print("requirements.txt lists the libraries; requirements-lock.txt pins the exact versions. A .joblib file is only guaranteed to load")
    print("with the scikit-learn version that saved it, so the versions are recorded in reports/ml_report.json.")


if __name__ == "__main__":
    demos = {"problem": demo_problem, "preprocess": demo_preprocess, "search": demo_search, "test": demo_test, "saved": demo_saved}
    chosen = sys.argv[1:] or list(demos)
    for name in chosen:
        if name not in demos:
            sys.exit(f"Unknown demo '{name}'. Choose from: {', '.join(demos)}")
        demos[name]()
