# Project 2 (scikit-learn ML pipeline): viva guide

Marking: **5 parts × 1 mark**. Each part is 1 (show it running and answer without help), 0.5 (partly correct, or correct after a hint)
or 0 (cannot show or explain). Marks are individual and **any group member can be asked about any part**.
Everything below is run from a fresh terminal in the project folder:

```bash
pip install -r requirements.txt          # or requirements-lock.txt for the exact versions
python etl/etl_pipeline.py               # Phase 01: creates data/processed/cleaned_dataset.csv
python ml/train.py                       # Phase 02: search + test + saves the model
python viva_demo_ml.py                   # one live demo per rubric part (or: problem / preprocess / search / test / saved)
streamlit run streamlit_app.py           # pages: ML pipeline, Model results, Forecast
```

## Read this first: our task is regression, the rubric wording is classification-flavoured
The rubric mentions class balance, `stratify`, accuracy, a confusion matrix and `model__C`. It also allows "residuals",
so regression is accepted, but you must say clearly **why** each classification word does not apply literally:

| Rubric word | Our answer |
|---|---|
| class balance | the target is a continuous number, so there are no classes. We show its distribution and the share of hours per AQI category (ML pipeline page, `viva_demo_ml.py problem`) |
| `random_state` + `stratify` | those belong to a *random* split of class labels. Our split is chronological and deterministic, so it needs neither. A live demo shows a random stratified split is the more optimistic one for a flexible model |
| accuracy | undefined for a continuous target. We use MAE (µg/m³), plus RMSE and R² |
| confusion matrix | we use residuals (actual − predicted): histogram, bias, share within ±10 µg/m³ |
| `model__C` | our parameter is `model__alpha` (Ridge), `model__max_depth`, … same idea: `step__param` |

## Part 1: Problem and data split
**Rubric:** state the target, task type and class balance; explain why the test set is split off first with `random_state` and `stratify`; name the baseline score.
**Show:** `python viva_demo_ml.py problem`, or the ML pipeline page (target card, baselines card, split dates).
**Say:**
- Target `target_pm2_5_24h` = PM2.5 of the same city 24 hours later. Task: **regression**.
- Balance = distribution of PM2.5 and share of hours per AQI category; train and test are similar, so the test is representative.
- The test set is split off **first**, before any fitting, so no decision (imputer medians, scaler means, model choice, hyper-parameters) can use test rows.
- Chronological hold-out: the last 20 % of the time line is the test set, with a 24-hour gap because a training row's target is 24 h ahead.
  No `random_state`/`stratify`: neighbouring hours are almost identical, a random split would put them on both sides and flatter the score.
- Baselines: *training mean* and *persistence* ("PM2.5 in 24 h = PM2.5 now"). Persistence is the one to beat. Know its MAE.

## Part 2: Preprocessing in the Pipeline
**Rubric:** walk through the ColumnTransformer steps and explain how keeping them inside the Pipeline prevents leakage.
**Show:** `python viva_demo_ml.py preprocess`, or the pipeline diagram on the ML pipeline page; open `ml/pipeline.py`.
**Say:**
- `Pipeline([preprocess, model])`. `preprocess` is a `ColumnTransformer` with three branches:
  numeric (`SimpleImputer(median)` → `StandardScaler`), cyclical (`CyclicalEncoder`: hour and wind direction → sin/cos), categorical (`SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")` for city).
- Leakage: if the scaler were fitted on all data first, its mean would contain validation/test rows. Inside a Pipeline, `GridSearchCV` re-fits **everything** on each training fold only. The demo prints train-only mean vs all-rows mean.
- Lag features and the target are built before the split but only shift values in time; they learn nothing from the data.

## Part 3: Cross-validated search
**Rubric:** explain the search space, `step__param` names, number of folds, scoring metric and total fits; state the best parameters and CV score.
**Show:** `python viva_demo_ml.py search`, or the search-space and folds tables on the ML pipeline page; `reports/cv_results.csv`.
**Say:**
- `GridSearchCV` over three model families in one grid: Ridge (`model__alpha`), RandomForest (`model__n_estimators`, `model__max_depth`, `model__min_samples_leaf`), HistGradientBoosting (`model__learning_rate`, `model__max_iter`, `model__max_depth`).
- `model__alpha` = pipeline step named `model`, two underscores, parameter. The search can even swap the `model` step itself. The demo shows `set_params(alpha=…)` failing and `set_params(model__alpha=…)` working.
- `TimeSeriesSplit` with 5 folds (expanding window, each fold validates on a later block, with a gap). Scoring: negative MAE (also RMSE and R² recorded); `refit="mae"`.
- Total fits = candidates × folds = **16 × 5 = 80**, plus 1 final refit on all training rows = 81. (With `--fast`: 4 × 5 = 20.)
- Best parameters and best CV MAE (± std) are in the report. Know them by heart.

## Part 4: Held-out test evaluation
**Rubric:** explain why the test set is used once; interpret the metric and confusion matrix or residuals; explain the gap between CV and test score.
**Show:** `python viva_demo_ml.py test`, or the Model results page (KPI row, residual histogram, actual vs predicted).
**Say:**
- Used **once**: `best.predict(X_test)` in `ml/train.py`, after the search finished. Baselines, per-city MAE and permutation importance read the same rows afterwards only for reporting; they changed no decision.
- MAE in words: "a 24-hour forecast is off by X µg/m³ on average (Y % of the mean)"; share within ±10 µg/m³; bias = mean residual (positive = under-predicts); R² = share of variance explained.
- Compare with persistence: the improvement in percent is on the Model results page.
- CV vs test: CV picked the winner so it can be slightly optimistic; a similar test score = generalises; much worse = over-fitting or the pattern changed over time; better = early expanding-window folds train on little data, or an easier test period.

## Part 5: Saved model
**Rubric:** reload the saved Pipeline with joblib and predict one new row live; explain seeds and `requirements.txt`.
**Show:** `python viva_demo_ml.py saved` (loads with `joblib.load`, shows one raw row, predicts, changes `wind_speed`, predicts again), or the Forecast page.
**Say:**
- One file holds the **whole** pipeline, so a raw row goes in and a forecast comes out; no manual scaling.
- Seed: `random_state = 42` in RandomForest, HistGradientBoosting, RandomizedSearchCV and permutation importance. Same data + same seed = same model. Ridge and the chronological split are deterministic.
- `requirements.txt` lists the libraries; `requirements-lock.txt` pins exact versions. A `.joblib` file is only guaranteed to load with the scikit-learn version that saved it; the versions are stored in `reports/ml_report.json` and `load_model()` warns on a mismatch.

## The 8 sample questions
1. **Target, classification or regression, class balance?** `target_pm2_5_24h`, regression. No classes; the distribution and AQI-category shares are balanced between train and test (see Part 1).
2. **Why must the scaler sit inside the Pipeline? What leaks if not?** The scaler's mean/std would include validation and test rows, so the model would indirectly see the data it is judged on (data leakage). Inside the Pipeline each CV fold fits it on its own training rows.
3. **Why `model__alpha` and not `alpha`?** The search is given the whole Pipeline, which does not have an `alpha`; `step__param` routes it to the step called `model`. Without the prefix scikit-learn raises "Invalid parameter".
4. **How many models were trained in total?** 16 candidates × 5 folds = 80 fits, +1 refit of the winner on all training rows.
5. **Why this scoring metric over accuracy?** Accuracy needs class labels; the target is continuous. MAE is in µg/m³, easy to explain and not dominated by spikes (RMSE and R² are reported too).
6. **CV and test differ. What does the gap tell you?** See Part 4: small gap = generalises; large = over-fitting or a change over time.
7. **When did you first touch the test set, and how many times?** After the search had finished and the winner was refit; once for the model score. Reports (baselines, importance) used the same rows afterwards, with no influence on any choice.
8. **Load your saved Pipeline and predict one new row now.** `python viva_demo_ml.py saved`, or:
   ```python
   import joblib, pandas as pd
   model = joblib.load("models/best_model.joblib")
   model.predict(pd.DataFrame([{...one row of raw columns...}]))
   ```

## Your numbers (fill in after `python ml/train.py`, then learn them)
| Item | Value |
|---|---|
| Rows: cleaned CSV → with target → train / test | |
| Persistence baseline MAE / training-mean MAE | |
| Best model and parameters | |
| Best CV MAE (± std) | |
| Test MAE / RMSE / R² | |
| Improvement over persistence | |
| Total fits | |

## Project description (paste-ready)
**Problem.** Predict PM2.5 (µg/m³) 24 hours ahead for 10 Pakistani cities (regression), so a forecast can sit next to the current reading.
**Data.** The cleaned dataset from our Phase 01 ETL: hourly pollutants and weather from the OpenWeather / Open-Meteo APIs, validated with Pydantic.
**Build.** Features (PM2.5 lags, 24-hour mean, hour, wind direction, city, pollutants, weather) → one scikit-learn `Pipeline` (`ColumnTransformer` + model) →
`GridSearchCV` with `TimeSeriesSplit` over Ridge, RandomForest and HistGradientBoosting → one evaluation on a chronological held-out test set, against training-mean and persistence baselines →
saved with joblib → Streamlit pages for the pipeline, the results and a live forecast with a what-if tool.

## Day-before checklist
- Fresh terminal: the five commands at the top run end to end on your laptop; `models/best_model.joblib` and `reports/` exist.
- `python viva_demo_ml.py` runs without errors and you can explain each printed line.
- You can open `ml/features.py`, `ml/pipeline.py`, `ml/train.py`, `ml/evaluate.py`, `ml/predict.py` and explain every function, including parts a teammate wrote.
- The numbers table above is filled in and memorised.
- `.env` (API key) is **not** committed and `.env.example` is blank.
