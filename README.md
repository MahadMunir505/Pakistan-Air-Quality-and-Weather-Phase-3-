# Pakistan Air Quality and Weather — Phase 01 + Phase 02 + Phase 03

![tests](https://github.com/MahadMunir505/Pakistan-Air-Quality-and-Weather/actions/workflows/ci.yml/badge.svg)

**Phase 01: ETL pipeline and structured exploratory data analysis (EDA)** for hourly air-quality and weather data of
10 Pakistani cities. **Phase 02: an end-to-end scikit-learn pipeline** that forecasts PM2.5 24 hours ahead, with
cross-validated hyper-parameter search and a held-out test set. Everything is presented in one interactive Streamlit
dashboard in a kinetic-typography style with six accent colours and light, dark or automatic mode.
**Phase 03: a PyTorch network** for the same forecast, with Optuna hyper-parameter tuning and **MLflow** experiment tracking.

Scope: Phases 01, 02 and 03 (one repository, one dashboard).

## Phase-01 requirements and where they are met
| Requirement | Implementation |
|---|---|
| Extract from an API | `etl/openweather_client.py` (air pollution, **free API key**), `etl/open_meteo_client.py` (weather, keyless), shared `etl/http_client.py` with timeouts, retries and status-code handling (200, 401/403, 429, 5xx, other 4xx) |
| API key kept out of the code | `config.py` `Settings` (**pydantic-settings**) reads `OPENWEATHER_API_KEY` from `.env`; `SecretStr`; `.env` is git-ignored; key is redacted from every error message |
| Transform with pandas | `etl/etl_pipeline.py`: duplicates, types, missing values (per-city interpolation then median), calendar features, AQI, outlier analysis; row counts before and after |
| Validate with Pydantic | `etl/schema.py` `AirQualityRecord` with `Field` constraints; bad rows are quarantined with the reason in `rejected_records.csv`, the pipeline never crashes on them |
| Load | cleaned CSV (`to_csv(index=False)`, overwritten each run) and a SQLite table; reloaded with `read_csv` to prove 0 duplicate keys |
| Structured EDA | `eda/analysis.py`: five questions, each with a plot and a finding computed from the data; correlation, distributions, an "ask your own question" tool |
| Reproducible and tested | `pytest` suite (no internet or key needed), GitHub Actions CI, `viva_demo.py` |

## Phase-02 requirements and where they are met
**Problem.** From what is known at hour *t* (pollutants, weather, recent PM2.5, hour of day, city), predict PM2.5 at hour
*t + 24* for each city (regression). **Data.** The cleaned CSV that Phase 01 writes (`data/processed/cleaned_dataset.csv`).

| Requirement | Implementation |
|---|---|
| Build on Phase 01 | `ml/features.py` reloads Phase 01's cleaned CSV; `ml/predict.py` reuses Phase 01's AQI functions; the dashboard shows both phases |
| End-to-end scikit-learn `Pipeline` | `ml/pipeline.py`: `Pipeline([preprocess, model])`; `preprocess` is a `ColumnTransformer` (imputer + scaler for numbers, sin/cos encoder for hour and wind direction, one-hot for city) |
| Preprocessing and model combined | one fitted object, saved with joblib; raw rows in, forecast out |
| Cross-validated hyper-parameter search | `ml/train.py`: `GridSearchCV` (or `RandomizedSearchCV`) with `TimeSeriesSplit`, comparing Ridge, RandomForest and HistGradientBoosting; scoring MAE, RMSE and R², refit on MAE |
| Evaluated on a held-out test set | chronological split: the last 20 % of the time line is never used for tuning; scored once, next to a training-mean and a persistence baseline (`ml/evaluate.py`) |
| No data leakage | all preprocessing inside the Pipeline (fitted per training fold); lags use only the past; a 24-hour gap separates train and test; `aqi` is not an input |
| Streamlit | pages **ML pipeline**, **Model results** and **Forecast** (with a what-if tool) in `streamlit_app.py` |
| Reproducible and tested | `tests/test_ml.py` (leakage, split, lags, pipeline, saving, forecasting), `viva_demo_ml.py` |

### Run Phase 02
```bash
python etl/etl_pipeline.py          # Phase 01 first (creates data/processed/cleaned_dataset.csv)
python ml/train.py                  # full grid: 16 candidates x 5 folds = 80 fits (a few minutes)
python ml/train.py --fast           # small grid, seconds
python ml/train.py --search random --n-iter 10
streamlit run streamlit_app.py      # open ML pipeline / Model results / Forecast
python viva_demo_ml.py              # live demos for the viva
```
Outputs: `models/best_model.joblib`, `reports/ml_report.json`, `reports/cv_results.csv`, `data/processed/test_predictions.csv`.
You can also train from the **ML pipeline** page with the *Train now* button.

```mermaid
flowchart LR
    C[(cleaned_dataset.csv<br/>Phase 01)] --> F[Features<br/>lags + 24 h target]
    F --> S[Chronological split<br/>train / 24 h gap / test]
    S -->|train| G[GridSearchCV<br/>TimeSeriesSplit<br/>Pipeline: preprocess + model]
    G -->|best pipeline, refit on train| T[One evaluation<br/>on the test set]
    S -->|test| T
    T --> M[(best_model.joblib<br/>ml_report.json)]
    M --> D[Streamlit: results + forecast]
```
See `VIVA_PHASE2.md`: the real Project 2 viva rubric part by part (what to show, what to say), the 8 sample questions with answers and a numbers table to fill in.

| Viva rubric part | Where it lives | Live demo |
|---|---|---|
| 1 Problem and data split | `ml/features.py`, `ml/train.py` `time_split`, ML pipeline page | `python viva_demo_ml.py problem` |
| 2 Preprocessing in the Pipeline | `ml/pipeline.py` | `python viva_demo_ml.py preprocess` |
| 3 Cross-validated search | `ml/train.py` `make_search`, `ml/pipeline.py` `param_grid` | `python viva_demo_ml.py search` |
| 4 Held-out test evaluation | `ml/train.py` `fit_and_evaluate`, `ml/evaluate.py`, Model results page | `python viva_demo_ml.py test` |
| 5 Saved model | `ml/predict.py`, `models/best_model.joblib`, Forecast page | `python viva_demo_ml.py saved` |

`requirements.txt` lists the libraries; `requirements-lock.txt` pins the exact versions this project was developed with.

## Phase-03 requirements and where they are met
**Problem.** The same task as Phase 02 (PM2.5 24 hours ahead, regression, same held-out test hours) with a PyTorch network that predicts the
24-hour **change** from PM2.5 now (so "tomorrow = now" is built in). The viva guide is `VIVA_PHASE3.md`.

| Rubric part | Where |
|---|---|
| **Data and model**: Dataset, DataLoader, splits; tensor shapes through the `nn.Module`; loss function | `dl/data.py` (chronological splits, `AirQualityDataset`, `DataLoader`s), `dl/model.py` (`AirQualityNet`, `trace_shapes` with forward hooks), `make_loss` in `dl/train.py` (Huber, why); DL pipeline page; `viva_demo_dl.py data` / `model` |
| **Training loop**: zero_grad, forward, loss, backward, step; `eval()` and `no_grad()` | `train_one_epoch`, `evaluate`, `fit` in `dl/train.py` (AdamW, ReduceLROnPlateau, early stopping, best-weights restore); `viva_demo_dl.py loop` |
| **Hyper-parameter tuning**: what, ranges, how many runs, best values | `dl/tune.py`: 7 hyper-parameters, Optuna TPE + MedianPruner, one nested MLflow run per trial; Tuning & MLflow page |
| **MLflow tracking**: UI, compare runs, parameters, metrics, artifacts, load the model and predict | `dl/tracking.py`, `dl/run.py`; runs `baseline-overfit`, `tuning` (+ trials), `final-best`; `python mlflow_ui.py`; `dl/predict.py` (`mlflow.pytorch.load_model`); Tuning & MLflow page |
| **Results**: best test metric; overfitting on the loss curves and what was done | `dl/run.py` writes `reports/dl_report.json`; DL results page (baseline that overfits vs protected final model); `viva_demo_dl.py results` |
| Reproducible and tested | seeds; `tests/test_dl.py` (splits, shapes, eval/no_grad, zero_grad, early stopping, a full MLflow round trip); `viva_demo_dl.py` |

### Setup for Phase 03
PyTorch is a large download and only installs on Python versions it publishes wheels for. **Python 3.12 or 3.13 is the safe choice.**
```bash
pip install -r requirements.txt                            # Phases 01 and 02
pip install -r requirements-dl.txt                         # Phase 03: torch, optuna, mlflow, matplotlib (separate, so a torch problem cannot block the rest)
```
Phases 01 and 02 do not need these packages: if they are missing the dashboard still works and the DL pages show a hint.
If `pip` reports *No matching distribution found for torch* on your Python version, create a second environment with Python 3.12
(`py -3.12 -m venv venv312`, activate it, then run both `pip install -r` commands), or try the CPU build:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

### Run Phase 03
```bash
python etl/etl_pipeline.py          # Phase 01 first
python dl/run.py                    # baseline + 20 Optuna trials + final model + MLflow logging (about a minute on a CPU)
python dl/run.py --fast             # 4 trials, 15 epochs: smoke test
python dl/run.py --trials 30 --max-epochs 80
python mlflow_ui.py                 # MLflow web UI at http://127.0.0.1:5000 (wait about 30 s, leave it running)
streamlit run streamlit_app.py      # DL pipeline / Tuning & MLflow / DL results (you can also train from the DL pipeline page)
python viva_demo_dl.py              # live demos for the viva
```
Outputs: `mlflow.db` (runs, parameters, metrics) and `mlartifacts/` (plots, files, the logged model), `reports/dl_report.json`,
`reports/dl_trials.csv`, `data/processed/dl_test_predictions.csv`. All are generated and git-ignored.

```mermaid
flowchart LR
    C[(cleaned_dataset.csv)] --> F[Phase-02 features]
    F --> S[Chronological splits<br/>train / validation / test]
    S --> D[Dataset + DataLoader]
    D --> B[Baseline run<br/>no protection: overfits]
    D --> T[Optuna tuning<br/>nested MLflow runs]
    T --> M[Final model<br/>early stopping]
    M -->|scored once| X[Test metrics]
    B --> L[(MLflow<br/>mlflow.db + mlartifacts)]
    T --> L
    M --> L
    L --> P[Load logged model<br/>live forecast]
```

## Architecture (Phase 01)
```mermaid
flowchart LR
    A[OpenWeather Air Pollution API<br/>free key from .env] --> E[Extract<br/>etl/extract.py]
    B[Open-Meteo Weather API<br/>keyless] --> E
    E -->|raw copy| R[(data/raw/api_raw.csv)]
    E --> T[Transform<br/>pandas]
    T --> V[Validate<br/>Pydantic]
    V -->|valid rows| L[Load]
    V -->|rejected + reason| Q[(rejected_records.csv)]
    L --> C[(cleaned_dataset.csv)]
    L --> D[(SQLite air_quality.db)]
    C --> S[Streamlit dashboard + EDA]
```

## Get your free API key (OpenWeather)
1. Create a free account at <https://home.openweathermap.org/users/sign_up> and confirm your e-mail.
2. Open **My API keys** (<https://home.openweathermap.org/api_keys>) and copy the key.
3. `copy .env.example .env` and paste it: `OPENWEATHER_API_KEY=your_key_here`
4. A new key can take up to about 2 hours to activate (HTTP 401 until then).
5. Test it: `python etl/openweather_client.py`

The free plan includes the Air Pollution API (current, forecast and history from 27 Nov 2020) with 60 calls/minute
and 1,000,000 calls/month. Weather history is not free there, so weather comes from Open-Meteo (no key).
Without a key the pipeline automatically uses Open-Meteo's keyless air-quality API (`AIR_PROVIDER=auto`).
Never commit `.env` or share the key.

## Setup and run
Python 3.10 or newer.
```bash
python -m venv venv
venv\Scripts\activate                # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt      # Phases 01 and 02. Phase 03 also needs: pip install -r requirements-dl.txt (see Phase 03 setup)
copy .env.example .env               # then paste your key
python etl/etl_pipeline.py           # live API calls -> data/processed/cleaned_dataset.csv, SQLite, reports/etl_report.json
streamlit run streamlit_app.py       # dashboard; colour theme and mode are in the sidebar under Appearance
```
**Windows PowerShell:** if activation fails with `running scripts is disabled`, run this in the same terminal and activate again:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
venv\Scripts\activate
```

Other pipeline options
```bash
python etl/etl_pipeline.py --past-days 30
python etl/etl_pipeline.py --air-provider open-meteo        # keyless provider
python etl/etl_pipeline.py --source saved                   # reuse data/raw/api_raw.csv, no internet
python etl/etl_pipeline.py --source csv --input path/to/dataset.csv   # a supplied CSV file
```
If the API is unreachable the pipeline falls back to the saved raw copy and records that in the report.
A wrong or missing key stops the run with a clear message instead of hiding the problem.

## Dashboard appearance
The dashboard uses a **kinetic typography** style: type is the interface. Pages open with a huge uppercase headline whose letters
rise in one after another and then ripple gently; hovering a letter makes it swell and take the accent colour. A ticker band scrolls
under the headline, a large outlined page number drifts behind it, KPI numbers pop in and stretch on hover, the step numerals fill
with colour, nav items widen and slide, buttons flood with the accent, and progress bars are striped and moving. Everything else is
calm: paper-and-ink colours, hard-edged boxes, small monospace labels.

Open the sidebar, **Appearance**:
- **Colour theme**: Ocean, Forest, Sunset, Violet, Rose or Slate. The accent colour is used for the active page, key numbers, the
  ticker, buttons, tags and charts. You can also choose it from the link, e.g. `http://localhost:8501/?theme=Forest`.
- **Mode**: Auto (follows Streamlit's own setting, top-right menu > Settings > Theme), Light (ink on paper) or Dark (paper on black).

Fonts: *Anybody* (a variable font whose weight and width can change, used for headlines), *Inter* (text) and *JetBrains Mono*
(labels and numbers), loaded from Google Fonts, so the first load needs an internet connection. Without it the page falls back to
Impact / system fonts and still works; only the width-swelling effect needs the variable font.

Accessibility: all motion is switched off when the operating system is set to "reduce motion", the headline keeps an `aria-label`
so screen readers read it as one phrase, and the decorative ticker is hidden from them. Text on the accent colour and the accent
used as text both stay above 4.5:1 contrast in all six themes and both modes.

Where it lives: colours are `LIGHT`, `DARK` and `build_palette()` at the top of `streamlit_app.py`; all styling and animation is the single
`STATIC_CSS` block next to them; the headline template is `page_header()`. Only appearance is defined there; the pages, data and ML code
do not depend on it. `.streamlit/config.toml` sets matching base colours so there is no flash while the page loads.
The logo in the sidebar is `assets/logo.svg` (the app works without it).

## Tests and demos
```bash
pip install -r requirements-dev.txt
python -m pytest -q tests          # ETL, validation, idempotent load, API errors, key handling, Phase-02 ML tests, Phase-03 DL tests
                                   # (the Phase-03 tests are skipped automatically if PyTorch / MLflow / Optuna are not installed)
python viva_demo.py                # Phase 01: validation / rerun / EDA demos for the viva
python viva_demo_ml.py             # Phase 02: problem / preprocess / search / test / saved demos (one per viva rubric part)
python viva_demo_dl.py             # Phase 03: data / model / loop / tuning / mlflow / results demos (one per viva rubric part)
```

## Project structure
```
config.py                   settings (pydantic-settings), paths, cities, variable metadata
etl/http_client.py          shared HTTP layer: retries, status codes, key redaction
etl/openweather_client.py   air pollution (needs key)
etl/open_meteo_client.py    weather (keyless) and fallback air quality
etl/extract.py              combines providers, reads CSV sources
etl/schema.py               Pydantic model AirQualityRecord + validate_records()
etl/etl_pipeline.py         transform + load + report, command-line entry point
eda/analysis.py             EDA functions and the five key questions
ml/features.py              Phase 02: lag features, 24-hour-ahead target, CyclicalEncoder
ml/pipeline.py              Phase 02: Pipeline(ColumnTransformer -> model) and the hyper-parameter search space
ml/train.py                 Phase 02: time split, GridSearchCV + TimeSeriesSplit, test evaluation, saving
ml/evaluate.py              Phase 02: metrics, baselines, permutation importance
ml/predict.py               Phase 02: load the saved pipeline, 24-hour forecasts, what-if
dl/data.py                  Phase 03: chronological splits, Dataset, DataLoaders, standardisation statistics
dl/model.py                 Phase 03: AirQualityNet (nn.Module), shape tracing
dl/train.py                 Phase 03: loss, training loop, evaluation, early stopping, overfitting summary
dl/tune.py                  Phase 03: Optuna search space and study (nested MLflow runs)
dl/tracking.py              Phase 03: MLflow set-up, per-epoch logging, loss plot, model logging, run tables
dl/run.py                   Phase 03: baseline + tuning + final model + report (command-line entry point)
dl/predict.py               Phase 03: load the model from MLflow and forecast
mlflow_ui.py                starts the MLflow web UI for this project
assets/logo.svg              sidebar logo
streamlit_app.py            themed dashboard (Overview, ETL pipeline, EDA, Air quality, Weather, Cities, Data, ML pipeline, Model results, Forecast,
                            DL pipeline, Tuning & MLflow, DL results, About)
tests/                      pytest suite (test_etl, test_api, test_ml, test_dl)
viva_demo.py                Phase 01 live demos
viva_demo_ml.py             Phase 02 live demos
viva_demo_dl.py             Phase 03 live demos
requirements-dl.txt         Phase 03 packages (PyTorch, Optuna, MLflow, matplotlib)
VIVA_PHASE2.md              Phase 02 project description and viva questions
VIVA_PHASE3.md              Phase 03 project description and viva questions
```

## Data dictionary
Identifiers: `timestamp`, `date`, `city`, `latitude`, `longitude`. Pollutants (µg/m³): `pm2_5`, `pm10`, `carbon_monoxide`,
`nitrogen_dioxide`, `sulphur_dioxide`, `ozone`, plus `nitrogen_monoxide` and `ammonia` (OpenWeather) or `dust` (Open-Meteo).
Weather: `temperature` (°C), `humidity` (%), `precipitation` (mm), `wind_speed` (km/h), `wind_direction` (°), `pressure` (hPa).
Derived: `aqi` and `aqi_category` (from PM2.5, US EPA breakpoints, 2024 revision), `year`, `month`, `month_name`, `day`, `week`,
`day_of_week`, `hour`, `is_weekend`, `season`.

## Design decisions
- **Missing values are imputed before validation**, so a small gap is repaired instead of rejecting a whole row. Physically impossible values are rejected.
- **Outliers are analysed (IQR, Z-score) but kept**: pollution spikes are real events.
- **Idempotent load**: CSV overwritten, SQLite table replaced, rows unique per city and hour.
- **A numeric AQI is derived from PM2.5 only**, so AQI and PM2.5 correlate by construction.

## Limitations
- Air-quality values from both providers are model estimates (CAMS-based), not ground-station readings.
- The APIs give the recent past (Open-Meteo weather: at most 92 days), so seasonal conclusions are limited.
- Row counts change on every run because the window moves; read them from the ETL page or `reports/etl_report.json`.

## Phase-02 design decisions and limitations
- **Chronological split, not random.** A random split lets the model see hours on both sides of a test hour; air quality is autocorrelated, so scores would look better than they are.
- **`TimeSeriesSplit` for cross-validation** for the same reason: every fold validates on a period later than it trains.
- **MAE is the selection metric** because it is in µg/m³ and easy to explain; RMSE and R² are reported too.
- **Baselines.** A forecast is only useful if it beats "the same as now" (persistence). The report shows both.
- **The test set is used once.** The winner is chosen on cross-validation only.
- **Short window.** The APIs provide at most about 3 months, so the model has seen one season and the test period is a few weeks; scores are indicative, not a guarantee for other seasons.
- **City matters a lot** (see permutation importance): cities have very different baseline pollution, and the data is modelled (CAMS), not station readings.

## Phase-03 design decisions and limitations
- **Same test set as Phase 02.** `make_splits` calls the Phase-02 `time_split`, so the two phases are scored on identical hours. Validation is carved from the end of the training period (with a 24-hour gap) and is the only data used to tune and to stop training.
- **The network predicts the change from PM2.5 now.** Persistence is built in; the network learns only the correction, a steadier target that copes better with level shifts between periods.
- **Standardisation and angle encoding live inside the model** (buffers from the training rows), so the logged model takes raw features and no separate scaler can be forgotten.
- **Huber loss**, AdamW, ReduceLROnPlateau, dropout, weight decay and early stopping with best-weights restore are the overfitting protections; the **baseline run** switches all of them off on purpose so the loss curves show what overfitting looks like.
- **One look at the test set.** Optuna scores trials on validation MAE; only the final model is evaluated on test.
- **The model is logged with MLflow's pickle format** (keeps the model's own methods and city mapping). Pickle can run code when loaded, so load only models you trained yourself. MLflow's safer `pt2` export is an alternative for sharing models.
- **Small data, honest scores.** Training covers five to six weeks, so the best epoch is early and the score is close to persistence; results are indicative, not a guarantee for other seasons. The numbers change when the data window moves.
- **Tracking is local** (SQLite and a folder), which is enough for a single laptop; MLflow can point to a server by changing `MLFLOW_TRACKING_URI` in `config.py`.

## Data sources and licences
Air quality: [OpenWeather](https://openweathermap.org/api/air-pollution) (ODbL) or [Open-Meteo](https://open-meteo.com) (CC BY 4.0).
Weather: Open-Meteo.com (CC BY 4.0). Code: MIT (see `LICENSE`).
