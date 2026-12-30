# Pakistan Air Quality and Weather

Hourly air-quality and weather analysis for 10 Pakistani cities, with a **24-hour-ahead PM2.5 forecast** built two ways (scikit-learn and PyTorch) and shown in one Streamlit dashboard.

| Phase | What it does | Main tools |
|---|---|---|
| 01: Data and EDA | Extracts from APIs, cleans, validates, loads and explores the data | pandas, Pydantic, SQLite |
| 02: Machine learning | Forecasts PM2.5 with a leakage-safe pipeline and cross-validated search | scikit-learn, joblib |
| 03: Deep learning | Same forecast with a neural network, tuning and experiment tracking | PyTorch, Optuna, MLflow |

**Cities:** Lahore, Karachi, Islamabad, Rawalpindi, Faisalabad, Multan, Peshawar, Quetta, Rahim Yar Khan, Sialkot.

## Contents
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Results](#results)
- [Dashboard](#dashboard)
- [Phase 01: ETL and EDA](#phase-01-etl-and-eda)
- [Phase 02: scikit-learn](#phase-02-scikit-learn)
- [Phase 03: PyTorch and MLflow](#phase-03-pytorch-and-mlflow)
- [Configuration](#configuration)
- [Tests and demos](#tests-and-demos)
- [Project structure](#project-structure)
- [Data dictionary](#data-dictionary)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Data sources and licence](#data-sources-and-licence)

## Quick start

Python **3.12 or 3.13** is recommended.

```bash
python -m venv venv
venv\Scripts\activate                  # Windows   (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt        # Phases 01 and 02

python etl/etl_pipeline.py             # 1. build the dataset
python ml/train.py                     # 2. train the scikit-learn model
streamlit run streamlit_app.py         # 3. open the dashboard
```

No API key is required: without one, the project uses the keyless Open-Meteo APIs.

For Phase 03, install the extra packages and train the network:

```bash
pip install -r requirements-dl.txt     # PyTorch, Optuna, MLflow, matplotlib
python dl/run.py                       # baseline + tuning + final model
python mlflow_ui.py                    # second terminal: http://127.0.0.1:5000
```

Phases 01 and 02 work without the Phase 03 packages.

## How it works

```mermaid
flowchart TD
    A[OpenWeather air pollution<br/>optional free key] --> E[Extract]
    B[Open-Meteo<br/>weather and air quality] --> E
    E --> R[(api_raw.csv)]
    E --> T[Clean and validate<br/>pandas + Pydantic]
    T -->|rejected rows| Q[(rejected_records.csv)]
    T --> C[(cleaned_dataset.csv<br/>+ SQLite)]
    C --> EDA[EDA]
    C --> F[Lag features<br/>+ 24 h target]
    F --> ML[scikit-learn pipeline<br/>time-series cross-validation]
    F --> DL[PyTorch network<br/>Optuna tuning]
    DL --> MF[(MLflow)]
    EDA --> S[Streamlit dashboard]
    ML --> S
    MF --> S
```

## Results

**The task:** from what is known at hour *t*, predict PM2.5 (µg/m³) at hour *t + 24* for each city. Both models are scored on the same 2,870 held-out rows (6 to 18 December 2026).

| Forecast | Test MAE | Test RMSE | Test R² |
|---|---|---|---|
| **scikit-learn (Ridge, alpha = 100)** | **24.01** | **36.47** | **0.479** |
| PyTorch network | 25.29 | 40.01 | 0.373 |
| Persistence ("tomorrow = now") | 26.46 | 42.00 | 0.309 |

Lower MAE and RMSE are better; higher R² is better.

- Ridge improves on persistence by 9.3% (MAE); the network by 4.4%.
- The PyTorch figures come from a **short run (4 trials, up to 15 epochs)**, not the default 20 trials and 60 epochs. Its best epoch was the first one.
- Error differs widely by city. For Ridge, MAE ranges from about 11 in Karachi to 57 in Faisalabad.

These numbers are from the saved reports (data fetched 19 December 2026). They will change when you fetch new data or retrain.

## Dashboard

| Page | What you see |
|---|---|
| Overview | Headline figures for the dataset |
| ETL pipeline | Each extract, transform and load step, with row counts |
| EDA | Five key questions, correlations, distributions and a custom query tool |
| Air quality, Weather, Cities | Trends and city comparisons |
| Data | The cleaned records |
| ML pipeline | Features, split, search space and a **Train now** button |
| Model results | Cross-validation and held-out test results |
| Forecast | 24-hour forecasts from both models, CSV download and a what-if tool |
| DL pipeline | Data splits, tensor shapes, training loop and a **Train now** button |
| Tuning & MLflow | Search space, trials, runs and loading the logged model |
| DL results | Test score, loss curves and overfitting |
| About | Project information |

The sidebar has city, date and pollutant filters on the exploration pages. **Appearance** offers six colour themes (Ocean, Forest, Sunset, Violet, Rose, Slate) and Auto, Light or Dark mode. A theme can also be set in the link: `http://localhost:8501/?theme=Forest`.

If no processed data exists, the dashboard runs the ETL pipeline itself on first launch.

## Phase 01: ETL and EDA

- **Extract:** shared HTTP layer with timeouts, retries, status-code handling and API-key redaction.
- **Transform:** removes duplicates, fixes types, fills missing values (per-city interpolation, then median), adds calendar features and AQI, and reports outliers.
- **Validate:** a Pydantic model checks every row. Failed rows are saved with the reason and do not stop the run.
- **Load:** writes a CSV and a SQLite table, both replaced on each run, so reruns do not create duplicates.

```bash
python etl/etl_pipeline.py                              # live API data (60 days by default)
python etl/etl_pipeline.py --past-days 30               # 1 to 92 days
python etl/etl_pipeline.py --air-provider open-meteo    # keyless provider
python etl/etl_pipeline.py --source saved               # reuse data/raw/api_raw.csv, offline
python etl/etl_pipeline.py --source csv --input my.csv  # your own CSV
```

If the API is unreachable, the pipeline falls back to the saved raw copy and records this in the report. A wrong or missing OpenWeather key, when that provider is selected, stops the run with a message.

**Design choices:** outliers are kept because pollution spikes are real events; AQI is derived from PM2.5 only (US EPA breakpoints, 2024 revision).

## Phase 02: scikit-learn

**Inputs:** current pollutants and weather, PM2.5 from 1, 3, 6, 12 and 24 hours earlier, the 24-hour mean, hour, wind direction, weekend flag and city.

**Pipeline:** a `ColumnTransformer` (median imputation and scaling for numbers, sin/cos encoding for hour and wind direction, one-hot for city) followed by the model.

**Search:** Ridge, RandomForest and HistGradientBoosting; 16 candidates × 5 `TimeSeriesSplit` folds. The winner is chosen by MAE.

**No leakage:** the last 20% of the time line is held out, a 24-hour gap separates it from training, lags use only the past, preprocessing is fitted inside each fold, and `aqi` is not an input.

```bash
python ml/train.py                              # full grid (80 fits, a few minutes)
python ml/train.py --fast                       # small grid
python ml/train.py --search random --n-iter 10  # randomised search
```

Other options: `--test-fraction`, `--cv-splits`.

**Outputs:** `models/best_model.joblib`, `reports/ml_report.json`, `reports/cv_results.csv`, `data/processed/test_predictions.csv`.

## Phase 03: PyTorch and MLflow

**Model:** a multi-layer perceptron with a city embedding. It predicts the **change** in PM2.5 over 24 hours and adds it to the current value. Scaling and angle encoding are inside the model, so it accepts raw features.

**Splits:** chronological train, validation and test. The test hours match Phase 02.

**Training:** Huber loss, AdamW, learning-rate reduction on plateau, early stopping with best-weights restore.

**Tuning:** Optuna (TPE sampler, median pruner) over learning rate, weight decay, dropout, number of layers, hidden size, batch size and city embedding size. Validation data selects the settings; the test set is used only for the final model.

**Tracking:** MLflow records a `baseline-overfit` run (no protection, to show overfitting), a `tuning` run with nested trials, and a `final-best` run, with parameters, metrics, plots and models.

```bash
python dl/run.py                                # 20 trials, up to 60 epochs
python dl/run.py --fast                         # 4 trials, 15 epochs
python dl/run.py --trials 30 --max-epochs 80
python dl/run.py --skip-baseline
python mlflow_ui.py --port 5001                 # MLflow UI on another port
```

Other option: `--patience`.

**Outputs:** `mlflow.db`, `mlartifacts/`, `reports/dl_report.json`, `reports/dl_trials.csv`, `data/processed/dl_test_predictions.csv`.

**Load the trained model:**

```python
import mlflow
import config

mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
model = mlflow.pytorch.load_model("runs:/<run_id>/model")
pm25 = model.predict_pm25(x_num, x_cyc, city)   # raw feature tensors in, µg/m³ out
```

The model is saved in pickle format, which can run code when loaded. Only load models you trained or trust.

## Configuration

An OpenWeather key is optional. To use one:

1. Create a free account at <https://home.openweathermap.org/users/sign_up>.
2. Copy your key from <https://home.openweathermap.org/api_keys>.
3. Copy `.env.example` to `.env` and set `OPENWEATHER_API_KEY=your_key_here`.
4. Check it with `python etl/openweather_client.py`. A new key can take about 2 hours to activate.

| Variable | Values | Default |
|---|---|---|
| `OPENWEATHER_API_KEY` | your key | empty |
| `AIR_PROVIDER` | `auto`, `openweather`, `open-meteo` | `auto` |
| `PAST_DAYS` | 1 to 92 | 60 |

Never commit `.env`. Keep only a placeholder in `.env.example`. Model and training settings are in `config.py`.

## Tests and demos

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests
```

The tests cover ETL, API errors and key handling, the machine-learning pipeline and the deep-learning code. Phase 03 tests are skipped if its packages are not installed.

| Demo | Command | Parts |
|---|---|---|
| Phase 01 | `python viva_demo.py` | validation, rerun, EDA |
| Phase 02 | `python viva_demo_ml.py <part>` | `problem`, `preprocess`, `search`, `test`, `saved` |
| Phase 03 | `python viva_demo_dl.py <part>` | `data`, `model`, `loop`, `tuning`, `mlflow`, `results` |

Viva guides: [VIVA_PHASE2.md](VIVA_PHASE2.md) and [VIVA_PHASE3.md](VIVA_PHASE3.md).

## Project structure

```
config.py              settings, paths, cities and model constants
streamlit_app.py       dashboard
mlflow_ui.py           starts the MLflow web UI
etl/
  http_client.py       retries, status codes, key redaction
  openweather_client.py, open_meteo_client.py   API clients
  extract.py           combines providers, reads CSV files
  schema.py            Pydantic validation
  etl_pipeline.py      transform, load and report
eda/analysis.py        statistics and the five key questions
ml/
  features.py          lags, target, cyclical encoder
  pipeline.py          pipeline and search space
  train.py             split, search, test, save
  evaluate.py          metrics, baselines, importance
  predict.py           forecasts and what-if
dl/
  data.py              splits, Dataset, DataLoaders
  model.py             AirQualityNet
  train.py             training loop and early stopping
  tune.py              Optuna study
  tracking.py          MLflow helpers
  run.py               end-to-end Phase 03
  predict.py           forecasts from the logged model
tests/                 pytest suite
assets/logo.svg        dashboard logo
data/, models/, reports/   generated data, model and reports
```

Requirements files: `requirements.txt` (Phases 01 and 02), `requirements-dl.txt` (Phase 03), `requirements-dev.txt` (tests), `requirements-lock.txt` (exact versions for Phases 01 and 02).

## Data dictionary

| Group | Columns |
|---|---|
| Identifiers | `timestamp`, `date`, `city`, `latitude`, `longitude` |
| Pollutants (µg/m³) | `pm2_5`, `pm10`, `carbon_monoxide`, `nitrogen_dioxide`, `sulphur_dioxide`, `ozone`; `nitrogen_monoxide` and `ammonia` (OpenWeather only); `dust` (Open-Meteo only) |
| Weather | `temperature` (°C), `humidity` (%), `precipitation` (mm), `wind_speed` (km/h), `wind_direction` (°), `pressure` (hPa) |
| Derived | `aqi`, `aqi_category`, `year`, `month`, `month_name`, `day`, `week`, `day_of_week`, `hour`, `is_weekend`, `season` |

## Troubleshooting

| Problem | What to do |
|---|---|
| PowerShell says running scripts is disabled | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again |
| No matching distribution found for `torch` | Use a Python 3.12 environment |
| HTTP 401 from OpenWeather | Check the key, or wait if it is new; or set `AIR_PROVIDER=open-meteo` |
| Saved `.joblib` model fails to load | `pip install -r requirements-lock.txt`, or retrain with `python ml/train.py` |
| MLflow model cannot be found, or paths point to another computer | Delete or rename `mlflow.db` and `mlartifacts/`, then run `python dl/run.py`. This removes the old run history |

## Limitations

- Air-quality values are model estimates (CAMS-based), not ground-station readings.
- The data covers about two months, so the models have seen only part of one season.
- Forecast scores are indicative and may not hold in other seasons.
- This is an educational project, not an official air-quality forecast.

## Data sources and licence

- Air quality: [OpenWeather](https://openweathermap.org/api/air-pollution) (ODbL) or [Open-Meteo](https://open-meteo.com) (CC BY 4.0)
- Weather: [Open-Meteo](https://open-meteo.com) (CC BY 4.0)
- Code: MIT, see [LICENSE](LICENSE)
