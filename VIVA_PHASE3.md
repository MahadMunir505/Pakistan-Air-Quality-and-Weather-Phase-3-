# Project 3 (PyTorch + MLflow): viva guide

Marking: **5 parts × 1 mark**. Each part is 1 (show it running and answer without help), 0.5 (partly correct, or correct only after a hint)
or 0 (cannot show or explain). Marks are individual and **any group member can be asked about any part**.
Run everything from a fresh terminal in the project folder:

```bash
pip install -r requirements.txt
pip install -r requirements-dl.txt  # Phase 03 needs PyTorch, Optuna, MLflow (see README if torch will not install)
python etl/etl_pipeline.py          # Phase 01: data/processed/cleaned_dataset.csv
python ml/train.py --fast           # optional: Phase 02 model, only used for the comparison on the DL results page
python dl/run.py                    # Phase 03: baseline + 20 Optuna trials + final model + MLflow logging (about a minute)
python mlflow_ui.py                 # SECOND terminal, leave it running; wait ~30 s, open http://127.0.0.1:5000
python viva_demo_dl.py              # one live demo per part (or: data / model / loop / tuning / mlflow / results)
streamlit run streamlit_app.py      # pages: DL pipeline, Tuning & MLflow, DL results
```

## Our project in four sentences
We forecast **PM2.5 24 hours ahead** for 10 Pakistani cities (regression), on the same held-out test hours as Phase 02.
A PyTorch network (`dl/model.py`) predicts the **24-hour change** from PM2.5 now, so "tomorrow = now" is built in.
Optuna tunes 7 hyper-parameters (`dl/tune.py`), the best settings are trained with early stopping (`dl/train.py`), and the test set is used once.
Every run, parameter, metric per epoch, plot and the model are tracked in MLflow (`dl/run.py`, `dl/tracking.py`).

## Part 1: Data and model
**Rubric:** explain Dataset, DataLoader and your splits; trace one batch's tensor shapes through the `nn.Module`; justify the loss function.
**Show:** `python viva_demo_dl.py data` and `python viva_demo_dl.py model`, or the DL pipeline page (splits table, shape table, loss chart).
**Say:**
- *Dataset* knows how many rows exist and returns **one** row as tensors `(x_num, x_cyc, city, y)` (`AirQualityDataset` in `dl/data.py`). *DataLoader* asks it for B rows and stacks them into a **batch**; only the training loader shuffles (new order every epoch, seeded). `drop_last=True` because BatchNorm cannot learn statistics from a batch of one row.
- Splits are **chronological**: test = last 20 % of the time line (identical to Phase 02), validation = last 15 % of the rest, train = earlier, with a 24-hour gap before validation and test (a row's target is 24 h in its future). A random split would put almost identical neighbouring hours on both sides and flatter the score. The standardisation statistics come from the **training rows only**.
- *Batch shapes* (B rows): `x_num (B, 19)`, `x_cyc (B, 2)`, `city (B,)`. Through the model: Standardize `(B, 19)` → CyclicEncode (sin, cos) `(B, 4)` → city Embedding `(B, emb)` → Concat `(B, 19 + 4 + emb)` → Linear `(B, hidden)` → BatchNorm → ReLU → Dropout (same shape) → … → head `(B, 1)` → squeeze `(B,)`. The real table is on the DL pipeline page; `trace_shapes` in `dl/model.py` builds it with forward hooks.
- *Loss*: PM2.5 is continuous, so **regression** (cross-entropy does not apply). **Huber**: quadratic for small errors (smooth, like MSE), linear above δ = 1 standard deviation (robust, like MAE). MSE lets a few pollution spikes dominate the gradient; MAE has a constant gradient so the end of training is noisy. Our reported metric is MAE.
- *Why predict the change?* The correction from "now" to "+24 h" is a smaller, steadier target than the raw level and copes better with the level shift between periods. The model adds the change to PM2.5 now, so persistence is built in.
**0.5 trap:** saying "random split" or not knowing what B is; not knowing why Huber.

## Part 2: Training loop
**Rubric:** explain each step (`zero_grad`, forward, loss, backward, step) and why validation uses `model.eval()` and `torch.no_grad()`.
**Show:** `python viva_demo_dl.py loop` (runs the five steps on one real batch and prints what each one does), or the DL pipeline page, section 4 (`dl/train.py`).
**Say:**
- `optimizer.zero_grad()`: PyTorch **adds** new gradients to old ones; without it a step would use the sum of all earlier batches (the demo prints the gradient norm growing, e.g. about 1.6 → 2.4).
- forward → predictions; loss → one number for how wrong the batch was; `loss.backward()` → autograd computes d(loss)/d(weight) for every weight; `optimizer.step()` → AdamW moves each weight a little against its gradient.
- `model.eval()`: **Dropout is switched off** and **BatchNorm uses its running statistics**, so the answer is deterministic (the demo shows two passes identical in eval, different in train). `torch.no_grad()`: no computation graph is built, so less memory, faster, and no gradient can leak into the weights. `model.train()` is switched back on at the start of the next epoch.
- Extras you may be asked: AdamW (Adam with decoupled weight decay); `ReduceLROnPlateau` halves the learning rate when validation loss stalls; early stopping with best-weights restore; seeds make runs repeatable.

## Part 3: Hyper-parameter tuning
**Rubric:** state which hyper-parameters you tuned, their ranges, how many runs you made, and the best values.
**Show:** `python viva_demo_dl.py tuning`, or the Tuning & MLflow page (search-space table with best values, optimisation history, all trials).
**Say:**
- Seven hyper-parameters: `lr` 1e-4…1e-2 (log), `weight_decay` 1e-6…1e-2 (log), `dropout` 0…0.5, `n_layers` 1…3, `hidden_size` {32, 64, 128, 256}, `batch_size` {128, 256, 512}, `city_emb_dim` {2, 4, 8}.
- **20 Optuna trials** (TPE sampler, seeded, with a MedianPruner that stops trials worse than the median); the exact counts of complete and pruned trials are on the page. Score = validation MAE of the best epoch. The **test set is never used** in tuning. MLflow shows 23 runs of one training: baseline, tuning (parent), 20 nested trial runs, final.
- Best values: read them from the table (they change with the data).
- A hyper-parameter is chosen **before** training; a weight is **learned** by training.
**0.5 trap:** not knowing the ranges, or confusing trials with epochs.

## Part 4: MLflow tracking
**Rubric:** open the MLflow UI, compare runs, show logged parameters, metrics and artifacts, and load the logged model to predict live.
**Show:** `python mlflow_ui.py`, then the UI; `python viva_demo_dl.py mlflow`; the Tuning & MLflow page ("Load the model from MLflow and forecast").
**Do in the UI (http://127.0.0.1:5000):** open experiment `air-quality-pm25-pytorch` → tick `baseline-overfit`, `final-best` and a few trials → **Compare** (parameters, metrics, parallel-coordinates) → open `final-best`: Overview (parameters, metrics), **Model metrics** (train_loss and val_loss per epoch), **Artifacts**.
**Say:**
- Logged per run: **parameters** (lr, dropout, weight_decay, layers, units, batch size, seed, loss …), **metrics** (per epoch: train_loss, val_loss, val_mae, lr; final: best_val_mae, test_mae, test_rmse, test_r2 …), **artifacts** (`loss_curves.png`, `history.json`, `test_predictions.csv`, `shape_trace.txt`, `model_architecture.txt`, `data_description.json`, `environment.json`) and the **model** with its input/output signature.
- Where stored: `mlflow.db` (SQLite: runs, parameters, metrics) and `mlartifacts/` (files and the model). Run artifacts live in `mlartifacts/<run_id>/artifacts/`, the model in `mlartifacts/models/m-…/artifacts/`.
- Load and predict: `model = mlflow.pytorch.load_model("runs:/<run_id>/model")` then `model.predict_pm25(x_num, x_cyc, city)`; the standardisation is inside the model, so raw features go in (`dl/predict.py`).
- Why `final-best` is the best run: lowest validation MAE of the tuned settings, retrained with early stopping, and it is the only run scored on the test set. Say it honestly: the choice was made on validation, not on test.
- Trial runs sit under the parent run `tuning` (nested runs).
**0.5 trap:** MLflow UI not running before the viva (start it first, it needs ~30 s); not knowing where the model file is.

## Part 5: Results
**Rubric:** state the best run's test metric and point to overfitting on the loss curves, with what you did about it.
**Every run** (baseline, tuning, every trial, final) has parameters, metrics and a logged model. The DL results and Forecast pages show the **ANN** (the PyTorch network) results as tables; the loss curves stay as charts because the rubric asks to point to overfitting on them.

**Show:** `python viva_demo_dl.py results`, or the DL results page (KPIs, the two loss-curve charts, the table of measures).
**Say:**
- Test MAE (µg/m³), RMSE and R² of `final-best` are the top KPIs, scored **once** on the held-out hours; compare with persistence ("tomorrow = now") and with the Phase-02 model on the same hours.
- **Overfitting** = training loss keeps falling while validation loss turns upward. In the **baseline** run (3 × 256 units, no dropout, no weight decay, no early stopping, 60 epochs) the validation loss is lowest at an early epoch (the number is on the page) and ends clearly higher while the training loss approaches zero: the network memorises the training hours. Point at the minimum on the curve (marked with a dashed line) and the shaded region after it.
- What we did: **dropout**, **weight decay** (AdamW), **early stopping with best-weights restore**, **tuned network size**, **learning-rate schedule**, a **chronological validation set**. The final model's best epoch is early because the data is small (five to six weeks of training hours) and the later period differs from the earlier one: that is a limit of the data, and we say so.
- Be ready for: "your score is close to persistence": yes, 24-hour PM2.5 is strongly tied to now; the point of the phase is the method (honest split, tuning on validation, one test look, tracking), not a record score.

## The 8 sample questions, short answers
1. *Trace one batch…* → shape table above / `viva_demo_dl.py model`.
2. *Why `optimizer.zero_grad()`?* → gradients accumulate; forgetting it adds old gradients to new ones.
3. *`model.eval()` and `torch.no_grad()`?* → Dropout off and BatchNorm running statistics; no graph, no gradient leak, less memory.
4. *Which hyper-parameters, range, how many runs?* → Part 3.
5. *Open MLflow and show your best run. Why best?* → Part 4.
6. *Which artifacts, where stored?* → Part 4 (`mlartifacts/`).
7. *Load the logged model and predict.* → `mlflow.pytorch.load_model("runs:/<id>/model")`; button on the Tuning & MLflow page.
8. *Point to the epoch where overfitting starts.* → the dashed vertical line = epoch of lowest validation loss; everything after it is overfitting (DL results page).

## Facts for the questionnaire (fill in from your own run)
API: OpenWeather Air Pollution (key) + Open-Meteo weather · Dataset: hourly, 10 cities · Libraries: pandas, scikit-learn, PyTorch, Optuna, MLflow, Streamlit, Plotly ·
Model: `AirQualityNet` (MLP with city embedding) · Metrics: MAE (main), RMSE, R² · Hyper-parameters: the 7 above · MLflow runs: baseline, tuning, trial-00…, final-best ·
Numbers to memorise: rows train / validation / test, trainable weights, number of trials (complete / pruned), best epoch, best validation MAE, test MAE, persistence MAE, Phase-02 test MAE.

## Common ways to lose marks
- MLflow UI not running, or runs not found (run `python dl/run.py` first; keep `mlflow.db` and `mlartifacts/` together).
- Cannot say why the test set is untouched during tuning.
- Saying "I tuned on the test set" or quoting the validation score as the final result.
- Not knowing a group member's file (`dl/data.py`, `dl/model.py`, `dl/train.py`, `dl/tune.py`, `dl/tracking.py`, `dl/run.py`, `dl/predict.py`).
- Hard-coded API key anywhere (Phase 01): the key lives only in `.env`.
- Python version: PyTorch must install on your laptop's Python (3.12 or 3.13 is the safe choice).

## Day-before checklist
- Fresh terminal: the commands at the top run end to end; the MLflow UI opens and shows the experiment.
- Take a screenshot of the loss curves and of the MLflow comparison page as a backup.
- Every member can answer the eight sample questions without the guide.
