"""
Phase 03 viva helper: one short live demo per rubric part. Train first:  python dl/run.py   (or: python dl/run.py --fast)

    python viva_demo_dl.py data       # 1  Dataset, DataLoader, splits, one batch
    python viva_demo_dl.py model      # 1  tensor shapes through the nn.Module, and the loss function
    python viva_demo_dl.py loop       # 2  the five training steps one by one, eval() and no_grad()
    python viva_demo_dl.py tuning     # 3  hyper-parameters tuned, ranges, number of runs, best values
    python viva_demo_dl.py mlflow     # 4  runs, parameters, metrics, artifacts; load the logged model and predict
    python viva_demo_dl.py results    # 5  best test metric and the overfitting story
    python viva_demo_dl.py            # all of them
"""
import json
import sys

import pandas as pd
import torch

import config
from dl import data as dd
from dl import model as dm
from dl import predict as dp
from dl import tracking as tr
from dl import train as dt
from ml import features as ft


def report() -> dict:
    if not config.DL_REPORT_PATH.exists():
        sys.exit("No Phase-03 report yet. Train first: python dl/run.py --fast")
    return json.loads(config.DL_REPORT_PATH.read_text(encoding="utf-8"))


def setup():
    R = report()
    clean = pd.read_csv(config.PROCESSED_PATH, parse_dates=["timestamp", "date"])
    ml = ft.build_ml_dataset(clean)
    splits, info = dd.make_splits(ml)
    groups, c2i = dd.feature_groups(ml), dd.city_index(ml)
    return R, clean, ml, splits, info, groups, c2i


def demo_data() -> None:
    R, _, ml, splits, info, groups, c2i = setup()
    print("\n=== 1 · Data: Dataset, DataLoader and the splits ===")
    print(f"Target: {config.TARGET} (PM2.5 {config.HORIZON_HOURS} h ahead, regression). Features: {len(groups['numeric'])} numeric, "
          f"{len(groups['cyclical'])} angle columns {groups['cyclical']}, city.")
    for name in ("train", "val", "test"):
        d = splits[name]
        print(f"  {name:<5} {len(d):>6,} rows   {d['timestamp'].min():%Y-%m-%d %H:%M} -> {d['timestamp'].max():%Y-%m-%d %H:%M}")
    print(f"  chronological (not random); a {config.HORIZON_HOURS} h gap is dropped before validation and test; "
          f"the test hours are the same as Phase 02.")
    hp = R["final"]["hyperparameters"]
    loaders = dd.make_loaders(splits, groups, c2i, hp["batch_size"])
    ds = loaders["train"].dataset
    print(f"\nDataset: len = {len(ds):,};  ds[0] returns ONE row as tensors:")
    for name, t in zip(("x_num", "x_cyc", "city", "y"), ds[0]):
        print(f"  {name:<6} shape {tuple(t.shape)!s:<8} dtype {str(t.dtype).replace('torch.', '')}")
    batch = next(iter(loaders["train"]))
    print(f"\nDataLoader (batch_size={hp['batch_size']}, shuffle=True for train only): one batch ->")
    for name, t in zip(("x_num", "x_cyc", "city", "y"), batch):
        print(f"  {name:<6} shape {tuple(t.shape)}")
    print(f"  batches per epoch: {len(loaders['train'])}  (last incomplete batch dropped: BatchNorm needs more than one row)")


def demo_model() -> None:
    R, _, ml, splits, info, groups, c2i = setup()
    print("\n=== 1 · Model: one batch through the nn.Module ===")
    hp = R["final"]["hyperparameters"]
    stats = dd.fit_statistics(splits["train"], groups)
    model = dm.build_model(hp, len(groups["numeric"]), len(c2i), stats, tuple(groups["cyclical"]), dd.base_index(groups))
    batch = next(iter(dd.make_loaders(splits, groups, c2i, hp["batch_size"])["val"]))
    batch = tuple(t[:8] for t in batch)                                      # 8 rows keep the printout short
    print(f"{'step':<14}{'layer':<44}{'output shape'}")
    for r in dm.trace_shapes(model, batch):
        print(f"{r['step']:<14}{r['layer']:<44}{tuple(r['shape'])}")
    print(f"\nparameters: {dm.count_parameters(model)}  (B = 8 here)")
    print("\nLoss function: PM2.5 is a continuous number -> regression -> Huber loss on the standardised 24 h change of PM2.5.")
    print(f"{'error (std)':>12}{'MSE':>8}{'MAE':>8}{'Huber':>8}")
    for e in (0.5, 1.0, 3.0, 6.0):
        t, p = torch.tensor([e]), torch.tensor([0.0])
        print(f"{e:>12}{dt.make_loss('mse')(t, p).item():>8.2f}{dt.make_loss('mae')(t, p).item():>8.2f}{dt.make_loss('huber')(t, p).item():>8.2f}")
    print("MSE explodes for big errors (spikes), MAE has a constant gradient, Huber is smooth near 0 and linear for big errors.")


def demo_loop() -> None:
    R, _, ml, splits, info, groups, c2i = setup()
    print("\n=== 2 · Training loop: the five steps on ONE batch ===")
    hp = R["final"]["hyperparameters"]
    dt.set_seed(config.DL_SEED)
    stats = dd.fit_statistics(splits["train"], groups)
    model = dm.build_model(hp, len(groups["numeric"]), len(c2i), stats, tuple(groups["cyclical"]), dd.base_index(groups))
    loaders = dd.make_loaders(splits, groups, c2i, hp["batch_size"])
    x_num, x_cyc, city, y = next(iter(loaders["train"]))
    loss_fn = dt.make_loss()
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    model.train()
    w0 = model.head.weight.detach().clone()
    opt.zero_grad();                                   print("1. optimizer.zero_grad()   gradients cleared")
    pred = model(x_num, x_cyc, city);                  print(f"2. forward                 predictions shape {tuple(pred.shape)}")
    loss = loss_fn(pred, model.standardize_target(y, x_num)); print(f"3. loss                    {loss.item():.4f}")
    loss.backward();                                   print(f"4. loss.backward()         gradient norm of the head weights {model.head.weight.grad.norm():.4f}")
    opt.step();                                        print(f"5. optimizer.step()        head weights changed by {(model.head.weight.detach() - w0).abs().max():.6f} (max)")
    g1 = model.head.weight.grad.clone()
    (loss_fn(model(x_num, x_cyc, city), model.standardize_target(y, x_num))).backward()
    print(f"\nWithout zero_grad the next backward() ADDS to the old gradient: norm {g1.norm():.4f} -> {model.head.weight.grad.norm():.4f}.")
    sample = (x_num[:64], x_cyc[:64], city[:64])
    model.train(); a, b = model(*sample), model(*sample)
    model.eval();  c, d = model(*sample), model(*sample)
    print(f"\ntrain mode: two passes differ (Dropout, BatchNorm batch statistics): max difference {(a - b).abs().max():.4f}")
    print(f"eval mode : two passes identical: max difference {(c - d).abs().max():.4f}")
    with torch.no_grad():
        print(f"torch.no_grad(): output.requires_grad = {model(*sample).requires_grad} (no graph built: less memory, no gradient leak)")
    print(f"normal call    : output.requires_grad = {model(*sample).requires_grad}")


def demo_tuning() -> None:
    R = report()
    T = R["tuning"]
    print("\n=== 3 · Hyper-parameter tuning (Optuna) ===")
    print(f"Sampler {T['sampler']}, pruner {T['pruner']}. Score = {T['objective']}. Fixed: loss {R['model']['loss']}, AdamW, "
          f"max {T['max_epochs']} epochs, patience {T['patience']}.")
    print(f"\n{'hyper-parameter':<16}{'type':<22}{'range':<26}{'best'}")
    for s in T["search_space"]:
        rng = f"{s['range'][0]:g} … {s['range'][1]:g}" if s["kind"] != "choice" else str(s["range"])
        best = T["best_params"][s["name"]]
        print(f"{s['name']:<16}{s['kind']:<22}{rng:<26}{best:.4g}" if isinstance(best, float) else f"{s['name']:<16}{s['kind']:<22}{rng:<26}{best}")
    print(f"\nRuns made: {T['n_trials']} trials ({T['n_complete']} complete, {T['n_pruned']} pruned) + baseline + final = {T['n_trials'] + 3} MLflow runs incl. the parent 'tuning' run.")
    print(f"Best validation MAE: {T['best_val_mae']} µg/m³\n")
    trials = pd.read_csv(config.DL_TRIALS_PATH)
    cols = [c for c in ("trial", "state", "val_mae", "lr", "dropout", "weight_decay", "n_layers", "hidden_size", "best_epoch") if c in trials]
    print(trials[cols].head(5).round(4).to_string(index=False))


def demo_mlflow() -> None:
    import mlflow
    R = report()
    M = R["mlflow"]
    print("\n=== 4 · MLflow tracking ===")
    tr.setup_mlflow()
    print(f"Experiment: {M['experiment']} (id {M['experiment_id']})\nTracking store: mlflow.db   Artifact store: mlartifacts/\nOpen the UI: {M['ui_command']}  ->  {M['ui_url']}\n")
    runs = tr.runs_table(R["pipeline_id"])
    cols = [c for c in ("tags.mlflow.runName", "tags.stage", "status", "params.dropout", "params.lr", "metrics.best_val_mae", "metrics.test_mae") if c in runs]
    table = runs[cols].rename(columns=lambda c: c.split(".")[-1]).head(8)
    for c in ("dropout", "lr", "best_val_mae", "test_mae"):
        if c in table:
            table[c] = pd.to_numeric(table[c], errors="coerce").round(4)
    print(table.to_string(index=False))
    run = runs[runs["run_id"] == M["run_ids"]["final"]].iloc[0]
    print("\nfinal-best: parameters logged ->", sorted(k.replace("params.", "") for k in runs.columns if k.startswith("params.") and pd.notna(run[k])))
    print("final-best: metrics logged    ->", sorted(k.replace("metrics.", "") for k in runs.columns if k.startswith("metrics.") and pd.notna(run[k])))
    print("final-best: artifacts         ->", [a["artifact"] for a in tr.list_artifacts(run["run_id"])], "+ the logged model")
    print(f"\nLoading the logged model: mlflow.pytorch.load_model('{M['load_uri']}')")
    model = dp.load_logged_model(run["run_id"])
    clean = pd.read_csv(config.PROCESSED_PATH, parse_dates=["timestamp", "date"])
    fc = dp.forecast_latest(model, clean)
    print(fc[["city", "pm2_5_now", "pm2_5_forecast", "forecast_category"]].head(3).to_string(index=False))
    print("One live prediction made with the model loaded FROM MLflow.")


def demo_results() -> None:
    R = report()
    F, B, T = R["final"], R["baseline"], R["tuning"]
    t = F["test"]
    print("\n=== 5 · Results ===")
    print(f"Best run (final-best): TEST MAE {t['mae']:.2f} µg/m³, RMSE {t['rmse']:.2f}, R² {t['r2']:.3f} on {t['rows']:,} unseen hours (scored once).")
    print(f"Validation MAE (the tuning score) {T['best_val_mae']:.2f}.  Persistence MAE {F['baselines']['Persistence (PM2.5 now)']['mae']:.2f} "
          f"-> {F['improvement_vs_persistence_pct']:+.1f}% against persistence.")
    if R.get("phase2"):
        print(f"Phase 02 {R['phase2']['model']}: test MAE {R['phase2']['test_mae']:.2f} on the same test hours.")
    if B:
        o = B["overfitting"]
        print(f"\nOVERFITTING (baseline, no protection): validation loss lowest at epoch {o['best_epoch']}, then {o['val_rise_after_best_pct']:+.1f}% by epoch "
              f"{o['epochs_run']} while training loss fell to {o['final_train_loss']}.")
    f = F["overfitting"]
    print(f"FINAL model: lowest validation loss at epoch {f['best_epoch']} of {f['epochs_run']}; early stopping (patience {T['patience']}) + best weights restored.")
    bp = T["best_params"]
    print(f"What we did: dropout {bp['dropout']:g}, weight decay {bp['weight_decay']:.2g}, early stopping, tuned network size "
          f"({bp['n_layers']} x {bp['hidden_size']}; baseline 3 x 256), learning-rate schedule, chronological validation set.")


if __name__ == "__main__":
    demos = {"data": demo_data, "model": demo_model, "loop": demo_loop, "tuning": demo_tuning, "mlflow": demo_mlflow, "results": demo_results}
    for name in sys.argv[1:] or list(demos):
        if name not in demos:
            sys.exit(f"Unknown demo '{name}'. Choose from: {', '.join(demos)}")
        demos[name]()
