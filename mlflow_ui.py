"""
Start the MLflow web UI for this project (the viva asks you to open it and compare runs).

    python mlflow_ui.py                 # then open http://127.0.0.1:5000
    python mlflow_ui.py --port 5001

It reads the same store the training code writes to: mlflow.db (runs, parameters, metrics) and mlartifacts/ (files, model).
Stop it with Ctrl+C. Train first with: python dl/run.py
"""
import argparse
import subprocess
import sys

import config

ap = argparse.ArgumentParser(description="Open the MLflow UI for the project")
ap.add_argument("--port", type=int, default=5000)
args = ap.parse_args()
if not config.MLFLOW_DB.exists():
    sys.exit("No MLflow database yet. Train first: python dl/run.py")
print(f"MLflow UI -> http://127.0.0.1:{args.port}   (experiment: {config.MLFLOW_EXPERIMENT}; stop with Ctrl+C)")
subprocess.run([sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", config.MLFLOW_TRACKING_URI,
                "--host", "127.0.0.1", "--port", str(args.port)])
