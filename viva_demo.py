"""
Viva helper — three short live demos that match the rubric.

    python viva_demo.py validation   # show one rejected record and the constraint it broke
    python viva_demo.py rerun        # show that running the pipeline twice adds no duplicates
    python viva_demo.py eda          # reload the CSV and answer a question live with pandas
    python viva_demo.py              # all three
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

import config
from eda import analysis as an
from etl import etl_pipeline as etl
from etl.schema import AirQualityRecord, validate_records


def demo_validation() -> None:
    print("\n=== Pydantic validation: one bad record ===")
    print("Constraints on the model (etl/schema.py):")
    for field in ("humidity", "wind_direction", "pm2_5"):
        print(f"  {field:15s} {AirQualityRecord.model_fields[field].metadata}")
    good = {"timestamp": pd.Timestamp("2026-12-01 08:00"), "city": "Lahore", "latitude": 31.52, "longitude": 74.36,
            "pm10": 140.0, "pm2_5": 95.0, "carbon_monoxide": 700.0, "nitrogen_dioxide": 40.0,
            "sulphur_dioxide": 12.0, "ozone": 55.0, "dust": 20.0, "temperature": 14.0, "humidity": 70.0,
            "precipitation": 0.0, "wind_speed": 6.0, "wind_direction": 180.0, "pressure": 1016.0}
    bad = {**good, "humidity": 150.0}                      # impossible: humidity is a percentage
    valid, rejected, summary = validate_records(pd.DataFrame([good, bad]))
    print(f"\nRows checked: {summary['rows_checked']}  valid: {summary['rows_valid']}  rejected: {summary['rows_rejected']}")
    print("The pipeline did NOT crash. The rejected record:")
    print(rejected[["city", "humidity", "rejection_reason", "failed_constraint"]].to_string(index=False))


def demo_rerun() -> None:
    print("\n=== Rerun: no duplicates ===")
    df = an.load_clean_data()
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "cleaned_dataset.csv"
        for run_no in (1, 2):
            info = etl.load(df, df.iloc[0:0], path=target, rejected_path=Path(tmp) / "rejected.csv", db_path=None)
            print(f"  run {run_no}: file has {info['reloaded_rows']:,} rows, duplicate (city, timestamp) keys: "
                  f"{info['duplicate_keys_after_reload']}")
    print("Same row count both times: to_csv overwrites the file (it never appends) and rows are unique per city and hour.")
    print("index=False stops pandas writing its row numbers as an extra 'Unnamed: 0' column on reload.")


def demo_eda() -> None:
    print("\n=== EDA: reload the CSV and answer a question live ===")
    df = pd.read_csv(config.PROCESSED_PATH, parse_dates=["timestamp", "date"])
    print(f"Reloaded {len(df):,} rows, {df['city'].nunique()} cities.\n")
    print('df.groupby("city")["pm2_5"].mean().sort_values(ascending=False)')
    print(df.groupby("city")["pm2_5"].mean().sort_values(ascending=False).round(1).to_string())
    print('\nWorst hour in Lahore:  df[df.city == "Lahore"].groupby("hour")["pm2_5"].mean().idxmax()')
    print(int(df[df.city == "Lahore"].groupby("hour")["pm2_5"].mean().idxmax()))


if __name__ == "__main__":
    demos = {"validation": demo_validation, "rerun": demo_rerun, "eda": demo_eda}
    chosen = sys.argv[1:] or list(demos)
    for name in chosen:
        if name not in demos:
            sys.exit(f"Unknown demo '{name}'. Choose from: {', '.join(demos)}")
        demos[name]()
