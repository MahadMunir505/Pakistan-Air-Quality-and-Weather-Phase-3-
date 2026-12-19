"""Unit tests for the ETL (run with: pytest -q). No internet or API key needed."""
import numpy as np
import pandas as pd

from etl import etl_pipeline as etl
from etl.schema import validate_records


def test_pm25_to_aqi_breakpoints():
    aqi = etl.pm25_to_aqi(pd.Series([0.0, 9.0, 35.4, 55.4, 125.4, 225.4, 999.0]))
    assert aqi.tolist() == [0, 50, 100, 150, 200, 300, 500]


def test_aqi_categories():
    cats = etl.aqi_to_category(pd.Series([10, 75, 120, 180, 250, 400]))
    assert cats.tolist() == ["Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy",
                             "Very Unhealthy", "Hazardous"]


def test_transform_removes_duplicates_and_imputes(raw_frame):
    dirty = raw_frame.copy()
    dirty.loc[10:13, "pm10"] = np.nan                          # short gap -> interpolated
    dirty = pd.concat([dirty, dirty.iloc[:20]], ignore_index=True)   # 20 duplicate rows
    clean, rejected, details = etl.transform(dirty)
    assert details["duplicates"]["removed"] == 20
    assert clean["pm10"].isna().sum() == 0
    assert details["missing_after_total"] == 0
    assert clean.duplicated(["city", "timestamp"]).sum() == 0
    assert len(rejected) == 0 and {"aqi", "aqi_category", "season", "hour"} <= set(clean.columns)


def test_pydantic_quarantines_bad_rows_without_crashing(raw_frame):
    bad = raw_frame.copy()
    bad.loc[5, "humidity"] = 150
    bad.loc[6, "wind_direction"] = 400
    valid, rejected, summary = validate_records(bad)
    assert len(valid) == len(bad) - 2 and len(rejected) == 2
    assert set(rejected["failed_constraint"]) == {"humidity: less_than_equal", "wind_direction: less_than_equal"}
    assert "150" in rejected.loc[5, "rejection_reason"]
    assert summary["errors_by_constraint"]["humidity: less_than_equal"] == 1


def test_optional_columns_may_be_absent(raw_frame):
    valid, rejected, _ = validate_records(raw_frame.drop(columns=["nitrogen_monoxide", "ammonia"]))
    assert len(rejected) == 0 and len(valid) == len(raw_frame)


def test_load_is_idempotent_and_writes_sqlite(raw_frame, tmp_path):
    clean, rejected, _ = etl.transform(raw_frame)
    kwargs = dict(path=tmp_path / "clean.csv", rejected_path=tmp_path / "rej.csv", db_path=tmp_path / "x.db")
    first = etl.load(clean, rejected, **kwargs)
    second = etl.load(clean, rejected, **kwargs)
    assert first["reloaded_rows"] == second["reloaded_rows"] == len(clean)
    assert second["duplicate_keys_after_reload"] == 0 and second["sqlite_rows"] == len(clean)
    assert "Unnamed: 0" not in pd.read_csv(tmp_path / "clean.csv").columns      # index=False
    assert second["status"] == "Ready"


def test_extract_csv_source_requires_columns(raw_frame, tmp_path, monkeypatch):
    import pytest
    import config
    monkeypatch.setattr(config, "CSV_COPY_PATH", tmp_path / "raw" / "copy.csv")   # keep the real data/ untouched
    good = tmp_path / "ok.csv"
    raw_frame.to_csv(good, index=False)
    df, info = etl.extract("csv", input_path=good)
    assert len(df) == len(raw_frame) and info["origin"].startswith("CSV file")
    bad = tmp_path / "bad.csv"
    raw_frame.drop(columns=["pm2_5"]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="pm2_5"):
        etl.extract("csv", input_path=bad)
