"""
VALIDATE — Pydantic model for one hourly record.

Every row is checked against physical limits (for example humidity must be 0-100 and wind
direction 0-360). A row that breaks a constraint is NOT allowed to crash the pipeline: it is
moved to `rejected_records.csv` together with the reason and the constraint that failed.
"""
from datetime import datetime

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class AirQualityRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")   # columns not listed here (derived ones) are ignored

    timestamp: datetime
    city: str = Field(min_length=1)
    latitude: float = Field(ge=23.0, le=37.5)   # Pakistan bounding box
    longitude: float = Field(ge=60.0, le=78.0)
    pm10: float = Field(ge=0, le=2000)          # µg/m³
    pm2_5: float = Field(ge=0, le=2000)
    carbon_monoxide: float = Field(ge=0, le=50000)
    nitrogen_dioxide: float = Field(ge=0, le=1000)
    sulphur_dioxide: float = Field(ge=0, le=1000)
    ozone: float = Field(ge=0, le=1000)
    # provider-dependent pollutants: optional, but range-checked whenever they are present
    nitrogen_monoxide: float | None = Field(default=None, ge=0, le=2000)   # OpenWeather
    ammonia: float | None = Field(default=None, ge=0, le=2000)             # OpenWeather
    dust: float | None = Field(default=None, ge=0, le=5000)                # Open-Meteo
    temperature: float = Field(ge=-60, le=60)   # °C
    humidity: float = Field(ge=0, le=100)       # %
    precipitation: float = Field(ge=0, le=500)  # mm
    wind_speed: float = Field(ge=0, le=300)     # km/h
    wind_direction: float = Field(ge=0, le=360)  # degrees
    pressure: float = Field(ge=800, le=1100)    # hPa


def rules_table() -> dict[str, str]:
    """Human-readable constraints per field (shown on the ETL page)."""
    out = {}
    for name, field in AirQualityRecord.model_fields.items():
        if field.metadata:
            out[name] = ", ".join(repr(m) for m in field.metadata)
    return out


def validate_records(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Validate every row. Returns (valid_rows, rejected_rows_with_reason, summary). Never raises on bad data."""
    bad_idx, reasons, constraints, by_constraint = [], {}, {}, {}
    for idx, record in zip(df.index, df.to_dict("records")):
        if pd.isna(record.get("timestamp")):
            problems = [("timestamp", "missing_or_unparseable", "timestamp is missing or could not be parsed", None)]
        else:
            try:
                AirQualityRecord.model_validate(record)
                continue
            except ValidationError as exc:
                problems = [(str(e["loc"][0]) if e["loc"] else "unknown", e["type"], e["msg"], e.get("input"))
                            for e in exc.errors()]
        bad_idx.append(idx)
        reasons[idx] = "; ".join(f"{f}: {msg} (got {val})" for f, _, msg, val in problems)
        constraints[idx] = "; ".join(f"{f}: {t}" for f, t, _, _ in problems)
        for f, t, _, _ in problems:
            by_constraint[f"{f}: {t}"] = by_constraint.get(f"{f}: {t}", 0) + 1

    rejected = df.loc[bad_idx].copy()
    rejected["rejection_reason"] = pd.Series(reasons, dtype="object")
    rejected["failed_constraint"] = pd.Series(constraints, dtype="object")
    valid = df.drop(index=bad_idx)
    summary = {
        "rows_checked": int(len(df)),
        "rows_valid": int(len(valid)),
        "rows_rejected": int(len(rejected)),
        "errors_by_constraint": by_constraint,
        "rules": rules_table(),
    }
    print(f"[VALIDATE] Pydantic: {summary['rows_valid']:,} valid, {summary['rows_rejected']:,} rejected")
    return valid, rejected, summary
