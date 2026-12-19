"""
EDA functions (used by the Streamlit dashboard and by viva_demo.py).

Structured EDA = a clear QUESTION -> the statistic/plot that answers it -> a plain-language FINDING.
The five questions are in `key_questions(df)`; every sentence of every finding is computed from the data.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

ANALYSIS_VARS = list(config.POLLUTANTS) + list(config.WEATHER)
LABELS = {**config.POLLUTANTS, **config.WEATHER}
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def available(df: pd.DataFrame, cols: list[str] | None = None) -> list[str]:
    """Analysis variables that exist in this dataset (some pollutants depend on the API provider)."""
    return [c for c in (cols or ANALYSIS_VARS) if c in df.columns]


def load_clean_data(path: Path = config.PROCESSED_PATH) -> pd.DataFrame:
    """Reload the cleaned CSV written by the ETL (read_csv, not the in-memory frame)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python etl/etl_pipeline.py` first.")
    return pd.read_csv(path, parse_dates=["timestamp", "date"])


# ------------------------------------------------------------------ general statistics
def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in available(df):
        s = df[col].astype(float)
        rows.append({"variable": LABELS[col], "count": int(s.count()), "mean": s.mean(), "std": s.std(),
                     "min": s.min(), "25%": s.quantile(.25), "median": s.median(), "75%": s.quantile(.75),
                     "max": s.max(), "skew": s.skew()})
    return pd.DataFrame(rows).round(2)


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"column": df.columns, "missing": [int(df[c].isna().sum()) for c in df.columns],
                         "missing_pct": [round(100 * df[c].isna().mean(), 2) for c in df.columns],
                         "dtype": [str(df[c].dtype) for c in df.columns]})


def histogram(series: pd.Series, bins: int = 30) -> dict:
    counts, edges = np.histogram(series.dropna(), bins=bins)
    return {"centers": ((edges[:-1] + edges[1:]) / 2).tolist(), "counts": counts.tolist(),
            "mean": float(series.mean()), "median": float(series.median())}


def boxplot_stats(series: pd.Series) -> dict:
    q1, med, q3 = series.quantile([.25, .5, .75])
    iqr = q3 - q1
    return {"min": float(series.min()), "q1": float(q1), "median": float(med), "q3": float(q3),
            "max": float(series.max()),
            "whisker_low": float(series[series >= q1 - 1.5 * iqr].min()),
            "whisker_high": float(series[series <= q3 + 1.5 * iqr].max())}


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[available(df)].astype(float).corr()


def _strength(r: float) -> str:
    a = abs(r)
    return "strong" if a >= .7 else "moderate" if a >= .4 else "weak" if a >= .2 else "negligible"


def correlation_insights(corr: pd.DataFrame, target: str = "aqi") -> list[str]:
    """Plain-language statements generated only from the computed coefficients."""
    if target not in corr.columns or len(corr) < 3:
        return ["Not enough data in the current selection to compute correlations."]
    out = []
    for var in ["pm10", "nitrogen_dioxide", "ozone", "temperature", "humidity", "wind_speed", "pressure"]:
        if var not in corr.columns or np.isnan(corr.loc[target, var]):
            continue
        r = corr.loc[target, var]
        s = _strength(r)
        if s == "negligible":
            out.append(f"{LABELS[var]} has a negligible linear relationship with AQI (r = {r:.2f}).")
        else:
            out.append(f"{LABELS[var]} has a {s} {'positive' if r > 0 else 'negative'} correlation with AQI "
                       f"(r = {r:.2f}): higher values go with {'worse' if r > 0 else 'better'} air quality.")
    out.append("AQI is derived from PM2.5, so those two are correlated by construction. Correlation is not causation.")
    return out


def city_ranking(df: pd.DataFrame) -> pd.DataFrame:
    cols = available(df)
    return df.groupby("city")[cols].mean().round(2).sort_values("aqi", ascending=False).reset_index()


# ------------------------------------------------------------------ structured EDA questions
@dataclass
class Question:
    key: str
    question: str
    kind: str            # "bar_h" | "line" | "bar"
    data: pd.Series      # what the plot shows
    ylabel: str
    finding: str         # computed sentence
    pandas_code: str     # the one-liner behind it (handy in the viva)


def key_questions(df: pd.DataFrame) -> list[Question]:
    """Five EDA questions, each with its evidence and a finding computed from the data."""
    qs: list[Question] = []

    # Q1 which city is most polluted?
    s = df.groupby("city")["pm2_5"].mean().sort_values()
    qs.append(Question(
        "city", "Which city has the highest PM2.5, and by how much?", "bar_h", s, "Mean PM2.5 (µg/m³)",
        f"{s.idxmax()} is highest at {s.max():.1f} µg/m³, about {s.max() / s.min():.1f}× the cleanest city "
        f"({s.idxmin()}, {s.min():.1f}).",
        'df.groupby("city")["pm2_5"].mean().sort_values()'))

    # Q2 which hour is worst?
    h = df.groupby("hour")["pm2_5"].mean()
    qs.append(Question(
        "hour", "At what time of day is PM2.5 worst?", "line", h, "Mean PM2.5 (µg/m³)",
        f"PM2.5 peaks at {int(h.idxmax()):02d}:00 ({h.max():.1f} µg/m³) and is lowest at "
        f"{int(h.idxmin()):02d}:00 ({h.min():.1f}).",
        'df.groupby("hour")["pm2_5"].mean()'))

    # Q3 does wind clear the air?
    r = df[["wind_speed", "pm2_5"]].astype(float).corr().iloc[0, 1]
    bins = pd.cut(df["wind_speed"], bins=[0, 5, 10, 15, 20, 1000], labels=["0-5", "5-10", "10-15", "15-20", "20+"])
    w = df.groupby(bins, observed=True)["pm2_5"].mean()
    w.index = w.index.astype(str)
    direction = "falls" if r < 0 else "rises"
    qs.append(Question(
        "wind", "Does stronger wind clear the air?", "bar", w, "Mean PM2.5 (µg/m³)",
        f"Correlation between wind speed and PM2.5 is r = {r:.2f} ({_strength(r)}): PM2.5 generally {direction} "
        f"as wind speed increases.",
        'df[["wind_speed","pm2_5"]].corr()'))

    # Q4 weekday vs weekend
    wk = df.groupby("is_weekend")["pm2_5"].mean()
    wk.index = ["Weekday" if i == 0 else "Weekend" for i in wk.index]
    if {"Weekday", "Weekend"} <= set(wk.index):
        diff = (wk["Weekend"] - wk["Weekday"]) / wk["Weekday"] * 100
        txt = f"Weekends are {abs(diff):.1f}% {'lower' if diff < 0 else 'higher'} than weekdays ({wk['Weekend']:.1f} vs {wk['Weekday']:.1f} µg/m³)."
    else:
        txt = "The selection has only weekdays or only weekend days, so no comparison is possible."
    qs.append(Question("weekend", "Is the air worse on weekdays than at weekends?", "bar", wk,
                       "Mean PM2.5 (µg/m³)", txt, 'df.groupby("is_weekend")["pm2_5"].mean()'))

    # Q5 share of unhealthy hours
    u = ((df["aqi"] >= 151).groupby(df["city"]).mean() * 100).sort_values()
    qs.append(Question(
        "unhealthy", "How often is the air unhealthy (AQI 151 or more) in each city?", "bar_h", u,
        "Share of hours (%)",
        f"{u.idxmax()} has unhealthy air for {u.max():.1f}% of hours; {u.idxmin()} for {u.min():.1f}%. "
        f"Across all cities it is {100 * (df['aqi'] >= 151).mean():.1f}%.",
        '(df["aqi"] >= 151).groupby(df["city"]).mean() * 100'))
    return qs


# ------------------------------------------------------------------ "ask your own question" helper
def custom_query(df: pd.DataFrame, group_by: str, var: str, agg: str, city: str | None = None) -> tuple[pd.Series, str]:
    """Group-by on any column; returns the result and the equivalent pandas code."""
    d = df if not city or city == "All cities" else df[df["city"] == city]
    out = d.groupby(group_by)[var].agg(agg)
    if group_by == "day_of_week":
        out = out.reindex([x for x in DAY_ORDER if x in out.index])
    src = "df" if d is df else f'df[df["city"] == "{city}"]'
    return out, f'{src}.groupby("{group_by}")["{var}"].{agg}()'
