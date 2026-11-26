"""
Features for forecasting TOMORROW's AQI from what is known at the end of TODAY.

Row t holds only information available at the end of day t; its label is the AQI on day t+1. Every shift and rolling
window is computed on a complete daily calendar per city, so a gap in the records is a missing value, never a silent
jump to an older day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.aqi import data as D

LAG_DAYS = (1, 2, 3, 7)
POLLUTANT_FEATURES = D.POLLUTANT_COLUMNS

AQI_FEATURES = (["aqi_today"] + [f"aqi_lag{k}" for k in LAG_DAYS]
                + ["aqi_mean7", "aqi_max3", "aqi_change_1d", "aqi_vs_mean7"])
POLLUTANT_HISTORY = ["pm25_lag1", "pm25_mean7"]
CALENDAR = ["month_sin", "month_cos", "doy_sin", "doy_cos"]

AQI_ONLY_FEATURES = AQI_FEATURES + CALENDAR                        # what a 5-line spreadsheet could use
FEATURES = AQI_FEATURES + POLLUTANT_FEATURES + POLLUTANT_HISTORY + CALENDAR

READABLE = {
    "aqi_today": "today's AQI", "aqi_lag1": "yesterday's AQI", "aqi_lag2": "AQI 2 days ago", "aqi_lag3": "AQI 3 days ago",
    "aqi_lag7": "AQI a week ago", "aqi_mean7": "the 7-day average AQI", "aqi_max3": "the 3-day peak AQI",
    "aqi_change_1d": "the change since yesterday", "aqi_vs_mean7": "today versus the weekly average",
    "pm25_lag1": "yesterday's PM2.5", "pm25_mean7": "the 7-day average PM2.5",
    "month_sin": "the time of year", "month_cos": "the time of year", "doy_sin": "the time of year", "doy_cos": "the time of year",
    **{c: f"today's {c}" for c in POLLUTANT_FEATURES},
}


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    month = dates.dt.month
    doy = dates.dt.dayofyear
    return pd.DataFrame({
        "month_sin": np.sin(2 * np.pi * month / 12), "month_cos": np.cos(2 * np.pi * month / 12),
        "doy_sin": np.sin(2 * np.pi * doy / 366), "doy_cos": np.cos(2 * np.pi * doy / 366),
    }, index=dates.index)


def aqi_history_features(aqi_today, lags: dict[int, float], window: list[float]) -> dict[str, float]:
    """The AQI-derived features from raw numbers (used by the app, where there is a single row)."""
    values = [v for v in window if v is not None and not np.isnan(v)]
    mean7 = float(np.mean(values)) if len(values) >= 3 else np.nan
    recent3 = [v for v in window[:3] if v is not None and not np.isnan(v)]
    return {
        "aqi_today": aqi_today, **{f"aqi_lag{k}": lags.get(k, np.nan) for k in LAG_DAYS},
        "aqi_mean7": mean7, "aqi_max3": float(np.max(recent3)) if recent3 else np.nan,
        "aqi_change_1d": aqi_today - lags[1] if not np.isnan(lags.get(1, np.nan)) else np.nan,
        "aqi_vs_mean7": aqi_today - mean7 if not np.isnan(mean7) else np.nan,
    }


def build(panel: pd.DataFrame) -> pd.DataFrame:
    """
    panel: output of data.daily_calendar (City, Date, AQI, pollutants).
    Returns one row per (city, day t) with the features above, 'target_date', and the label 'aqi_next'.
    """
    frames = []
    for city, g in panel.groupby("City", sort=True):
        g = g.sort_values("Date").reset_index(drop=True)
        aqi = g["AQI"]
        out = pd.DataFrame({"City": city, "Date": g["Date"], "aqi_today": aqi})
        for k in LAG_DAYS:
            out[f"aqi_lag{k}"] = aqi.shift(k)
        out["aqi_mean7"] = aqi.rolling(7, min_periods=3).mean()          # t-6 .. t
        out["aqi_max3"] = aqi.rolling(3, min_periods=1).max()            # t-2 .. t
        out["aqi_change_1d"] = aqi - aqi.shift(1)
        out["aqi_vs_mean7"] = aqi - out["aqi_mean7"]
        for column in POLLUTANT_FEATURES:
            out[column] = g[column]
        out["pm25_lag1"] = g["PM2.5"].shift(1)
        out["pm25_mean7"] = g["PM2.5"].rolling(7, min_periods=3).mean()
        out = pd.concat([out, calendar_features(out["Date"])], axis=1)
        out["target_date"] = out["Date"] + pd.Timedelta(days=1)
        out["aqi_next"] = aqi.shift(-1)
        frames.append(out)
    frame = pd.concat(frames, ignore_index=True)
    return frame.replace([np.inf, -np.inf], np.nan)


def usable(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows where today's AQI and tomorrow's AQI are both known."""
    return frame.dropna(subset=["aqi_today", "aqi_next"]).reset_index(drop=True)


def split(frame: pd.DataFrame):
    """train: target before 2019. validation: the last training year (settings are chosen here). test: 2019 onward."""
    rows = usable(frame)
    train = rows[rows["target_date"] < D.TRAIN_END]
    test = rows[rows["Date"] >= D.TRAIN_END]
    fit_part = train[train["target_date"] < D.VALIDATION_START]
    val_part = train[train["Date"] >= D.VALIDATION_START + pd.Timedelta(days=D.GAP_DAYS)]
    return train, test, fit_part, val_part
