"""
Features for forecasting the AQI 1 to 7 days ahead from what is known at the end of TODAY.

Row t holds only information available at the end of day t; its labels are the AQI on days t+1 ... t+7 (columns aqi_h1 ... aqi_h7). Every shift and rolling
window is computed on a complete daily calendar per city, so a gap in the records is a missing value, never a silent
jump to an older day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.aqi import data as D

LAG_DAYS = (1, 2, 3, 7)
HORIZONS = tuple(range(1, 8))           # forecast 1 to 7 days ahead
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
    Returns one row per (city, day t) with the features above and the labels aqi_h1 ... aqi_h7.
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
        for h in HORIZONS:
            out[f"aqi_h{h}"] = aqi.shift(-h)
        frames.append(out)
    frame = pd.concat(frames, ignore_index=True)
    return frame.replace([np.inf, -np.inf], np.nan)


def fill_gaps(values) -> np.ndarray:
    """
    Fills missing days in a short history, newest first, by straight lines between the known days (flat at the ends, so a
    history with only today known becomes 'same as today all week'). All-missing stays missing.
    Why not leave them missing: the models cope badly with a blank history (see metrics 'blank_history_check').
    """
    v = np.asarray(values, dtype=float)
    known = ~np.isnan(v)
    if not known.any():
        return v
    return np.interp(np.arange(len(v)), np.flatnonzero(known), v[known])


def assume_no_history(frame: pd.DataFrame) -> pd.DataFrame:
    """The same rows as if the user left every previous day blank: the app then fills them with today's value."""
    d = frame.copy()
    for k in LAG_DAYS:
        d[f"aqi_lag{k}"] = d["aqi_today"]
    d["aqi_mean7"] = d["aqi_today"]
    d["aqi_max3"] = d["aqi_today"]
    d["aqi_change_1d"] = 0.0
    d["aqi_vs_mean7"] = 0.0
    d["pm25_lag1"] = d["PM2.5"]
    d["pm25_mean7"] = d["PM2.5"]
    return d


def usable(frame: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Rows where today's AQI and the AQI `horizon` days ahead are both known; adds 'aqi_next' (the label) and 'target_date'."""
    rows = frame.dropna(subset=["aqi_today", f"aqi_h{horizon}"]).copy()
    rows["aqi_next"] = rows[f"aqi_h{horizon}"]
    rows["target_date"] = rows["Date"] + pd.Timedelta(days=horizon)
    return rows.reset_index(drop=True)


def split(frame: pd.DataFrame, horizon: int = 1):
    """train: target before 2019. validation: the last training year (settings are chosen here). test: 2019 onward."""
    rows = usable(frame, horizon)
    train = rows[rows["target_date"] < D.TRAIN_END]
    test = rows[rows["Date"] >= D.TRAIN_END]
    fit_part = train[train["target_date"] < D.VALIDATION_START]
    val_part = train[train["Date"] >= D.VALIDATION_START + pd.Timedelta(days=D.GAP_DAYS)]
    return train, test, fit_part, val_part
