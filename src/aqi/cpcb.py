"""
The CPCB (India) National Air Quality Index, written out so it can be tested and used as a baseline.

Each pollutant gets a sub-index by linear interpolation between concentration breakpoints; the AQI is the largest
sub-index. CPCB asks for at least three pollutants, one of them PM2.5 or PM10.

The Kaggle city_day data holds one number per pollutant per day (not the 24 h / 8 h averages the official method
uses), so a value computed here is an approximation of the published AQI, not a reproduction of it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# (concentration low, high, index low, high); units are ug/m3 except CO (mg/m3)
BREAKPOINTS: dict[str, list[tuple[float, float, float, float]]] = {
    "PM2.5": [(0, 30, 0, 50), (30, 60, 50, 100), (60, 90, 100, 200), (90, 120, 200, 300), (120, 250, 300, 400), (250, 380, 400, 500)],
    "PM10":  [(0, 50, 0, 50), (50, 100, 50, 100), (100, 250, 100, 200), (250, 350, 200, 300), (350, 430, 300, 400), (430, 510, 400, 500)],
    "NO2":   [(0, 40, 0, 50), (40, 80, 50, 100), (80, 180, 100, 200), (180, 280, 200, 300), (280, 400, 300, 400), (400, 500, 400, 500)],
    "O3":    [(0, 50, 0, 50), (50, 100, 50, 100), (100, 168, 100, 200), (168, 208, 200, 300), (208, 748, 300, 400), (748, 1000, 400, 500)],
    "CO":    [(0, 1, 0, 50), (1, 2, 50, 100), (2, 10, 100, 200), (10, 17, 200, 300), (17, 34, 300, 400), (34, 50, 400, 500)],
    "SO2":   [(0, 40, 0, 50), (40, 80, 50, 100), (80, 380, 100, 200), (380, 800, 200, 300), (800, 1600, 300, 400), (1600, 2000, 400, 500)],
    "NH3":   [(0, 200, 0, 50), (200, 400, 50, 100), (400, 800, 100, 200), (800, 1200, 200, 300), (1200, 1800, 300, 400), (1800, 2400, 400, 500)],
}
POLLUTANTS = tuple(BREAKPOINTS)
PARTICULATES = ("PM2.5", "PM10")
MIN_POLLUTANTS = 3

BUCKETS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
BUCKET_UPPER = [50, 100, 200, 300, 400, np.inf]


def sub_index(pollutant: str, value) -> np.ndarray:
    """Sub-index for one pollutant; NaN where the value is missing, negative or past the table."""
    x = np.asarray(value, dtype=float)
    out = np.full(x.shape, np.nan)
    for lo, hi, ilo, ihi in BREAKPOINTS[pollutant]:
        inside = (x >= lo) & (x <= hi)
        out = np.where(inside & np.isnan(out), (ihi - ilo) / (hi - lo) * (x - lo) + ilo, out)
    # beyond the last breakpoint the scale stays at the ceiling of 500
    out = np.where(x > BREAKPOINTS[pollutant][-1][1], 500.0, out)
    return out


def aqi_from_pollutants(frame: pd.DataFrame) -> pd.Series:
    """CPCB AQI for each row of a frame with pollutant columns; NaN if there are too few pollutants."""
    subs = pd.DataFrame({p: sub_index(p, frame[p].to_numpy()) for p in POLLUTANTS if p in frame}, index=frame.index)
    enough = subs.notna().sum(axis=1) >= MIN_POLLUTANTS
    has_particulate = subs[[p for p in PARTICULATES if p in subs]].notna().any(axis=1)
    result = subs.max(axis=1, skipna=True)
    return result.where(enough & has_particulate)


def bucket(aqi) -> np.ndarray:
    """Category index 0..5 (Good .. Severe); -1 for missing values."""
    a = np.asarray(aqi, dtype=float)
    idx = np.searchsorted(BUCKET_UPPER, a, side="left")
    return np.where(np.isnan(a), -1, np.minimum(idx, len(BUCKETS) - 1)).astype(int)


def bucket_name(aqi: float) -> str:
    i = int(bucket(np.array([aqi]))[0])
    return "Unknown" if i < 0 else BUCKETS[i]
