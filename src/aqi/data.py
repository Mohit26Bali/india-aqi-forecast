"""
Loading and cleaning the daily city data.

The only edits made to the data are ones that use no other row's values, so nothing from the future (or from the test
years) can leak into the training set:
  * an AQI above 500 is clipped to 500, the ceiling of the index;
  * a city whose AQI is above 500 on more than 10% of days is dropped as a faulty sensor (Ahmedabad);
  * missing values are left missing: XGBoost handles them natively, so nothing is imputed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "city_day.csv"

TRAIN_END = pd.Timestamp("2019-01-01")        # rows whose TARGET date is before this are training rows
VALIDATION_START = pd.Timestamp("2018-01-01")  # settings are chosen on the last training year
GAP_DAYS = 7                                    # no feature window may reach across a split border

AQI_CEILING = 500
MAX_SHARE_ABOVE_CEILING = 0.10
MIN_TRAIN_DAYS = 200      # a city needs this many training-year AQI days to be modelled
MIN_TEST_DAYS = 100

POLLUTANT_COLUMNS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene"]
DROPPED_COLUMNS = ["Xylene"]   # 61% missing


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    raw = pd.read_csv(path, parse_dates=["Date"])
    return raw.drop(columns=[c for c in DROPPED_COLUMNS if c in raw]).sort_values(["City", "Date"]).reset_index(drop=True)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Returns the cleaned frame and a report of what was removed and why."""
    data = raw.copy()
    report: dict = {"rows_raw": int(len(data)), "cities_raw": int(data["City"].nunique())}

    share_above = data.groupby("City")["AQI"].apply(lambda s: (s > AQI_CEILING).sum() / max(s.notna().sum(), 1))
    faulty = sorted(share_above[share_above > MAX_SHARE_ABOVE_CEILING].index)
    data = data[~data["City"].isin(faulty)]
    report["dropped_faulty_cities"] = {c: round(float(share_above[c]), 3) for c in faulty}

    report["aqi_values_clipped_to_500"] = int((data["AQI"] > AQI_CEILING).sum())
    data["AQI"] = data["AQI"].clip(upper=AQI_CEILING)

    for column in POLLUTANT_COLUMNS:       # a negative concentration is impossible
        data.loc[data[column] < 0, column] = np.nan
    return data.reset_index(drop=True), report


def eligible_cities(data: pd.DataFrame) -> tuple[list[str], dict]:
    """Cities with enough history before the test period and enough days inside it."""
    observed = data.dropna(subset=["AQI"])
    train_days = observed[observed["Date"] < TRAIN_END].groupby("City").size()
    test_days = observed[observed["Date"] >= TRAIN_END].groupby("City").size()
    cities = sorted(c for c in data["City"].unique()
                    if train_days.get(c, 0) >= MIN_TRAIN_DAYS and test_days.get(c, 0) >= MIN_TEST_DAYS)
    excluded = {c: {"train_days": int(train_days.get(c, 0)), "test_days": int(test_days.get(c, 0))}
                for c in sorted(set(data["City"]) - set(cities))}
    return cities, excluded


def daily_calendar(data: pd.DataFrame) -> pd.DataFrame:
    """One row per city per calendar day, so that 'yesterday' is always the previous DAY, not the previous record."""
    frames = []
    for city, group in data.groupby("City"):
        index = pd.date_range(group["Date"].min(), group["Date"].max(), freq="D", name="Date")
        frames.append(group.set_index("Date").reindex(index).assign(City=city).reset_index())
    return pd.concat(frames, ignore_index=True)
