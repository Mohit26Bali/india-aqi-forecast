"""Validation of a request and construction of the model's feature row. No Flask in here, so it is easy to test."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.aqi import cpcb, features as F

LIMITS = {   # physically plausible ranges for one daily reading
    "PM2.5": 1000, "PM10": 1500, "NO": 500, "NO2": 500, "NOx": 600, "NH3": 500, "CO": 200, "SO2": 400, "O3": 400,
    "Benzene": 200, "Toluene": 300,
}
HISTORY_DAYS = 8          # today plus the seven days before it


class ValidationError(ValueError):
    """Raised with a message that is safe to show to the user."""


def _number(value, name: str, upper: float) -> float:
    if value is None or value == "":
        return float("nan")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValidationError(f"{name} must be a finite number")
    if value < 0 or value > upper:
        raise ValidationError(f"{name} must be between 0 and {upper:g}")
    return float(value)


@dataclass
class Parsed:
    city: str
    date: pd.Timestamp
    history: list[float]                    # AQI, today first
    pollutants: dict[str, float]
    pm25_history: list[float]
    notes: list[str] = field(default_factory=list)


def parse(payload, cities: list[str]) -> Parsed:
    if not isinstance(payload, dict):
        raise ValidationError("Send a JSON object")
    city = payload.get("city")
    if city not in cities:
        raise ValidationError(f"city must be one of: {', '.join(cities)}")
    try:
        date = pd.Timestamp(payload.get("date"))
    except (ValueError, TypeError):
        raise ValidationError("date must look like 2020-01-31") from None
    if pd.isna(date) or not (pd.Timestamp("2015-01-01") <= date <= pd.Timestamp("2100-01-01")):
        raise ValidationError("date must look like 2020-01-31")

    raw_history = payload.get("aqi_history", [])
    if not isinstance(raw_history, list) or len(raw_history) > HISTORY_DAYS:
        raise ValidationError(f"aqi_history must be a list of at most {HISTORY_DAYS} values, today first")
    history = [_number(v, f"aqi_history[{i}]", 500) for i, v in enumerate(raw_history)]
    history += [float("nan")] * (HISTORY_DAYS - len(history))

    raw_pollutants = payload.get("pollutants", {})
    if not isinstance(raw_pollutants, dict):
        raise ValidationError("pollutants must be an object such as {\"PM2.5\": 80}")
    unknown = set(raw_pollutants) - set(LIMITS)
    if unknown:
        raise ValidationError(f"unknown pollutant(s): {', '.join(sorted(unknown))}")
    pollutants = {p: _number(raw_pollutants.get(p), p, LIMITS[p]) for p in LIMITS}

    raw_pm = payload.get("pm25_history", [])
    if not isinstance(raw_pm, list) or len(raw_pm) > 7:
        raise ValidationError("pm25_history must be a list of at most 7 values, today first")
    pm25_history = [_number(v, f"pm25_history[{i}]", LIMITS["PM2.5"]) for i, v in enumerate(raw_pm)]
    pm25_history += [float("nan")] * (7 - len(pm25_history))
    if np.isnan(pollutants["PM2.5"]) and not np.isnan(pm25_history[0]):
        pollutants["PM2.5"] = pm25_history[0]
    elif np.isnan(pm25_history[0]) and not np.isnan(pollutants["PM2.5"]):
        pm25_history[0] = pollutants["PM2.5"]

    parsed = Parsed(city, date.normalize(), history, pollutants, pm25_history)
    if np.isnan(history[0]):
        row = pd.DataFrame([pollutants])
        computed = float(cpcb.aqi_from_pollutants(row).iloc[0])
        if np.isnan(computed):
            raise ValidationError("Give today's AQI, or at least three pollutant readings including PM2.5 or PM10")
        parsed.history[0] = min(computed, 500.0)
        parsed.notes.append(f"Today's AQI was not given, so it was calculated from the pollutant readings ({computed:.0f}).")
    missing = int(sum(np.isnan(v) for v in parsed.history[1:]))
    if missing:
        parsed.history = list(F.fill_gaps(parsed.history))
        how = "set to today's value" if missing == 7 else "filled in between the days you gave"
        parsed.notes.append(f"{missing} of the 7 previous days' AQI values are missing ({how}), so this forecast is less certain.")
    if not np.isnan(parsed.pm25_history[0]):
        parsed.pm25_history = list(F.fill_gaps(parsed.pm25_history))
    if all(np.isnan(v) for v in parsed.pollutants.values()):
        parsed.notes.append("No pollutant readings were given, so this forecast uses the AQI history only. Adding PM2.5 improves it noticeably.")
    return parsed


def feature_row(parsed: Parsed, feature_names: list[str]) -> pd.DataFrame:
    """Builds the row exactly as src.aqi.features.build builds it from the data (tests compare the two)."""
    h = parsed.history
    lags = {k: h[k] for k in F.LAG_DAYS}
    row = F.aqi_history_features(h[0], lags, h[:7])
    row.update({p: parsed.pollutants[p] for p in F.POLLUTANT_FEATURES})
    pm = [v for v in parsed.pm25_history if not np.isnan(v)]
    row["pm25_lag1"] = parsed.pm25_history[1]
    row["pm25_mean7"] = float(np.mean(pm)) if len(pm) >= 3 else np.nan
    row.update(F.calendar_features(pd.Series([parsed.date])).iloc[0].to_dict())
    return pd.DataFrame([row])[feature_names]
