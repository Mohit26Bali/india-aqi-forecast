"""
Out-of-time check on independent data: official CPCB daily AQI for five cities, 2022-2024 (data/external/*.xlsx).

Those files hold the AQI only, no pollutant readings, so the model used here is the AQI-history-only forecaster trained
on 2015-2020. The question is whether a model fitted on the old data still beats "tomorrow = today" two to four years
later, after the post-2020 drop in AQI levels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.aqi import data as D, features as F, model as M

EXTERNAL_DIR = D.ROOT / "data" / "external"
CITY_FILES = {"Delhi": "delhi", "Mumbai": "mumbai", "Chennai": "chennai", "Kolkata": "kolkata", "Bengaluru": "banglore"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def read_city_year(path: Path, year: int) -> pd.DataFrame:
    sheet = pd.read_excel(path, sheet_name="AQI")
    sheet = sheet[pd.to_numeric(sheet["Day"], errors="coerce").notna()].copy()
    sheet["Day"] = sheet["Day"].astype(int)
    long = sheet.melt(id_vars="Day", value_vars=MONTHS, var_name="month", value_name="AQI")
    long["Date"] = pd.to_datetime({"year": year, "month": long["month"].map({m: i + 1 for i, m in enumerate(MONTHS)}), "day": long["Day"]},
                                  errors="coerce")
    long["AQI"] = pd.to_numeric(long["AQI"], errors="coerce")
    return long.dropna(subset=["Date"])[["Date", "AQI"]]


def load(directory: Path = EXTERNAL_DIR) -> pd.DataFrame:
    frames = []
    for city, stem in CITY_FILES.items():
        parts = [read_city_year(directory / f"{stem}{y}.xlsx", y) for y in (2022, 2023, 2024) if (directory / f"{stem}{y}.xlsx").exists()]
        if parts:
            frames.append(pd.concat(parts).assign(City=city))
    return pd.concat(frames, ignore_index=True)


def aqi_only_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """The same features as the main model, with no pollutant columns."""
    full = F.build(panel.assign(**{c: np.nan for c in D.POLLUTANT_COLUMNS}))
    return F.usable(full)


def run(train_frame: pd.DataFrame, params: dict, external: pd.DataFrame | None = None) -> dict:
    """train_frame: the main feature frame (2015-2020). params: the AQI-only settings chosen on validation."""
    external = load() if external is None else external
    train = F.usable(train_frame)
    train = train[train["target_date"] < D.TRAIN_END + pd.Timedelta(days=700)]   # all 2015-2020 rows are history for 2022+
    model = M.fit(train, F.AQI_ONLY_FEATURES, **params)

    ext = aqi_only_frame(D.daily_calendar(external))
    ext = ext[ext["Date"] >= pd.Timestamp("2022-01-08")].copy()      # the first week has no lags
    y = ext["aqi_next"].to_numpy()
    ext["pred_model"] = M.predict(model, ext, F.AQI_ONLY_FEATURES, params["target"])
    ext["pred_persistence"] = M.persistence(ext)
    blocks = ((ext["Date"] - ext["Date"].min()).dt.days // 7).to_numpy()
    scores = {"model": M.metrics(y, ext["pred_model"].to_numpy()), "persistence": M.metrics(y, ext["pred_persistence"].to_numpy())}
    scores["model"]["skill_vs_persistence"] = 1 - scores["model"]["mae"] / scores["persistence"]["mae"]
    per_year = {int(yr): {"model_mae": float(np.mean(np.abs(g["aqi_next"] - g["pred_model"]))),
                          "persistence_mae": float(np.mean(np.abs(g["aqi_next"] - g["pred_persistence"]))), "days": int(len(g))}
                for yr, g in ext.groupby(ext["Date"].dt.year)}
    train_mean = train.groupby("City")["aqi_today"].mean()
    levels = [{"city": c, "train_mean_aqi_2015_2020": float(train_mean[c]),
               "mean_aqi_2022_2024": float(ext.loc[ext["City"] == c, "aqi_today"].mean())}
              for c in CITY_FILES if c in train_mean.index]
    return {
        "what": "AQI-history-only model trained on 2015-2020, scored on official CPCB daily AQI for 5 cities, 2022-2024",
        "cities": sorted(ext["City"].unique().tolist()), "days": int(len(ext)),
        "scores": scores,
        "skill_ci95": M.block_bootstrap_skill(y, ext["pred_model"].to_numpy(), ext["pred_persistence"].to_numpy(), blocks),
        "per_year": per_year,
        "level_shift": levels,
    }
