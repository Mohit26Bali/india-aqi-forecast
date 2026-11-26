"""
The whole evaluation in one place. The test years (2019 onward) are touched once, at the end; every setting that was
chosen (target type, depth, number of trees, prediction range) was chosen on the last training year.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

from src.aqi import cpcb, data as D, features as F, model as M


@dataclass
class Result:
    model: object               # the 1-day-ahead model (the headline)
    params: dict
    metrics: dict
    test: pd.DataFrame          # 1-day-ahead test rows with every model's prediction
    interval: dict
    models: dict = None         # horizon (days) -> model
    params_by_horizon: dict = None
    intervals: dict = None
    tests: dict = None          # horizon -> test rows with predictions


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """raw CSV -> feature frame for the modelled cities, plus a description of what was kept and dropped."""
    cleaned, report = D.clean(raw)
    cities, excluded = D.eligible_cities(cleaned)
    panel = D.daily_calendar(cleaned[cleaned["City"].isin(cities)])
    frame = F.build(panel)
    report.update({"cities_modelled": cities, "cities_excluded_too_little_history": excluded})
    return frame, report


def _interval(model, params, fit_part, val_part, features) -> dict:
    """80% range for tomorrow's AQI as a multiple of the forecast, from the validation year's errors only."""
    fitted = M.fit(fit_part, features, params["target"], params["max_depth"], params["n_estimators"])
    pred = M.predict(fitted, val_part, features, params["target"])
    ratio = val_part["aqi_next"].to_numpy() / np.maximum(pred, 5.0)
    return {"low": float(np.quantile(ratio, 0.10)), "high": float(np.quantile(ratio, 0.90)), "level": 0.8,
            "estimated_on": "validation year (2018), not the test years"}


def _covered(y, pred, interval) -> float:
    return float(np.mean((y >= pred * interval["low"]) & (y <= pred * interval["high"])))


def nowcast_analysis(frame: pd.DataFrame) -> dict:
    """
    What the first version of this project actually measured: rebuilding TODAY's AQI from TODAY's pollutant readings.
    The AQI is a formula of those readings, so this is a reconstruction, not a forecast.
    """
    rows = frame.dropna(subset=["aqi_today"]).copy()
    rows["formula"] = cpcb.aqi_from_pollutants(rows)
    train, test = rows[rows["Date"] < D.TRAIN_END], rows[rows["Date"] >= D.TRAIN_END]
    pollutants = D.POLLUTANT_COLUMNS
    from src.aqi.model import make_model
    reg = make_model(5, 300).fit(train[pollutants], train["aqi_today"])
    both = test.dropna(subset=["formula"])
    y = both["aqi_today"].to_numpy()
    return {
        "rows_test": int(len(both)),
        "cpcb_formula_applied_to_the_same_days_pollutants": M.metrics(y, both["formula"].clip(upper=500).to_numpy()),
        "xgboost_from_the_same_days_pollutants": M.metrics(y, np.clip(reg.predict(both[pollutants]), 0, 500)),
        "note": "Reconstructing today's AQI from today's readings. Not a forecast.",
    }



NAMES = {"xgboost": "XGBoost, all features", "xgboost_aqi_only": "XGBoost, AQI history only",
         "linear_ar": "Linear autoregression on AQI history", "weekly_mean": "7-day average AQI",
         "persistence": "Persistence: same as today"}


def _horizon(frame: pd.DataFrame, h: int, bootstrap_resamples: int) -> dict:
    """Everything for one forecast horizon: settings chosen on 2018, final fit on all training years, test scored once."""
    train, test, fit_part, val_part = F.split(frame, h)
    features = F.FEATURES

    chosen = M.select_on_validation(fit_part, val_part, features)
    params = {k: chosen[k] for k in ("target", "max_depth", "n_estimators")}
    chosen_aqi_only = M.select_on_validation(fit_part, val_part, F.AQI_ONLY_FEATURES)
    params_aqi_only = {k: chosen_aqi_only[k] for k in ("target", "max_depth", "n_estimators")}
    interval = _interval(None, params, fit_part, val_part, features)

    model = M.fit(train, features, **params)
    model_aqi_only = M.fit(train, F.AQI_ONLY_FEATURES, **params_aqi_only)
    ridge = M.ridge_forecaster(train, F.AQI_ONLY_FEATURES)

    test = test.copy()
    y = test["aqi_next"].to_numpy()
    test["pred_xgboost"] = M.predict(model, test, features, params["target"])
    test["pred_xgboost_aqi_only"] = M.predict(model_aqi_only, test, F.AQI_ONLY_FEATURES, params_aqi_only["target"])
    test["pred_linear_ar"] = ridge(test)
    test["pred_persistence"] = M.persistence(test)
    test["pred_weekly_mean"] = M.weekly_mean(test)

    scores = {k: {"label": v, **M.metrics(y, test[f"pred_{k}"].to_numpy())} for k, v in NAMES.items()}
    base_mae = scores["persistence"]["mae"]
    for k in scores:
        scores[k]["skill_vs_persistence"] = 1 - scores[k]["mae"] / base_mae
    blocks = ((test["Date"] - test["Date"].min()).dt.days // 7).to_numpy()
    ci = {k: M.block_bootstrap_skill(y, test[f"pred_{k}"].to_numpy(), test["pred_persistence"].to_numpy(), blocks, n=bootstrap_resamples)
          for k in ("xgboost", "xgboost_aqi_only", "linear_ar")}
    blank = M.predict(model, F.assume_no_history(test), features, params["target"])      # what the app does with a blank history
    blank_check = {"model_mae_full_history": scores["xgboost"]["mae"], "model_mae_history_left_blank": float(np.mean(np.abs(y - blank))),
                   "persistence_mae": scores["persistence"]["mae"]}
    return {"h": h, "train": train, "test": test, "y": y, "model": model, "blank_check": blank_check, "params": params, "params_aqi_only": params_aqi_only,
            "grid": chosen["grid"], "interval": interval, "scores": scores, "ci": ci, "features": features,
            "coverage": _covered(y, test["pred_xgboost"].to_numpy(), interval)}


def run(frame: pd.DataFrame, bootstrap_resamples: int = 1000, with_nowcast: bool = True, horizons=F.HORIZONS) -> Result:
    per = {h: _horizon(frame, h, bootstrap_resamples) for h in horizons}
    first = per[min(horizons)]                      # the headline horizon (1 day ahead)
    model, params, interval, test, scores, ci = first["model"], first["params"], first["interval"], first["test"], first["scores"], first["ci"]
    train, y, features = first["train"], first["y"], first["features"]

    # where it works and where it doesn't (headline horizon)
    def slice_metrics(mask):
        return {"xgboost": M.metrics(y[mask], test.loc[mask, "pred_xgboost"]),
                "persistence": M.metrics(y[mask], test.loc[mask, "pred_persistence"])}

    year = test["Date"].dt.year.to_numpy()
    high_today = (test["aqi_today"] >= 201).to_numpy()
    per_city = []
    for city, g in test.groupby("City"):
        yy = g["aqi_next"].to_numpy()
        per_city.append({"city": city, "days": int(len(g)),
                         "mae_xgboost": float(np.mean(np.abs(yy - g["pred_xgboost"]))),
                         "mae_persistence": float(np.mean(np.abs(yy - g["pred_persistence"])))})
    breakdown = {"2019": slice_metrics(year == 2019), "2020 (Jan-Jun, includes the COVID lockdown)": slice_metrics(year == 2020),
                 "today AQI above 200": slice_metrics(high_today), "today AQI 200 or below": slice_metrics(~high_today),
                 "per_city": sorted(per_city, key=lambda r: r["city"])}

    sample = test.sample(n=min(1500, len(test)), random_state=M.SEED)
    shap_values = shap.TreeExplainer(model).shap_values(sample[features])
    importance = pd.Series(np.abs(shap_values).mean(axis=0), index=features).sort_values(ascending=False)
    top_shap = [{"feature": f, "mean_abs_shap": float(v)} for f, v in importance.head(10).items()]

    by_horizon = {str(h): {
        "params": r["params"], "params_aqi_only_model": r["params_aqi_only"], "test_rows": int(len(r["test"])),
        "test": r["scores"], "skill_ci95": r["ci"], "blank_history_check": r["blank_check"],
        "prediction_interval": {**r["interval"], "coverage_on_test": r["coverage"]},
    } for h, r in per.items()}

    result_metrics = {
        "task": "Forecast the AQI 1 to 7 days ahead (daily, per city) from information known at the end of today",
        "horizons_days": list(per),
        "split": {"train_target_dates": f"before {D.TRAIN_END:%Y-%m-%d}", "validation_year": "2018", "test_from": f"{D.TRAIN_END:%Y-%m-%d}",
                  "test_to": f"{test['Date'].max():%Y-%m-%d}", "train_rows": int(len(train)), "test_rows": int(len(test)),
                  "cities": sorted(test["City"].unique().tolist())},
        "selection": {"params": params, "params_aqi_only_model": first["params_aqi_only"], "grid": first["grid"]},
        "test": scores,
        "skill_ci95": ci,
        "prediction_interval": {**interval, "coverage_on_test": first["coverage"]},
        "breakdown": breakdown,
        "top_shap_features": top_shap,
        "features": features,
        "by_horizon": by_horizon,
    }
    if with_nowcast:
        result_metrics["reconstruction_of_todays_aqi"] = nowcast_analysis(frame)
    return Result(model=model, params=params, metrics=result_metrics, test=test, interval=interval,
                  models={h: r["model"] for h, r in per.items()}, params_by_horizon={h: r["params"] for h, r in per.items()},
                  intervals={h: r["interval"] for h, r in per.items()}, tests={h: r["test"] for h, r in per.items()})
