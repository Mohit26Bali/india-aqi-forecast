"""Model fitting, selecting settings on validation data only, baselines, and metrics."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge

from src.aqi import cpcb

SEED = 42
FIXED_PARAMS = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                    tree_method="hist", n_jobs=1, random_state=SEED)
GRID = {"target": ["delta", "level"], "max_depth": [3, 5, 7], "n_estimators": [200, 500]}
ALERT_AQI = 301          # "Very Poor" or worse


# ------------------------------------------------------------------------------------------------ fitting
def make_model(max_depth: int, n_estimators: int) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(max_depth=max_depth, n_estimators=n_estimators, **FIXED_PARAMS)


def _label(frame: pd.DataFrame, target: str) -> pd.Series:
    """'delta' learns the change from today's AQI, 'level' learns tomorrow's AQI directly."""
    return frame["aqi_next"] - frame["aqi_today"] if target == "delta" else frame["aqi_next"]


def fit(frame: pd.DataFrame, features: list[str], target: str, max_depth: int, n_estimators: int) -> xgb.XGBRegressor:
    model = make_model(max_depth, n_estimators)
    model.fit(frame[features], _label(frame, target))
    return model


def predict(model, frame: pd.DataFrame, features: list[str], target: str) -> np.ndarray:
    raw = model.predict(frame[features])
    aqi = raw + frame["aqi_today"].to_numpy() if target == "delta" else raw
    return np.clip(aqi, 0, 500)


def select_on_validation(fit_part: pd.DataFrame, val_part: pd.DataFrame, features: list[str]) -> dict:
    """Tries every setting in GRID, trained on the early training years and scored on the last training year."""
    rows = []
    for target, depth, trees in itertools.product(GRID["target"], GRID["max_depth"], GRID["n_estimators"]):
        model = fit(fit_part, features, target, depth, trees)
        pred = predict(model, val_part, features, target)
        rows.append({"target": target, "max_depth": depth, "n_estimators": trees,
                     "validation_mae": float(np.mean(np.abs(val_part["aqi_next"].to_numpy() - pred)))})
    grid = sorted(rows, key=lambda r: (r["validation_mae"], r["max_depth"], r["n_estimators"]))
    best = grid[0]
    return {"target": best["target"], "max_depth": best["max_depth"], "n_estimators": best["n_estimators"], "grid": grid}


# ------------------------------------------------------------------------------------------------ baselines
def persistence(frame: pd.DataFrame) -> np.ndarray:
    return frame["aqi_today"].to_numpy()


def weekly_mean(frame: pd.DataFrame) -> np.ndarray:
    return frame["aqi_mean7"].fillna(frame["aqi_today"]).to_numpy()


def ridge_forecaster(train: pd.DataFrame, features: list[str]):
    """A plain linear autoregression on the AQI features only: the 'no machine learning needed' reference."""
    cols = [c for c in features if c.startswith("aqi_")]

    def prep(frame):
        return frame[cols].apply(lambda col: col.fillna(frame["aqi_today"]))

    model = Ridge(alpha=1.0).fit(prep(train), train["aqi_next"])
    return lambda frame: np.clip(model.predict(prep(frame)), 0, 500)


# ------------------------------------------------------------------------------------------------ metrics
def _r2(y, p):
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1 - ss_res / ss_tot if ss_tot > 0 else None


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    by, bp = cpcb.bucket(y), cpcb.bucket(p)
    alert_true, alert_pred = y >= ALERT_AQI, p >= ALERT_AQI
    tp = int((alert_true & alert_pred).sum())
    return {
        "n": int(len(y)),
        "r2": _r2(y, p),
        "mae": float(np.mean(np.abs(y - p))),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "category_exact": float(np.mean(by == bp)),
        "category_within_one": float(np.mean(np.abs(by - bp) <= 1)),
        "alert_days": int(alert_true.sum()),
        "alert_recall": tp / alert_true.sum() if alert_true.any() else None,
        "alert_precision": tp / alert_pred.sum() if alert_pred.any() else None,
    }


def block_bootstrap_skill(y, p_model, p_base, blocks, n=1000, seed=SEED) -> dict:
    """
    95% range for 'skill' = 1 - MAE(model) / MAE(baseline). Whole weeks are resampled together (days within a week
    are not independent), and the model and the baseline are always scored on the same resampled days.
    """
    y, p_model, p_base, blocks = map(np.asarray, (y, p_model, p_base, blocks))
    ids, inverse = np.unique(blocks, return_inverse=True)
    err_m = np.bincount(inverse, weights=np.abs(y - p_model))
    err_b = np.bincount(inverse, weights=np.abs(y - p_base))
    count = np.bincount(inverse).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(n, len(ids)))
    skill = 1 - err_m[draws].sum(axis=1) / err_b[draws].sum(axis=1)
    mae_gap = (err_b[draws].sum(axis=1) - err_m[draws].sum(axis=1)) / count[draws].sum(axis=1)
    return {"skill": [float(np.percentile(skill, 2.5)), float(np.percentile(skill, 97.5))],
            "mae_improvement": [float(np.percentile(mae_gap, 2.5)), float(np.percentile(mae_gap, 97.5))],
            "resamples": int(n), "blocks": int(len(ids))}
