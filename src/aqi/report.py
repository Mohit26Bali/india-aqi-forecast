"""
Writes every reported number to reports/metrics.json, saves the model and a model card, and renders the README results
block from that one file, so the README, the app's About page and the notebook can never disagree.
"""

from __future__ import annotations

import json
import platform
from datetime import date
from pathlib import Path

import pandas as pd
import shap
import sklearn
import xgboost

from src.aqi import data as D, features as F, pipeline as P

ROOT = D.ROOT
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
MODEL_DIR = ROOT / "models"


def assemble(result: P.Result, prep_report: dict, external: dict) -> dict:
    return {
        "generated": date.today().isoformat(),
        "environment": {"python": platform.python_version(), "xgboost": xgboost.__version__, "scikit_learn": sklearn.__version__,
                        "pandas": pd.__version__, "shap": shap.__version__},
        "data": prep_report,
        **result.metrics,
        "external_2022_2024": external,
    }


def write_artifacts(result: P.Result, metrics: dict, root: Path = ROOT) -> None:
    (root / "reports").mkdir(exist_ok=True)
    (root / "models").mkdir(exist_ok=True)
    (root / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    for h, model in result.models.items():                                      # XGBoost's own format, not a pickle
        model.save_model(str(root / "models" / f"aqi_forecaster_h{h}.json"))
    horizons = {}
    for h, m in metrics["by_horizon"].items():
        horizons[h] = {"params": m["params"], "prediction_interval": m["prediction_interval"],
                       "test_mae": m["test"]["xgboost"]["mae"], "persistence_mae": m["test"]["persistence"]["mae"],
                       "error_vs_persistence": -m["test"]["xgboost"]["skill_vs_persistence"]}
    card = {
        "task": metrics["task"],
        "features": F.FEATURES,
        "horizons": horizons,
        "cities": metrics["split"]["cities"],
        "trained_on": f"target dates before {D.TRAIN_END:%Y-%m-%d}",
        "test": {k: {m: v[m] for m in ("label", "mae", "r2", "skill_vs_persistence")} for k, v in metrics["test"].items()},
        "intended_use": "Illustrative 1 to 7 day AQI forecast for the listed cities. Not for health or regulatory decisions.",
        "limits": ["trained on 2015-2020; AQI levels have fallen since (see external check)",
                   "no weather inputs; forecasts further ahead are less certain (see the accuracy-by-horizon table)",
                   "only the cities listed were modelled"],
    }
    (root / "models" / "model_card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    cols = ["City", "Date", "target_date", "aqi_today", "aqi_next", "pred_xgboost", "pred_persistence"]
    frames = [t[cols].assign(horizon=h) for h, t in result.tests.items()]
    pd.concat(frames, ignore_index=True).round(2).to_csv(root / "reports" / "test_predictions.csv", index=False)


# ------------------------------------------------------------------------------------------------ README block
def _f(x, d=1):
    return "n/a" if x is None else f"{x:.{d}f}"


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _range(ci, pct=True):
    return f"{100 * ci[0]:+.1f}% to {100 * ci[1]:+.1f}%" if pct else f"{ci[0]:.1f} to {ci[1]:.1f}"


def readme_block(m: dict) -> str:
    t, ci, split = m["test"], m["skill_ci95"], m["split"]
    ext, rec, data = m["external_2022_2024"], m["reconstruction_of_todays_aqi"], m["data"]
    order = ["xgboost", "xgboost_aqi_only", "linear_ar", "weekly_mean", "persistence"]
    lines = [
        START,
        f"_Generated from `reports/metrics.json` on {m['generated']} by `python -m src.aqi.build`. Do not edit by hand._",
        "",
        f"**Test:** {split['test_from']} to {split['test_to']}, {split['test_rows']:,} city-days across {len(split['cities'])} cities. "
        f"The settings (target type, tree depth, number of trees, prediction range) were chosen on 2018 only; the test years were scored once.",
        "",
        "| Forecast of tomorrow's AQI (1 day ahead) | MAE (AQI points) | R² | Error vs 'tomorrow = today' (95% range) | Category right or one off | Very Poor+ days caught / alerts correct |",
        "|---|---|---|---|---|---|",
    ]
    for k in order:
        s = t[k]
        skill = s["skill_vs_persistence"]
        change = "reference" if k == "persistence" else (f"{-100 * skill:+.1f}%" + (f" ({_range([-ci[k]['skill'][1], -ci[k]['skill'][0]])})" if k in ci else ""))
        bold = "**" if k == "xgboost" else ""
        lines.append(f"| {bold}{s['label']}{bold} | {bold}{_f(s['mae'])}{bold} | {_f(s['r2'], 3)} | {change} | {100 * s['category_within_one']:.1f}% | "
                     f"{_pct(s['alert_recall'])} / {_pct(s['alert_precision'])} |")
    x, p = t["xgboost"], t["persistence"]
    pi = m["prediction_interval"]
    lines += [
        "",
        f"Using today's pollutant readings as well as the AQI history cuts the average error from {_f(p['mae'])} to {_f(x['mae'])} AQI points "
        f"({-100 * x['skill_vs_persistence']:+.0f}%). The AQI history alone does about as well as 'tomorrow = today' "
        f"({-100 * t['xgboost_aqi_only']['skill_vs_persistence']:+.1f}%, range {_range([-ci['xgboost_aqi_only']['skill'][1], -ci['xgboost_aqi_only']['skill'][0]])}), "
        f"so the gain comes from the pollutant readings, mainly PM2.5.",
        "",
        f"The 80% prediction range (forecast × {pi['low']:.2f} to × {pi['high']:.2f}, estimated on 2018) contained the true value on "
        f"{_pct(pi['coverage_on_test'])} of test days.",
        "",
        f"**How far ahead.** One model per horizon, each tuned on 2018 only and scored on the test years. 'Same as today' is the baseline; "
        f"a negative change means the model's average error is lower.",
        "",
        "| Days ahead | XGBoost MAE | 'Same as today' MAE | Error vs 'same as today' (95% range) | AQI history only | MAE if the week's history is left blank | 80% range held | Test days |",
        "|---|---|---|---|---|---|---|---|",
        *[f"| {h} | {_f(v['test']['xgboost']['mae'])} | {_f(v['test']['persistence']['mae'])} | "
          f"{-100 * v['test']['xgboost']['skill_vs_persistence']:+.1f}% ({_range([-v['skill_ci95']['xgboost']['skill'][1], -v['skill_ci95']['xgboost']['skill'][0]])}) | "
          f"{-100 * v['test']['xgboost_aqi_only']['skill_vs_persistence']:+.1f}% | {_f(v['blank_history_check']['model_mae_history_left_blank'])} | "
          f"{_pct(v['prediction_interval']['coverage_on_test'])} | {v['test_rows']:,} |"
          for h, v in m["by_horizon"].items()],
        "",
        "| Where | XGBoost MAE | 'Tomorrow = today' MAE | Days |",
        "|---|---|---|---|",
    ]
    for name, v in m["breakdown"].items():
        if name != "per_city":
            lines.append(f"| {name} | {_f(v['xgboost']['mae'])} | {_f(v['persistence']['mae'])} | {v['xgboost']['n']:,} |")
    s_ext, sk = ext["scores"], ext["skill_ci95"]
    lines += [
        "",
        f"**Independent check, 2022 to 2024** (official CPCB daily AQI, {len(ext['cities'])} cities, {ext['days']:,} days; AQI history only, "
        f"because those files hold no pollutant readings): the model trained on 2015-2020 had MAE {_f(s_ext['model']['mae'])} against "
        f"{_f(s_ext['persistence']['mae'])} for 'tomorrow = today' ({-100 * s_ext['model']['skill_vs_persistence']:+.1f}%, 95% range "
        f"{_range([-sk['skill'][1], -sk['skill'][0]])}). Average AQI in these cities fell by "
        + ", ".join(f"{r['city']} {100 * (r['mean_aqi_2022_2024'] / r['train_mean_aqi_2015_2020'] - 1):+.0f}%" for r in ext["level_shift"])
        + " between the two periods.",
        "",
        "Looking further ahead, the same model's gain over 'same as today' on that 2022-2024 data was "
        + ", ".join(f"{-100 * v['scores']['model']['skill_vs_persistence']:+.1f}% at {h} day{'s' if h != '1' else ''}"
                    for h, v in ext["by_horizon"].items() if h in ("1", "3", "5", "7")) + ".",
        "",
        f"**What the first version measured.** Rebuilding *today's* AQI from *today's* readings is a calculation, not a forecast: on the same "
        f"test days the official formula applied to the readings gives R² {_f(rec['cpcb_formula_applied_to_the_same_days_pollutants']['r2'], 3)} "
        f"(MAE {_f(rec['cpcb_formula_applied_to_the_same_days_pollutants']['mae'])}), and XGBoost on the readings alone gives "
        f"R² {_f(rec['xgboost_from_the_same_days_pollutants']['r2'], 3)}. That is where the old 0.95 came from.",
        "",
        "Features that move the forecast most (mean absolute SHAP value, test sample): "
        + ", ".join(f"`{s['feature']}`" for s in m["top_shap_features"][:6]) + ".",
        "",
        f"Data used: {len(data['cities_modelled'])} cities. Dropped as faulty: "
        + (", ".join(f"{c} ({100 * v:.0f}% of days above 500)" for c, v in data["dropped_faulty_cities"].items()) or "none")
        + f". Left out for too little history before 2019: {', '.join(data['cities_excluded_too_little_history']) or 'none'}.",
        END,
    ]
    return "\n".join(lines)


def update_readme(path: Path, metrics: dict) -> bool:
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"{path} has no {START} ... {END} block")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    new = head + readme_block(metrics) + tail
    if new != text:
        path.write_text(new, encoding="utf-8")
    return new != text


def readme_is_current(path: Path, metrics: dict) -> bool:
    return readme_block(metrics) in path.read_text(encoding="utf-8").replace("\r\n", "\n")
