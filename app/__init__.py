"""Flask app factory. Run with:  python -m app"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from flask import Flask, jsonify, render_template, request

from app import explain, service
from src.aqi import cpcb

ROOT = Path(__file__).resolve().parents[1]
RATE_LIMIT, RATE_WINDOW = 60, 60.0       # requests per client per window (seconds) on the API


class RateLimiter:
    def __init__(self, limit: int, window: float):
        self.limit, self.window = limit, window
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, client: str) -> bool:
        now = time.monotonic()
        with self.lock:
            q = self.hits[client]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True


def create_app(root: Path = ROOT, rate_limit: int = RATE_LIMIT) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024          # a request is a few hundred bytes
    card = json.loads((root / "models" / "model_card.json").read_text(encoding="utf-8"))
    metrics = json.loads((root / "reports" / "metrics.json").read_text(encoding="utf-8"))
    features, cities, horizons = card["features"], card["cities"], card["horizons"]
    models, explainers = {}, {}
    for h in horizons:
        models[h] = xgb.XGBRegressor()
        models[h].load_model(str(root / "models" / f"aqi_forecaster_h{h}.json"))
        explainers[h] = shap.TreeExplainer(models[h])
    limiter = RateLimiter(rate_limit, RATE_WINDOW)
    log_path = os.environ.get("AQI_LOG_DB")

    def log(city, date, forecast):
        if not log_path:
            return
        with sqlite3.connect(log_path) as db:
            db.execute("create table if not exists predictions (ts text default current_timestamp, city text, date text, forecast real)")
            db.execute("insert into predictions (city, date, forecast) values (?, ?, ?)", (city, date, forecast))

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self'; script-src 'self'; frame-ancestors 'none'"
        return response

    def error(message: str, status: int):
        return jsonify({"error": message}), status

    @app.errorhandler(404)
    def not_found(_):
        return error("not found", 404) if request.path.startswith("/api/") else (render_template("about.html", metrics=metrics, card=card, missing=True), 404)

    @app.errorhandler(405)
    def wrong_method(_):
        return error("method not allowed", 405)

    @app.errorhandler(413)
    def too_large(_):
        return error("request too large", 413)

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def home():
        return render_template("index.html", cities=cities)

    @app.get("/about")
    def about():
        return render_template("about.html", metrics=metrics, card=card, missing=False)

    # ------------------------------------------------------------------ API
    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "cities": len(cities), "model": card["task"]})

    @app.get("/api/cities")
    def city_list():
        return jsonify({"cities": cities})

    @app.get("/api/metrics")
    def api_metrics():
        return jsonify({"test": card["test"], "horizons": horizons, "limits": card["limits"]})

    @app.post("/api/predict")
    def predict():
        if not limiter.allow(request.remote_addr or "unknown"):
            return error("too many requests, slow down", 429)
        payload = request.get_json(silent=True)
        if payload is None:
            return error("send a JSON body with Content-Type: application/json", 400)
        try:
            parsed = service.parse(payload, cities)
        except service.ValidationError as exc:
            return error(str(exc), 422)

        row = service.feature_row(parsed, features)
        today = parsed.history[0]
        outlook = []
        for h, info in horizons.items():
            raw = float(models[h].predict(row)[0])
            forecast = float(np.clip(today + raw if info["params"]["target"] == "delta" else raw, 0, 500))
            values = explainers[h].shap_values(row)[0]
            contributions = explain.group({n: float(v) for n, v in zip(features, values)})
            interval = info["prediction_interval"]
            bucket = cpcb.bucket_name(forecast)
            outlook.append({
                "days_ahead": int(h), "date": str((parsed.date + pd.Timedelta(days=int(h))).date()),
                "aqi": round(forecast, 1), "category": bucket,
                "range_80": [round(min(forecast * interval["low"], 500), 1), round(min(forecast * interval["high"], 500), 1)],
                "range_held_on_test": round(interval["coverage_on_test"], 2),
                "advice": explain.ADVICE.get(bucket, ""),
                "explanation": explain.sentence(contributions, today, forecast, info["params"]["target"], int(h)),
                "contributions": contributions[:6],
            })
        log(parsed.city, str(parsed.date.date()), outlook[0]["aqi"])
        return jsonify({
            "city": parsed.city, "date": str(parsed.date.date()),
            "today": {"aqi": round(today, 1), "category": cpcb.bucket_name(today)},
            "outlook": outlook,
            "notes": parsed.notes,
            "caveat": "Forecast from a model trained on 2015-2020 city data; the further ahead, the less certain. Not for health or regulatory decisions.",
        })

    return app
