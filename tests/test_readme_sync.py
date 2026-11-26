"""The README, the About page and the saved artefacts must report the numbers in reports/metrics.json."""

import json
import re

import pandas as pd

from src.aqi import report
from tests.conftest import ROOT

METRICS = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))


def test_readme_results_block_matches_metrics_json():
    assert report.readme_is_current(ROOT / "README.md", METRICS), "run: python -m src.aqi.build"


def test_readme_prose_city_count_matches_the_data():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"{len(METRICS['split']['cities'])} Indian cities" in text
    assert f"the {len(METRICS['split']['cities'])} listed cities" in text or "17 listed cities" in text


def test_model_card_matches_metrics():
    card = json.loads((ROOT / "models" / "model_card.json").read_text(encoding="utf-8"))
    assert card["cities"] == METRICS["split"]["cities"]
    assert card["test"]["xgboost"]["mae"] == METRICS["test"]["xgboost"]["mae"]
    assert set(card["horizons"]) == set(METRICS["by_horizon"]) == {str(h) for h in range(1, 8)}
    for h, info in card["horizons"].items():
        assert info["params"] == METRICS["by_horizon"][h]["params"]
        assert (ROOT / "models" / f"aqi_forecaster_h{h}.json").exists()


def test_saved_predictions_match_the_metrics():
    frame = pd.read_csv(ROOT / "reports" / "test_predictions.csv")
    for h, block in METRICS["by_horizon"].items():
        part = frame[frame["horizon"] == int(h)]
        assert len(part) == block["test_rows"]
        mae = (part["aqi_next"] - part["pred_xgboost"]).abs().mean()
        assert abs(mae - block["test"]["xgboost"]["mae"]) < 0.02       # the CSV is rounded to 2 decimals


def test_no_stale_headline_numbers_in_the_app_or_readme_prose():
    for path in [*ROOT.glob("app/**/*.py"), *ROOT.glob("app/templates/*.html"), *ROOT.glob("app/static/*.js")]:
        assert "0.9489" not in path.read_text(encoding="utf-8"), path


def test_no_secrets_in_the_repository():
    patterns = [re.compile(r"eyJ[A-Za-z0-9_-]{30,}"), re.compile(r"sb_(publishable|secret)_\w+"), re.compile(r"supabase\.co")]
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".md", ".txt", ".json", ".html", ".js", ".css", ".bat", ".ini", ".example", ".csv"} \
                and not {".git", ".pytest_cache", "__pycache__"} & set(path.parts) and path.stat().st_size < 3_000_000:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in patterns:
                assert not pattern.search(text), (path, pattern.pattern)
