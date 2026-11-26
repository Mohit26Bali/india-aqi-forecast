import copy

import pytest

from app import create_app, service, explain

GOOD = {
    "city": "Delhi", "date": "2019-11-06",
    "aqi_history": [358, 330, 301, 262, 244, 220, 213, 201],
    "pollutants": {"PM2.5": 235, "PM10": 390, "NO2": 62, "CO": 2.1},
    "pm25_history": [235, 210, 170, 150, 140, 120, 115],
}


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


def post(client, payload, **kw):
    return client.post("/api/predict", json=payload, **kw)


class TestPages:
    def test_pages_render(self, client):
        assert client.get("/").status_code == 200
        assert b"Delhi" in client.get("/").data
        about = client.get("/about")
        assert about.status_code == 200 and b"tomorrow = today" in about.data

    def test_health_cities_metrics(self, client):
        assert client.get("/api/health").get_json()["status"] == "ok"
        assert "Delhi" in client.get("/api/cities").get_json()["cities"]
        assert "xgboost" in client.get("/api/metrics").get_json()["test"]

    def test_unknown_pages(self, client):
        assert client.get("/nope").status_code == 404
        r = client.get("/api/nope")
        assert r.status_code == 404 and r.get_json() == {"error": "not found"}
        assert client.get("/api/predict").status_code == 405

    def test_security_headers_and_debug_off(self, client):
        r = client.get("/")
        assert r.headers["X-Content-Type-Options"] == "nosniff"
        assert "default-src 'self'" in r.headers["Content-Security-Policy"]
        assert create_app().debug is False


class TestPredict:
    def test_happy_path(self, client):
        r = post(client, GOOD)
        assert r.status_code == 200
        body = r.get_json()
        assert body["today"]["category"] == "Very Poor"
        days = body["outlook"]
        assert [d["days_ahead"] for d in days] == [1, 2, 3, 4, 5, 6, 7]
        assert [d["date"] for d in days] == [f"2019-11-{6 + k:02d}" for k in range(1, 8)]
        for d in days:
            assert 0 <= d["aqi"] <= 500
            low, high = d["range_80"]
            assert low <= d["aqi"] <= high
            assert 1 <= len(d["contributions"]) <= 6 and d["advice"]
        assert days[0]["explanation"].startswith("Tomorrow's AQI is forecast at")
        assert days[3]["explanation"].startswith("The AQI 4 days from now is forecast at")
        assert body["notes"] == []

    def test_the_further_ahead_the_wider_the_range(self, client):
        days = post(client, GOOD).get_json()["outlook"]
        width = [(d["range_80"][1] - d["range_80"][0]) / d["aqi"] for d in days]
        assert width[-1] >= width[0] * 0.9          # relative width does not shrink as the horizon grows

    def test_dates_in_2026_work(self, client):
        r = post(client, {**GOOD, "date": "2026-11-26"})
        assert r.status_code == 200 and r.get_json()["outlook"][0]["date"] == "2026-11-27"

    def test_forecast_follows_the_inputs_in_the_obvious_direction(self, client):
        clean = copy.deepcopy(GOOD)
        clean["aqi_history"] = [60, 62, 58, 64, 61, 59, 63, 60]
        clean["pollutants"] = {"PM2.5": 25, "PM10": 50, "NO2": 20, "CO": 0.5}
        clean["pm25_history"] = [25, 26, 24, 25, 27, 24, 25]
        assert post(client, clean).get_json()["outlook"][0]["aqi"] < post(client, GOOD).get_json()["outlook"][0]["aqi"]

    def test_works_with_no_pollutants_and_says_so_when_history_is_short(self, client):
        r = post(client, {"city": "Mumbai", "date": "2020-02-01", "aqi_history": [110, 105]})
        assert r.status_code == 200
        assert "missing" in " ".join(r.get_json()["notes"]) and len(r.get_json()["outlook"]) == 7

    def test_todays_aqi_is_calculated_from_pollutants_when_blank(self, client):
        r = post(client, {"city": "Delhi", "date": "2019-12-01", "pollutants": {"PM2.5": 60, "PM10": 100, "NO2": 80}})
        body = r.get_json()
        assert r.status_code == 200 and body["today"]["aqi"] == pytest.approx(100, abs=1)
        assert any("calculated" in n for n in body["notes"])

    @pytest.mark.parametrize("change,fragment", [
        ({"city": "Atlantis"}, "city must be one of"),
        ({"city": "<script>alert(1)</script>"}, "city must be one of"),
        ({"date": "not-a-date"}, "date must look like"),
        ({"date": "1990-01-01"}, "date must look like"),
        ({"aqi_history": [-5, 100]}, "between 0 and"),
        ({"aqi_history": [9999]}, "between 0 and"),
        ({"aqi_history": ["abc"]}, "must be a number"),
        ({"aqi_history": [True]}, "must be a number"),
        ({"aqi_history": list(range(9))}, "at most 8"),
        ({"aqi_history": "100"}, "list"),
        ({"pollutants": {"PM2.5": -1}}, "between 0 and"),
        ({"pollutants": {"Radon": 3}}, "unknown pollutant"),
        ({"pollutants": []}, "object"),
        ({"pm25_history": [1] * 8}, "at most 7"),
    ])
    def test_bad_input_is_rejected_with_a_clear_message(self, client, change, fragment):
        payload = {**GOOD, **change}
        r = post(client, payload)
        assert r.status_code == 422, r.get_data(as_text=True)
        assert fragment in r.get_json()["error"]
        assert "<script>" not in r.get_data(as_text=True)

    def test_non_finite_numbers_are_rejected(self, client):
        r = client.post("/api/predict", data='{"city": "Delhi", "date": "2019-11-06", "aqi_history": [NaN, 100]}',
                        content_type="application/json")
        assert r.status_code == 422

    def test_no_aqi_and_too_few_pollutants_is_an_error(self, client):
        r = post(client, {"city": "Delhi", "date": "2019-11-06", "pollutants": {"PM2.5": 80}})
        assert r.status_code == 422 and "at least three" in r.get_json()["error"]

    def test_not_json_and_oversized_bodies(self, client):
        assert client.post("/api/predict", data="hello", content_type="text/plain").status_code == 400
        assert client.post("/api/predict", data="x" * 30000, content_type="application/json").status_code == 413
        assert post(client, [1, 2, 3]).status_code == 422

    def test_rate_limit(self):
        limited = create_app(rate_limit=3).test_client()
        codes = [post(limited, GOOD).status_code for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429]


class TestBlankHistory:
    """Regression test for a real bug: with the history boxes blank, the day-2 forecast used to collapse (397 -> 280 -> 354)."""

    def test_a_blank_history_gives_a_steady_outlook_not_a_collapse(self, client):
        body = {"city": "Delhi", "date": "2026-11-27", "aqi_history": [385],
                "pollutants": {"PM2.5": 230, "PM10": 322, "NO2": 64, "CO": 3.5, "SO2": 21, "O3": 6}}
        days = [d["aqi"] for d in post(client, body).get_json()["outlook"]]
        assert min(days) > 0.75 * 385 and max(days) < 1.25 * 385, days
        assert max(abs(a - b) for a, b in zip(days, days[1:])) < 0.2 * 385, days     # no day-to-day jump of more than 20%

    def test_it_agrees_with_a_history_that_says_nothing_changed(self, client):
        base = {"city": "Delhi", "date": "2026-11-27", "pollutants": {"PM2.5": 230, "PM10": 322}}
        blank = post(client, {**base, "aqi_history": [385]}).get_json()
        flat = post(client, {**base, "aqi_history": [385] * 8}).get_json()
        assert [d["aqi"] for d in blank["outlook"]] == [d["aqi"] for d in flat["outlook"]]
        assert any("set to today's value" in n for n in blank["notes"])

    def test_it_says_when_no_pollutant_readings_were_given(self, client):
        notes = post(client, {"city": "Delhi", "date": "2026-11-27", "aqi_history": [385] * 8}).get_json()["notes"]
        assert any("No pollutant readings" in n for n in notes)
        assert not any("No pollutant readings" in n for n in post(client, GOOD).get_json()["notes"])

    def test_gaps_in_the_middle_are_filled_between_known_days(self):
        from src.aqi import features as F
        assert F.fill_gaps([100, float("nan"), float("nan"), 400, 400]).tolist() == [100, 200, 300, 400, 400]
        assert F.fill_gaps([385] + [float("nan")] * 7).tolist() == [385.0] * 8
        assert F.fill_gaps([float("nan")] * 3).tolist() != F.fill_gaps([1, 2, 3]).tolist()


class TestExplain:
    def test_groups_time_of_year_features_into_one_effect(self):
        grouped = explain.group({"month_sin": 2.0, "month_cos": 3.0, "doy_sin": 1.0, "aqi_today": 30.0})
        labels = {g["label"]: g["effect"] for g in grouped}
        assert labels["the time of year"] == 6.0 and grouped[0]["label"] == "today's AQI"

    def test_sentence_handles_no_big_effects(self):
        text = explain.sentence([{"label": "x", "effect": 1.0}], 100, 102, "delta")
        assert "No single input" in text

    def test_validation_error_text_is_safe(self):
        with pytest.raises(service.ValidationError):
            service.parse({"city": "X"}, ["Delhi"])
