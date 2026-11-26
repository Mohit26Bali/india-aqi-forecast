import numpy as np
import pandas as pd
import pytest

from src.aqi import data as D, features as F, model as M, pipeline as P
from app import service


@pytest.fixture(scope="module")
def run_a(frame):
    return P.run(frame, bootstrap_resamples=20, with_nowcast=False, horizons=(1,))


class TestTestSetIsTouchedOnce:
    def test_changing_the_test_years_changes_nothing_that_was_chosen(self, frame, run_a):
        """The regression test for the old leaks: city means and medians were computed on all years."""
        tampered = frame.copy()
        test_rows = tampered["Date"] >= D.TRAIN_END
        numeric = [c for c in F.FEATURES + [f"aqi_h{h}" for h in F.HORIZONS] if c not in F.CALENDAR]
        rng = np.random.default_rng(1)
        tampered.loc[test_rows, numeric] = rng.uniform(5, 400, size=(int(test_rows.sum()), len(numeric)))
        other = P.run(tampered, bootstrap_resamples=20, with_nowcast=False, horizons=(1,))

        assert run_a.metrics["selection"] == other.metrics["selection"]        # settings and the whole validation grid
        assert run_a.interval == other.interval                                # prediction range
        assert run_a.metrics["test"]["xgboost"]["mae"] != other.metrics["test"]["xgboost"]["mae"]   # ...while the test score does move

    def test_running_twice_gives_identical_results(self, frame, run_a):
        assert P.run(frame, bootstrap_resamples=20, with_nowcast=False, horizons=(1,)).metrics == run_a.metrics

    def test_results_are_consistent(self, run_a):
        m = run_a.metrics["test"]
        for key, row in m.items():
            assert 0 <= row["category_within_one"] <= 1
            assert row["mae"] > 0 and row["n"] == run_a.metrics["split"]["test_rows"]
        assert m["persistence"]["skill_vs_persistence"] == pytest.approx(0)
        assert set(run_a.test["City"]) == set(run_a.metrics["split"]["cities"])

    def test_the_model_beats_persistence_by_more_than_noise(self, run_a):
        """If this fails the headline claim of the README is gone."""
        ci = run_a.metrics["skill_ci95"]["xgboost"]["skill"]
        assert ci[0] > 0.05


class TestHorizons:
    @pytest.fixture(scope="class")
    def week(self, frame):
        return P.run(frame, bootstrap_resamples=20, with_nowcast=False, horizons=(1, 4, 7))

    def test_each_horizon_is_scored_on_its_own_labels_and_tuned_on_validation_only(self, week):
        assert set(week.metrics["by_horizon"]) == {"1", "4", "7"}
        for h, block in week.metrics["by_horizon"].items():
            assert block["params"]["max_depth"] in (3, 5, 7)
            assert block["prediction_interval"]["coverage_on_test"] == pytest.approx(0.8, abs=0.06)
            assert (week.tests[int(h)]["target_date"] - week.tests[int(h)]["Date"]).dt.days.eq(int(h)).all()

    def test_a_longer_horizon_is_harder_and_still_beats_same_as_today(self, week):
        by = week.metrics["by_horizon"]
        assert by["1"]["test"]["xgboost"]["mae"] < by["4"]["test"]["xgboost"]["mae"] < by["7"]["test"]["xgboost"]["mae"] + 1
        for h in by:
            assert by[h]["skill_ci95"]["xgboost"]["skill"][0] > 0.03, h

    def test_filling_a_blank_history_still_beats_same_as_today_at_every_horizon(self, week):
        for h, block in week.metrics["by_horizon"].items():
            check = block["blank_history_check"]
            assert check["model_mae_history_left_blank"] < check["persistence_mae"], h
            assert check["model_mae_history_left_blank"] >= check["model_mae_full_history"], h

    def test_the_one_day_headline_equals_the_one_day_horizon(self, week):
        assert week.metrics["test"] == week.metrics["by_horizon"]["1"]["test"]


class TestAppFeaturesMatchTrainingFeatures:
    def test_a_form_filled_with_a_real_week_builds_the_same_row_as_training(self, frame, run_a):
        cities = run_a.metrics["split"]["cities"]
        by_city = {c: g.set_index("Date") for c, g in frame.groupby("City")}
        checked = 0
        for _, row in run_a.test.sample(300, random_state=3).iterrows():
            g = by_city[row["City"]]
            days = [row["Date"] - pd.Timedelta(days=k) for k in range(8)]
            if not all(d in g.index for d in days):
                continue
            history = [g.loc[d, "aqi_today"] for d in days]
            pm = [g.loc[d, "PM2.5"] for d in days[:7]]
            payload = {"city": row["City"], "date": str(row["Date"].date()),
                       "aqi_history": [None if np.isnan(v) else float(v) for v in history],
                       "pollutants": {p: float(row[p]) for p in D.POLLUTANT_COLUMNS if not np.isnan(row[p])},
                       "pm25_history": [None if np.isnan(v) else float(v) for v in pm]}
            if np.isnan(history).any() or np.isnan(pm).any():       # the app fills gaps; training leaves them missing
                continue
            built = service.feature_row(service.parse(payload, cities), F.FEATURES).iloc[0]
            expected = row[F.FEATURES].astype(float)
            pd.testing.assert_series_equal(built.astype(float), expected, check_names=False, rtol=1e-9, atol=1e-9)
            checked += 1
        assert checked >= 30


class TestMetrics:
    def test_perfect_forecast(self):
        y = np.array([40.0, 120, 250, 350, 450])
        m = M.metrics(y, y)
        assert m["mae"] == 0 and m["r2"] == 1 and m["category_exact"] == 1

    def test_category_and_alert_counts(self):
        y = np.array([100.0, 350, 350, 100])
        p = np.array([100.0, 350, 100, 350])                    # one alert caught, one missed, one false alarm
        m = M.metrics(y, p)
        assert m["alert_days"] == 2 and m["alert_recall"] == 0.5 and m["alert_precision"] == 0.5

    def test_bootstrap_is_repeatable_and_brackets_the_estimate(self):
        rng = np.random.default_rng(0)
        y = rng.uniform(50, 300, 700)
        base = y + rng.normal(0, 30, 700)
        model = y + rng.normal(0, 15, 700)
        blocks = np.arange(700) // 7
        a = M.block_bootstrap_skill(y, model, base, blocks, n=300)
        assert a == M.block_bootstrap_skill(y, model, base, blocks, n=300)
        point = 1 - np.abs(y - model).mean() / np.abs(y - base).mean()
        assert a["skill"][0] <= point <= a["skill"][1]

    def test_a_model_no_better_than_the_baseline_has_a_range_that_includes_zero(self):
        rng = np.random.default_rng(5)
        y = rng.uniform(50, 300, 700)
        noise = rng.normal(0, 20, (2, 700))
        ci = M.block_bootstrap_skill(y, y + noise[0], y + noise[1], np.arange(700) // 7, n=400)["skill"]
        assert ci[0] < 0 < ci[1]

    def test_persistence_and_weekly_mean(self):
        frame = pd.DataFrame({"aqi_today": [100.0, 200.0], "aqi_mean7": [np.nan, 150.0]})
        assert M.persistence(frame).tolist() == [100, 200]
        assert M.weekly_mean(frame).tolist() == [100, 150]
