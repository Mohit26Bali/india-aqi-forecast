import numpy as np
import pandas as pd
import pytest

from src.aqi import data as D, features as F
from tests.conftest import synthetic_panel


def build(raw):
    return F.build(D.daily_calendar(raw))


class TestNoLookahead:
    @pytest.mark.parametrize("t", [30, 90, 150])
    def test_inputs_for_day_t_ignore_everything_after_day_t(self, t):
        raw = synthetic_panel()
        before = build(raw)

        tampered = raw.copy()
        cols = ["AQI"] + D.POLLUTANT_COLUMNS
        for city in raw["City"].unique():
            mask = (tampered["City"] == city) & (tampered["Date"] > raw.loc[raw["City"] == city, "Date"].iloc[t])
            tampered.loc[mask, cols] = tampered.loc[mask, cols] * 7 + 100        # rewrite every later day
        after = build(tampered)

        pd.testing.assert_frame_equal(before.groupby("City").nth(t)[F.FEATURES], after.groupby("City").nth(t)[F.FEATURES])

    def test_the_label_is_tomorrows_aqi_and_the_check_has_teeth(self):
        raw = synthetic_panel()
        frame = build(raw)
        city = frame[frame["City"] == "A"].reset_index(drop=True)
        for h in F.HORIZONS:
            assert city.loc[50, f"aqi_h{h}"] == pytest.approx(city.loc[50 + h, "aqi_today"])
        used = F.usable(frame, 3)
        row = used[(used["City"] == "A") & (used["Date"] == city.loc[50, "Date"])].iloc[0]
        assert row["aqi_next"] == pytest.approx(city.loc[53, "aqi_today"])
        assert row["target_date"] == city.loc[53, "Date"]
        # the label MUST move when tomorrow changes, otherwise the tampering test above would prove nothing
        tampered = raw.copy()
        tampered.loc[(tampered["City"] == "A") & (tampered["Date"] > city.loc[50, "Date"]), "AQI"] += 100
        assert build(tampered).query("City == 'A'").reset_index(drop=True).loc[50, "aqi_h1"] != city.loc[50, "aqi_h1"]

    def test_features_use_only_the_stated_window(self):
        frame = build(synthetic_panel()).query("City == 'A'").reset_index(drop=True)
        assert frame.loc[40, "aqi_lag1"] == pytest.approx(frame.loc[39, "aqi_today"])
        assert frame.loc[40, "aqi_lag7"] == pytest.approx(frame.loc[33, "aqi_today"])
        assert frame.loc[40, "aqi_mean7"] == pytest.approx(frame.loc[34:40, "aqi_today"].mean())
        assert frame.loc[40, "aqi_max3"] == pytest.approx(frame.loc[38:40, "aqi_today"].max())
        assert frame.loc[40, "pm25_lag1"] == pytest.approx(frame.loc[39, "PM2.5"])


class TestCalendarDays:
    def test_a_missing_day_stays_missing_instead_of_pulling_in_an_older_record(self):
        raw = synthetic_panel(days=40, cities=("A",))
        gap_day = raw["Date"].iloc[20]
        frame = build(raw[raw["Date"] != gap_day]).reset_index(drop=True)
        day_after_gap = frame[frame["Date"] == gap_day + pd.Timedelta(days=1)].iloc[0]
        assert np.isnan(day_after_gap["aqi_lag1"])
        assert day_after_gap["aqi_lag2"] == pytest.approx(raw.loc[raw["Date"] == gap_day - pd.Timedelta(days=1), "AQI"].iloc[0])

    def test_rows_without_todays_or_tomorrows_aqi_are_not_used(self):
        raw = synthetic_panel(days=40, cities=("A",))
        raw.loc[10, "AQI"] = np.nan
        used = F.usable(build(raw))
        assert not used["aqi_today"].isna().any() and not used["aqi_next"].isna().any()
        used_week = F.usable(build(raw), 7)
        assert raw["Date"].iloc[3] not in set(used_week["Date"])          # its 7-days-ahead label (day 10) is missing
        assert raw["Date"].iloc[9] not in set(used["Date"])           # its label (day 10) is missing
        assert raw["Date"].iloc[10] not in set(used["Date"])          # its own AQI is missing


class TestSplit:
    def test_train_validation_and_test_do_not_overlap_in_time(self, frame):
        train, test, fit_part, val_part = F.split(frame)
        assert train["target_date"].max() < D.TRAIN_END <= test["Date"].min()
        assert fit_part["target_date"].max() < D.VALIDATION_START
        assert val_part["Date"].min() >= D.VALIDATION_START + pd.Timedelta(days=D.GAP_DAYS)
        assert val_part["target_date"].max() < D.TRAIN_END
        assert set(zip(train["City"], train["Date"])).isdisjoint(set(zip(test["City"], test["Date"])))

    @pytest.mark.parametrize("h", F.HORIZONS)
    def test_no_horizon_lets_a_label_cross_the_train_test_border(self, frame, h):
        train, test, fit_part, val_part = F.split(frame, h)
        assert (train["Date"] + pd.Timedelta(days=h)).max() < D.TRAIN_END
        assert (train["target_date"] == train["Date"] + pd.Timedelta(days=h)).all()
        assert test["Date"].min() >= D.TRAIN_END and len(test) > 5000
        assert (val_part["target_date"] < D.TRAIN_END).all()

    def test_every_modelled_city_is_in_both_train_and_test(self, frame):
        train, test, *_ = F.split(frame)
        assert set(train["City"]) == set(test["City"])
        assert len(set(test["City"])) >= 15


class TestCleaning:
    def test_faulty_cities_dropped_and_ceiling_applied(self, prepared):
        _, report = prepared
        assert "Ahmedabad" in report["dropped_faulty_cities"]
        raw = D.load_raw()
        cleaned, _ = D.clean(raw)
        assert cleaned["AQI"].max() <= 500
        assert "Ahmedabad" not in set(cleaned["City"])

    def test_nothing_is_imputed(self):
        raw = D.load_raw()
        cleaned, _ = D.clean(raw)
        kept = raw[raw["City"].isin(cleaned["City"].unique())]
        assert cleaned["PM2.5"].isna().sum() >= kept["PM2.5"].isna().sum()
        assert len(cleaned) == len(kept)

    def test_negative_concentrations_become_missing(self):
        raw = synthetic_panel(days=10, cities=("A",))
        raw.loc[3, "PM2.5"] = -5
        cleaned, _ = D.clean(raw)
        assert np.isnan(cleaned.loc[3, "PM2.5"])
