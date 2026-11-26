import numpy as np
import pandas as pd
import pytest

from src.aqi import cpcb


@pytest.mark.parametrize("pollutant,value,expected", [
    ("PM2.5", 0, 0), ("PM2.5", 30, 50), ("PM2.5", 45, 75), ("PM2.5", 60, 100), ("PM2.5", 90, 200), ("PM2.5", 120, 300), ("PM2.5", 250, 400),
    ("PM10", 100, 100), ("PM10", 175, 150), ("PM10", 430, 400),
    ("NO2", 40, 50), ("NO2", 80, 100),
    ("CO", 1, 50), ("CO", 1.5, 75), ("CO", 2, 100), ("CO", 10, 200),
    ("O3", 100, 100), ("SO2", 380, 200), ("NH3", 400, 100),
])
def test_sub_index_matches_hand_worked_values(pollutant, value, expected):
    assert cpcb.sub_index(pollutant, [value])[0] == pytest.approx(expected)


def test_values_past_the_table_are_capped_at_500_and_negatives_are_missing():
    assert cpcb.sub_index("PM2.5", [5000])[0] == 500
    assert np.isnan(cpcb.sub_index("PM2.5", [-1])[0])
    assert np.isnan(cpcb.sub_index("PM2.5", [np.nan])[0])


def test_aqi_is_the_largest_sub_index():
    row = pd.DataFrame([{"PM2.5": 60, "PM10": 100, "NO2": 80, "CO": 2.0}])     # 100, 100, 100, 100
    assert cpcb.aqi_from_pollutants(row).iloc[0] == pytest.approx(100)
    row = pd.DataFrame([{"PM2.5": 120, "PM10": 100, "NO2": 40}])               # 300, 100, 50
    assert cpcb.aqi_from_pollutants(row).iloc[0] == pytest.approx(300)


def test_needs_three_pollutants_and_one_particulate():
    two = pd.DataFrame([{"PM2.5": 60, "PM10": 100}])
    assert np.isnan(cpcb.aqi_from_pollutants(two).iloc[0])
    no_particulate = pd.DataFrame([{"NO2": 60, "CO": 1, "O3": 80}])
    assert np.isnan(cpcb.aqi_from_pollutants(no_particulate).iloc[0])
    ok = pd.DataFrame([{"PM2.5": 60, "NO2": 60, "CO": 1}])
    assert not np.isnan(cpcb.aqi_from_pollutants(ok).iloc[0])


@pytest.mark.parametrize("aqi,expected", [
    (0, "Good"), (50, "Good"), (51, "Satisfactory"), (100, "Satisfactory"), (101, "Moderate"), (200, "Moderate"),
    (201, "Poor"), (300, "Poor"), (301, "Very Poor"), (400, "Very Poor"), (401, "Severe"), (500, "Severe"),
])
def test_category_borders(aqi, expected):
    assert cpcb.bucket_name(aqi) == expected


def test_a_missing_value_has_no_category():
    assert cpcb.bucket(np.array([np.nan]))[0] == -1
    assert cpcb.bucket_name(float("nan")) == "Unknown"
