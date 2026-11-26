import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.aqi import data as D, pipeline as P   # noqa: E402


@pytest.fixture(scope="session")
def prepared():
    """The real data, cleaned and turned into features once for the whole test run."""
    return P.prepare(D.load_raw())


@pytest.fixture(scope="session")
def frame(prepared):
    return prepared[0]


def synthetic_panel(days=200, cities=("A", "B"), seed=0) -> pd.DataFrame:
    """A small raw panel (City, Date, AQI, pollutants) for tests that need to change the data and see what moves."""
    rng = np.random.default_rng(seed)
    rows = []
    for city in cities:
        dates = pd.date_range("2018-01-01", periods=days, freq="D")
        aqi = np.clip(120 + np.cumsum(rng.normal(0, 8, days)), 20, 480)
        part = pd.DataFrame({"City": city, "Date": dates, "AQI": aqi})
        for p in D.POLLUTANT_COLUMNS:
            part[p] = np.abs(rng.normal(40, 15, days))
        rows.append(part)
    return pd.concat(rows, ignore_index=True)
