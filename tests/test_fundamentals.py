"""Offline checks for quarterly figures from XBRL facts. Run: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fundamentals as fu  # noqa: E402


def facts(rows):
    return {"facts": {"us-gaap": {"Revenues": {"units": {"USD": rows}}}}}


def r(start, end, val, filed):
    return {"start": start, "end": end, "val": val, "filed": filed}


ROWS = [
    r("2022-01-01", "2022-03-31", 100, "2022-04-30"),
    r("2022-04-01", "2022-06-30", 110, "2022-07-30"),
    r("2022-07-01", "2022-09-30", 120, "2022-10-30"),
    r("2022-01-01", "2022-12-31", 460, "2023-02-15"),      # full year only: Q4 = 460 - 330 = 130
    r("2023-01-01", "2023-03-31", 120, "2023-04-30"),
    r("2023-01-01", "2023-03-31", 125, "2024-04-30"),      # later restatement: ignored
    r("2022-01-01", "2022-03-31", 999, "2023-04-30"),      # prior-year figure repeated later: ignored
]


def test_q4_derived_and_first_reported_values_kept():
    q = fu.quarterly(fu.facts_frame(facts(ROWS), "Revenues", "USD"))
    assert q[pd.Timestamp("2022-12-31")] == 130
    assert q[pd.Timestamp("2023-03-31")] == 120
    assert q[pd.Timestamp("2022-03-31")] == 100


def test_growth_matches_nearby_period_ends():
    series = fu.series_for(facts(ROWS), ["Revenues"], "USD", True)
    # a quarter-end reported as Apr 1 still matches the Mar 31 period
    assert abs(fu.growth(series, pd.Timestamp("2023-04-01")) - 0.20) < 1e-9


def test_missing_tag_gives_nan():
    series = fu.series_for(facts(ROWS), ["SalesRevenueNet"], "USD", True)
    assert np.isnan(fu.growth(series, pd.Timestamp("2023-03-31")))
