"""Offline checks for the reaction-day rule. Run: python -m pytest tests"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import reactions as rx  # noqa: E402

# Mon 2024-04-22 .. Fri 2024-04-26, then Mon 2024-04-29
DAYS = pd.DatetimeIndex(["2024-04-22", "2024-04-23", "2024-04-24", "2024-04-25", "2024-04-26", "2024-04-29"])


def day(utc):
    return DAYS[rx.reaction_day(pd.Timestamp(utc), DAYS)].strftime("%Y-%m-%d")


def test_before_the_open_counts_the_same_day():
    assert day("2024-04-23T10:30:00Z") == "2024-04-23"     # 6:30 am New York


def test_after_the_close_counts_the_next_day():
    assert day("2024-04-23T20:05:00Z") == "2024-04-24"     # 4:05 pm New York


def test_late_evening_utc_is_still_the_same_new_york_date():
    assert day("2024-04-24T01:00:00Z") == "2024-04-24"     # 9:00 pm on Apr 23 in New York -> next day, Apr 24


def test_friday_evening_and_weekend_go_to_monday():
    assert day("2024-04-26T20:30:00Z") == "2024-04-29"
    assert day("2024-04-27T14:00:00Z") == "2024-04-29"
