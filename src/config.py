"""Project settings. Set your SEC User-Agent before running anything."""
import os
from pathlib import Path

# The SEC requires every automated request to say who you are: your name and a
# contact email, e.g. "Jane Doe jane@example.com". Set it in your terminal:
#   export SEC_USER_AGENT="Your Name your@email.com"
USER_AGENT = os.environ.get("SEC_USER_AGENT", "")

# Filings on or after this date are collected (about five years of quarters).
START_DATE = "2021-01-01"

# SEC allows at most 10 requests per second; we stay well under it.
SECONDS_BETWEEN_REQUESTS = 0.15

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
CLEAN = DATA / "clean"
COMPANIES_CSV = DATA / "companies.csv"
FILINGS_CSV = DATA / "filings.csv"
CACHE = DATA / "cache"


def check_user_agent():
    if not USER_AGENT or "@" not in USER_AGENT:
        raise SystemExit(
            "Set your SEC User-Agent first, for example:\n"
            '  export SEC_USER_AGENT="Your Name your@email.com"'
        )
