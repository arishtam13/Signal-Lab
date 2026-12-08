"""Offline checks for the collector's logic (no network). Run: python -m pytest tests"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import collect  # noqa: E402


def fake_submissions():
    rows = [
        # accession, filingDate, reportDate, acceptance, form, items, primaryDocument
        ("0001-20-000001", "2020-11-05", "2020-09-30", "2020-11-05T16:05:00.000Z", "10-Q", "", "q3-2020.htm"),
        ("0001-21-000001", "2021-01-28", "2021-01-28", "2021-01-28T16:30:00.000Z", "8-K", "2.02,9.01", "8k.htm"),
        ("0001-21-000002", "2021-02-10", "2020-12-31", "2021-02-10T16:01:00.000Z", "10-K", "", "10k-2020.htm"),
        ("0001-21-000003", "2021-03-15", "2021-03-15", "2021-03-15T08:00:00.000Z", "8-K", "5.02", "8k-exec.htm"),
        ("0001-21-000004", "2021-04-29", "2021-04-29", "2021-04-29T16:30:00.000Z", "8-K", "2.02,9.01", "8k.htm"),
        ("0001-21-000005", "2021-04-30", "2021-04-30", "2021-04-30T07:00:00.000Z", "8-K", "2.02", "8k-dup.htm"),
        ("0001-21-000006", "2021-05-05", "2021-03-31", "2021-05-05T16:02:00.000Z", "10-Q", "", "q1-2021.htm"),
    ]
    return pd.DataFrame(rows, columns=collect.COLUMNS)


def test_release_matched_to_prior_quarter():
    t = collect.build_company_table(fake_submissions(), "TEST", 1, "Technology", start="2021-01-01")
    rel = t[t["kind"] == "release"].set_index("accession")
    # The 10-K's period end (Dec 31) is known even though it is filed after the release.
    assert rel.loc["0001-21-000001", "period_end"] == pd.Timestamp("2020-12-31")
    assert rel.loc["0001-21-000004", "period_end"] == pd.Timestamp("2021-03-31")


def test_non_earnings_8k_excluded_and_duplicates_flagged():
    t = collect.build_company_table(fake_submissions(), "TEST", 1, "Technology", start="2021-01-01")
    assert "0001-21-000003" not in set(t["accession"])
    dup = t.set_index("accession")["duplicate"]
    # Before downloading, the latest release in a quarter is kept.
    assert dup["0001-21-000004"] and not dup["0001-21-000005"]


def test_duplicates_prefer_biggest_download(tmp_path):
    t = collect.build_company_table(fake_submissions(), "TEST", 1, "Technology", start="2021-01-01")
    big, small = tmp_path / "big.htm", tmp_path / "small.htm"
    big.write_text("x" * 5000)
    small.write_text("x" * 100)
    t["status"] = "ok"
    t["local_path"] = ""
    t.loc[t["accession"] == "0001-21-000004", "local_path"] = str(big)
    t.loc[t["accession"] == "0001-21-000005", "local_path"] = str(small)
    dup = collect.mark_duplicates(t).set_index("accession")["duplicate"]
    assert not dup["0001-21-000004"] and dup["0001-21-000005"]


def test_recent_release_gets_estimated_quarter():
    subs = fake_submissions()
    subs.loc[len(subs)] = ["0001-21-000007", "2021-07-29", "2021-07-29", "", "8-K", "2.02", "8k.htm"]
    t = collect.build_company_table(subs, "TEST", 1, "Technology", start="2021-01-01").set_index("accession")
    assert t.loc["0001-21-000007", "period_end"] == pd.Timestamp("2021-06-30")
    assert t.loc["0001-21-000007", "period_estimated"]


def test_start_date_filter_keeps_lookback_out():
    t = collect.build_company_table(fake_submissions(), "TEST", 1, "Technology", start="2021-01-01")
    assert t["filing_date"].min() >= pd.Timestamp("2021-01-01")


def test_find_exhibit_prefers_99_1():
    html = """<table class="tableFile">
    <tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>
    <tr><td>1</td><td>8-K</td><td><a href="/ix?doc=/Archives/edgar/data/1/000/main8k.htm">main8k.htm</a></td><td>8-K</td><td>1</td></tr>
    <tr><td>2</td><td>Slides</td><td><a href="/Archives/edgar/data/1/000/ex992.htm">ex992.htm</a></td><td>EX-99.2</td><td>1</td></tr>
    <tr><td>3</td><td>Press release</td><td><a href="/Archives/edgar/data/1/000/ex991.htm">ex991.htm</a></td><td>EX-99.1</td><td>1</td></tr>
    </table>"""
    assert collect.find_exhibit(html) == "ex991.htm"
