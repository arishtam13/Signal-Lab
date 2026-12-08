"""Offline checks for the text cleaner. Run: python -m pytest tests"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import clean  # noqa: E402

RELEASE = """<html><body>
<p>Exhibit 99.1</p>
<p>ACME REPORTS RECORD THIRD QUARTER RESULTS AND RAISES FULL YEAR OUTLOOK</p>
<p>• Revenue of $5.0 billion, up 12 percent from the prior year</p>
<p>Revenue of $5.0 billion, up 12 percent from the prior year</p>
<p>NEW YORK, Oct 20 -- Acme today reported third quarter revenue of $5.0 billion, driven by strong</p>
<p>demand across every segment and continued pricing gains in our largest markets.</p>
<p>"We delivered another strong quarter and are raising our outlook," said the Chief Executive Officer.</p>
<p>Acme will host a conference call at 8:30 a.m. ET to discuss these results with investors.</p>
<p>About Acme</p>
<p>Acme makes things for people who need things, in more than forty countries around the world.</p>
<p>FORWARD-LOOKING STATEMENTS</p>
<p>This release contains forward-looking statements that involve risks and uncertainties of many kinds.</p>
<table><tr><td>Revenue</td><td>5,000</td></tr></table>
</body></html>"""

TENQ = """<html><body>
<p>Item 2. Management's Discussion and Analysis ........ 14</p>
<p>Item 3. Quantitative and Qualitative Disclosures About Market Risk ........ 30</p>
<p>Item 1. Financial Statements</p>
<p>Net revenue was recognized when control of goods transferred to customers during the period shown.</p>
<p>Item 2. Management's Discussion and Analysis of Financial Condition and Results of Operations</p>
<p>Revenue increased 12% in the quarter as demand improved across all of our operating segments.</p>
<p>See Management's Discussion and Analysis in our annual report for more on our critical accounting estimates.</p>
<p>Operating margin expanded by 80 basis points, reflecting pricing actions and lower freight costs.</p>
<p>Item 3. Quantitative and Qualitative Disclosures About Market Risk</p>
<p>There have been no material changes to our market risk exposures since the end of last year.</p>
</body></html>"""


def blocks_from(html, tmp_path):
    f = tmp_path / "doc.htm"
    f.write_text(html)
    return clean.html_blocks(f)


def test_release_keeps_narrative_only(tmp_path):
    paras = clean.release_narrative(blocks_from(RELEASE, tmp_path))
    text = " ".join(paras)
    assert "RAISES FULL YEAR OUTLOOK" in text
    assert "driven by strong demand across every segment" in text   # split line re-joined
    assert sum("Revenue of $5.0 billion" in p for p in paras) == 1   # bullet duplicate removed
    assert "conference call" not in text.lower()
    assert "forty countries" not in text                            # stopped at "About Acme"
    assert "forward-looking" not in text.lower()
    assert "5,000" not in text                                       # tables removed


def test_mdna_skips_contents_and_cross_references(tmp_path):
    paras = clean.mdna_section(blocks_from(TENQ, tmp_path))
    assert paras[0].startswith("Revenue increased 12%")
    assert paras[-1].startswith("Operating margin expanded")
    assert not any("control of goods" in p for p in paras)          # Item 1 left out
    assert not any("no material changes" in p for p in paras)       # Item 3 left out


def test_repeated_paragraphs_ignore_changed_numbers():
    rows = []
    docs = {"A1": ["Revenue grew 10% to $5.0 billion driven by strong demand in every region we serve."],
            "A2": ["Revenue grew 4% to $5.2 billion driven by strong demand in every region we serve.",
                   "Demand softened in Europe as customers delayed orders amid economic uncertainty."]}
    for i, (acc, ps) in enumerate(docs.items()):
        for k, t in enumerate(ps):
            rows.append(dict(ticker="X", section="release", accession=acc,
                             filing_date=f"2021-0{i + 1}-01", para=k, text=t))
    out = clean.mark_new(pd.DataFrame(rows)).set_index(["accession", "para"])["is_new"]
    assert out[("A1", 0)] is None                                     # nothing to compare with
    assert out[("A2", 0)] is False or out[("A2", 0)] == False         # same sentence, new numbers
    assert out[("A2", 1)] == True
