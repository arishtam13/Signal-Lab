"""Offline checks for FinBERT scoring logic, using a stand-in model (no download). Run: python -m pytest tests"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import score_finbert as sf  # noqa: E402


def fake_predict(texts):
    """Positive if the text says 'strong', negative if it says 'weak', otherwise neutral."""
    out = []
    for t in texts:
        if "strong" in t:
            out.append((0.9, 0.05, 0.05))
        elif "weak" in t:
            out.append((0.05, 0.9, 0.05))
        else:
            out.append((0.1, 0.1, 0.8))
    return out


def test_chunks_split_long_paragraphs():
    assert len(sf.chunks("word " * 450, size=200)) == 3
    assert sf.chunks("") == [""]


def test_long_paragraph_is_length_weighted():
    paras = pd.DataFrame({"text": ["strong " * 300 + "weak " * 100], "words": [400]})
    out = sf.score_paragraphs(paras, fake_predict)
    # 200 strong + (100 strong, 100 weak) split as 200 | 200 words: chunk 1 positive, chunk 2 "strong" wins
    assert out["finbert"].iloc[0] > 0.5


def test_documents_change_and_thin_new_text():
    rows = []
    for acc, date, text, new in [("A1", "2021-01-01", "strong demand " * 60, True),
                                 ("A2", "2021-04-01", "weak demand " * 60, True),
                                 ("A3", "2021-07-01", "weak", True)]:
        rows.append(dict(ticker="X", sector="Tech", accession=acc, filing_date=date, period_end=date,
                         section="release", para=0, text=text, words=len(text.split()), is_new=new))
    scored = sf.score_paragraphs(pd.DataFrame(rows), fake_predict)
    docs = sf.documents(scored).set_index("accession")
    assert docs.loc["A2", "finbert_new_change"] < -1.5       # strong -> weak
    assert pd.isna(docs.loc["A3", "finbert_new"])             # only 1 new word: not scored
