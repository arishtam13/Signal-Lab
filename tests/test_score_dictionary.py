"""Offline checks for dictionary scoring. Run: python -m pytest tests"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import score_dictionary as sd  # noqa: E402

POS, NEG, UNC = {"strong", "record", "growth"}, {"decline", "weak", "loss"}, {"uncertain", "may"}


def test_counts_and_negation():
    n, pos, neg, unc = sd.count("Record revenue and strong growth despite an uncertain market.", POS, NEG, UNC)
    assert (n, pos, neg, unc) == (9, 3, 0, 1)
    # "not strong": the positive word is not counted
    assert sd.count("Demand was not strong this quarter.", POS, NEG, UNC)[1] == 0
    # negation more than three words back does not apply
    assert sd.count("Not a single region saw anything but strong demand.", POS, NEG, UNC)[1] == 1


def test_measures():
    g = pd.DataFrame({"n_words": [50, 50], "pos": [3, 1], "neg": [1, 1], "unc": [2, 0]})
    m = sd.measures(g)
    assert m["tone"] == 2.0            # (4 - 2) / 100 words * 100
    assert round(m["net_tone"], 3) == 0.333
    assert m["uncertainty"] == 2.0
