"""Week 4, method 1: tone from the Loughran-McDonald finance dictionary.

Each paragraph gets counts of positive, negative and uncertainty words. A positive word right after
a negation ("not strong", "no growth") is not counted as positive (Loughran & McDonald, 2011).
Each document then gets:
    tone         (positive - negative) per 100 words
    net_tone     (positive - negative) / (positive + negative), from -1 to +1
    uncertainty  uncertainty words per 100 words
computed over all paragraphs and over only the paragraphs that are new vs. last quarter,
plus the change in each measure from the same company's previous document of the same type.

Usage (from the project folder):
    python src/score_dictionary.py
    python src/score_dictionary.py --examples    # most cautious and most confident releases

Outputs:
    data/scores/lm_documents.csv      one row per document
    data/scores/lm_paragraphs.csv.gz  one row per paragraph
"""
import argparse
import re
from glob import glob

import pandas as pd

from config import CLEAN, DATA

SCORES = DATA / "scores"
DOCS_OUT = SCORES / "lm_documents.csv"
PARAS_OUT = SCORES / "lm_paragraphs.csv.gz"
NEGATIONS = {"no", "not", "none", "neither", "never", "nobody", "nor", "without", "cannot"}
NEGATION_WINDOW = 3
MIN_NEW_WORDS = 100      # fewer new words than this: too little text for a reliable "new paragraphs" score
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def load_dictionary():
    files = sorted(glob(str(DATA / "Loughran-McDonald_MasterDictionary_*.csv")))
    if not files:
        raise SystemExit("Put the Loughran-McDonald Master Dictionary CSV in the data folder first.")
    d = pd.read_csv(files[-1])
    # A year (> 0) marks a word as in the list; a negative year marks a word that was removed.
    sets = {c: set(d.loc[d[c] > 0, "Word"].str.lower()) for c in ("Positive", "Negative", "Uncertainty")}
    return sets["Positive"], sets["Negative"], sets["Uncertainty"]


def count(text, pos_words, neg_words, unc_words):
    toks = WORD.findall(str(text).lower())
    pos = neg = unc = 0
    for i, t in enumerate(toks):
        if t in pos_words and not NEGATIONS.intersection(toks[max(0, i - NEGATION_WINDOW):i]):
            pos += 1
        if t in neg_words:
            neg += 1
        if t in unc_words:
            unc += 1
    return len(toks), pos, neg, unc


def measures(g):
    n, pos, neg, unc = g["n_words"].sum(), g["pos"].sum(), g["neg"].sum(), g["unc"].sum()
    return pd.Series({
        "n_words": n, "pos": pos, "neg": neg, "unc": unc,
        "tone": 100 * (pos - neg) / n if n else float("nan"),
        "net_tone": (pos - neg) / (pos + neg) if pos + neg else 0.0,
        "uncertainty": 100 * unc / n if n else float("nan"),
    })


def score():
    pos_w, neg_w, unc_w = load_dictionary()
    paras = pd.read_csv(CLEAN / "paragraphs.csv.gz")
    print(f"Scoring {len(paras):,} paragraphs with {len(pos_w)} positive, {len(neg_w)} negative "
          f"and {len(unc_w)} uncertainty words")
    counts = [count(t, pos_w, neg_w, unc_w) for t in paras["text"]]
    paras[["n_words", "pos", "neg", "unc"]] = pd.DataFrame(counts, index=paras.index)
    paras["is_new"] = paras["is_new"].astype(str).str.lower().map({"true": True, "false": False})

    keys = ["ticker", "sector", "accession", "kind", "section", "filing_date", "period_end"]
    all_ = paras.groupby(keys, dropna=False)[["n_words", "pos", "neg", "unc"]].apply(measures).reset_index()
    new = (paras[paras["is_new"] == True]  # noqa: E712
           .groupby("accession")[["n_words", "pos", "neg", "unc"]].apply(measures)[["n_words", "tone", "net_tone", "uncertainty"]]
           .add_suffix("_new").reset_index())
    docs = all_.merge(new, on="accession", how="left")
    thin = docs["n_words_new"].fillna(0) < MIN_NEW_WORDS
    docs.loc[thin, ["tone_new", "net_tone_new", "uncertainty_new"]] = float("nan")

    docs = docs.sort_values(["ticker", "section", "filing_date"])
    for col in ("tone", "net_tone", "uncertainty", "tone_new", "net_tone_new", "uncertainty_new"):
        docs[f"{col}_change"] = docs.groupby(["ticker", "section"])[col].diff()

    SCORES.mkdir(parents=True, exist_ok=True)
    docs.to_csv(DOCS_OUT, index=False)
    paras.drop(columns=["text"]).to_csv(PARAS_OUT, index=False)
    print(f"Saved {len(docs):,} document scores to {DOCS_OUT}")
    report(docs)


def report(docs=None):
    docs = pd.read_csv(DOCS_OUT) if docs is None else docs
    rel = docs[docs["section"] == "release"].copy()
    rel["year"] = rel["filing_date"].astype(str).str[:4]
    print("\nEarnings releases: average tone per 100 words (positive minus negative)")
    print(rel.groupby("year")["tone"].agg(["mean", "count"]).round(2).to_string())
    print("\nBy sector")
    print(rel.groupby("sector")[["tone", "uncertainty"]].mean().round(2).sort_values("tone").to_string())
    print("\nTypical quarter-to-quarter tone change (new paragraphs only): "
          f"median {rel['tone_new_change'].median():+.2f}, middle half "
          f"{rel['tone_new_change'].quantile(.25):+.2f} to {rel['tone_new_change'].quantile(.75):+.2f}")


def examples(n=5):
    docs = pd.read_csv(DOCS_OUT)
    rel = docs[(docs["section"] == "release") & docs["tone_new_change"].notna()]
    cols = ["ticker", "filing_date", "n_words_new", "tone_new", "tone_new_change"]
    print("Biggest shifts toward CAUTIOUS language vs. last quarter")
    print(rel.nsmallest(n, "tone_new_change")[cols].round(2).to_string(index=False))
    print("\nBiggest shifts toward CONFIDENT language vs. last quarter")
    print(rel.nlargest(n, "tone_new_change")[cols].round(2).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--examples", action="store_true", help="show the biggest tone shifts from the last run")
    args = ap.parse_args(argv)
    examples() if args.examples else score()


if __name__ == "__main__":
    main()
