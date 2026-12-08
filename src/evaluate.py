"""Week 5: grade each tone method against the hand labels.

For every method that has scored the labeled paragraphs, reports:
    rank correlation   Spearman correlation with the 1-5 hand labels (1 = perfect agreement)
    direction accuracy share of paragraphs where the method gets cautious / neutral / confident right
                       (hand labels 1-2 = cautious, 3 = neutral, 4-5 = confident)
    caught cautious    share of hand-labeled cautious paragraphs the method also calls cautious
with 95% ranges from 2,000 bootstrap resamples, so close results are not over-read.

Usage (from the project folder):
    python src/evaluate.py

Output:
    data/labels/scoreboard.csv
"""
import numpy as np
import pandas as pd

from config import DATA

LABELS = DATA / "labels"
SCORES = DATA / "scores"
BOOT = 2000
SEED = 2026


def direction_from_label(x):
    return np.select([x <= 2, x == 3], ["cautious", "neutral"], "confident")


def load_labels():
    labels = pd.read_csv(LABELS / "my_labels.csv")
    labels = labels[labels["label"].astype(str).isin(list("12345"))].copy()
    labels["label"] = labels["label"].astype(int)
    key = pd.read_csv(LABELS / "sample.csv")[["item", "accession", "para", "ticker", "sector"]]
    return labels.merge(key, on="item")


def method_scores():
    """Each method's paragraph score and its own cautious / neutral / confident call."""
    out = {}
    lm_path = SCORES / "lm_paragraphs.csv.gz"
    if lm_path.exists():
        lm = pd.read_csv(lm_path, usecols=["accession", "para", "n_words", "pos", "neg"])
        lm["score"] = (lm["pos"] - lm["neg"]) / lm["n_words"].clip(lower=1)
        lm["call"] = np.select([lm["pos"] > lm["neg"], lm["pos"] < lm["neg"]], ["confident", "cautious"], "neutral")
        out["Dictionary (Loughran-McDonald)"] = lm[["accession", "para", "score", "call"]]
    fb_path = SCORES / "finbert_paragraphs.csv.gz"
    if fb_path.exists():
        fb = pd.read_csv(fb_path, usecols=["accession", "para", "p_pos", "p_neg", "p_neu", "finbert"])
        fb["score"] = fb["finbert"]
        top = fb[["p_pos", "p_neg", "p_neu"]].idxmax(axis=1)
        fb["call"] = top.map({"p_pos": "confident", "p_neg": "cautious", "p_neu": "neutral"})
        out["FinBERT"] = fb[["accession", "para", "score", "call"]]
    llm_path = SCORES / "llm_paragraphs.csv"
    if llm_path.exists():
        llm = pd.read_csv(llm_path, usecols=["accession", "para", "llm_tone"])
        llm["score"] = llm["llm_tone"]
        llm["call"] = direction_from_label(llm["llm_tone"].round())
        out["Large language model"] = llm[["accession", "para", "score", "call"]]
    return out


def stats(df):
    rho = df["label"].rank().corr(df["score"].rank())   # Spearman = correlation of ranks (no scipy needed)
    truth = direction_from_label(df["label"])
    acc = (truth == df["call"]).mean()
    cautious = truth == "cautious"
    caught = (df.loc[cautious, "call"] == "cautious").mean() if cautious.any() else np.nan
    return rho, acc, caught


def evaluate():
    labels = load_labels()
    rng = np.random.default_rng(SEED)
    rows = []
    for name, scores in method_scores().items():
        df = labels.merge(scores, on=["accession", "para"], how="inner")
        if df.empty:
            continue
        point = stats(df)
        boot = np.array([stats(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(BOOT)])
        lo, hi = np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)
        rows.append({"method": name, "n": len(df),
                     "rank_correlation": point[0], "rank_corr_low": lo[0], "rank_corr_high": hi[0],
                     "direction_accuracy": point[1], "accuracy_low": lo[1], "accuracy_high": hi[1],
                     "caught_cautious": point[2], "caught_low": lo[2], "caught_high": hi[2]})
    board = pd.DataFrame(rows)
    board.to_csv(LABELS / "scoreboard.csv", index=False)

    truth = direction_from_label(labels["label"])
    print(f"Hand labels: {len(labels)} paragraphs "
          f"({(truth == 'cautious').sum()} cautious, {(truth == 'neutral').sum()} neutral, "
          f"{(truth == 'confident').sum()} confident)\n")
    for r in board.itertuples():
        print(f"{r.method}  (n = {r.n})")
        print(f"   rank correlation with your labels  {r.rank_correlation:5.2f}   (95% range {r.rank_corr_low:.2f} to {r.rank_corr_high:.2f})")
        print(f"   direction right                    {r.direction_accuracy:5.0%}   (95% range {r.accuracy_low:.0%} to {r.accuracy_high:.0%})")
        print(f"   your cautious paragraphs caught    {r.caught_cautious:5.0%}   (95% range {r.caught_low:.0%} to {r.caught_high:.0%})\n")
    always = (truth == "confident").mean()
    print(f"For reference, always guessing 'confident' gets the direction right {always:.0%} of the time.")
    print(f"Saved {LABELS / 'scoreboard.csv'}")


if __name__ == "__main__":
    evaluate()
