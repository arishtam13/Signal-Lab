"""Week 4, method 2: tone from FinBERT, a language model trained on financial text.

FinBERT (ProsusAI/finbert) reads each earnings-release paragraph and gives the probability that it is
positive, negative or neutral. A paragraph's score is P(positive) - P(negative), from -1 to +1.
Long paragraphs are split into ~200-word pieces and averaged, weighted by length.
Documents get the same measures as the dictionary method: all paragraphs, new paragraphs only,
and the change from the same company's previous release.

One-time setup (about 1 GB):
    pip install -r requirements-ml.txt

Usage (from the project folder):
    python src/score_finbert.py              # resumable: stop any time, run again to continue
    python src/score_finbert.py --examples   # biggest tone shifts

Outputs:
    data/scores/finbert_paragraphs.csv.gz   one row per paragraph
    data/scores/finbert_documents.csv       one row per release
"""
import argparse
from pathlib import Path

import pandas as pd

from config import CLEAN, DATA

MODEL = "ProsusAI/finbert"
SCORES = DATA / "scores"
PARTS = SCORES / "finbert_parts"
PARAS_OUT = SCORES / "finbert_paragraphs.csv.gz"
DOCS_OUT = SCORES / "finbert_documents.csv"
CHUNK_WORDS = 200        # FinBERT reads at most 512 tokens; 200 words stays well inside that
BATCH = 32
PART_SIZE = 2000         # paragraphs per saved part, so an interrupted run resumes where it stopped
MIN_NEW_WORDS = 100      # same rule as the dictionary method


def chunks(text, size=CHUNK_WORDS):
    """Split a paragraph into pieces of at most `size` words."""
    w = str(text).split()
    return [" ".join(w[i:i + size]) for i in range(0, max(len(w), 1), size)]


def load_model(force_device=None):
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        raise SystemExit("FinBERT needs extra packages. Run:  pip install -r requirements-ml.txt")
    device = force_device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(device).eval()
    labels = {i: l.lower() for i, l in model.config.id2label.items()}
    return tok, model, labels, device, torch


def predict(texts, tok, model, labels, device, torch):
    """Probabilities (positive, negative, neutral) for each text."""
    out = []
    for i in range(0, len(texts), BATCH):
        enc = tok(texts[i:i + BATCH], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
        for p in probs:
            d = {labels[k]: float(v) for k, v in enumerate(p)}
            out.append((d["positive"], d["negative"], d["neutral"]))
    return out


def score_paragraphs(paras, predict_fn):
    """Score paragraphs by their chunks; weight chunks by word count."""
    pieces = [(idx, c, len(c.split())) for idx, t in zip(paras.index, paras["text"]) for c in chunks(t)]
    probs = predict_fn([c for _, c, _ in pieces])
    rows = pd.DataFrame([(idx, n, *p) for (idx, _, n), p in zip(pieces, probs)],
                        columns=["idx", "n", "p_pos", "p_neg", "p_neu"])
    for col in ("p_pos", "p_neg", "p_neu"):
        rows[col] = rows[col] * rows["n"]
    agg = rows.groupby("idx")[["n", "p_pos", "p_neg", "p_neu"]].sum()
    for col in ("p_pos", "p_neg", "p_neu"):
        agg[col] = agg[col] / agg["n"].where(agg["n"] > 0, 1)
    out = paras.drop(columns=["text"]).copy()
    out[["p_pos", "p_neg", "p_neu"]] = agg.loc[paras.index, ["p_pos", "p_neg", "p_neu"]].values
    out["finbert"] = out["p_pos"] - out["p_neg"]
    return out


def doc_measures(g):
    w = g["words"].clip(lower=1)
    return pd.Series({"n_words": g["words"].sum(),
                      "finbert": (g["finbert"] * w).sum() / w.sum(),
                      "share_negative": (g["p_neg"] > 0.5).mean(),
                      "share_positive": (g["p_pos"] > 0.5).mean()})


def documents(scored):
    scored = scored.copy()
    scored["is_new"] = scored["is_new"].astype(str).str.lower().map({"true": True, "false": False})
    keys = ["ticker", "sector", "accession", "filing_date", "period_end"]
    cols = ["words", "finbert", "p_pos", "p_neg"]
    all_ = scored.groupby(keys, dropna=False)[cols].apply(doc_measures).reset_index()
    new = (scored[scored["is_new"] == True].groupby("accession")[cols].apply(doc_measures)  # noqa: E712
           .add_suffix("_new").reset_index())
    docs = all_.merge(new, on="accession", how="left")
    thin = docs["n_words_new"].fillna(0) < MIN_NEW_WORDS
    docs.loc[thin, ["finbert_new", "share_negative_new", "share_positive_new"]] = float("nan")
    docs = docs.sort_values(["ticker", "filing_date"])
    for col in ("finbert", "finbert_new", "share_negative", "share_negative_new"):
        docs[f"{col}_change"] = docs.groupby("ticker")[col].diff()
    return docs


def run(device=None):
    paras = pd.read_csv(CLEAN / "paragraphs.csv.gz")
    paras = paras[paras["section"] == "release"].reset_index(drop=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    n_parts = (len(paras) + PART_SIZE - 1) // PART_SIZE
    todo = [k for k in range(n_parts) if not (PARTS / f"part_{k:03d}.csv").exists()]
    print(f"{len(paras):,} release paragraphs in {n_parts} parts; {n_parts - len(todo)} already done")
    if todo:
        tok, model, labels, device, torch = load_model(device)
        print(f"Running {MODEL} on {device}")
        fn = lambda texts: predict(texts, tok, model, labels, device, torch)  # noqa: E731
        for k in todo:
            part = paras.iloc[k * PART_SIZE:(k + 1) * PART_SIZE]
            score_paragraphs(part, fn).to_csv(PARTS / f"part_{k:03d}.csv", index=False)
            print(f"    part {k + 1}/{n_parts} done ({pd.Timestamp.now():%H:%M})", flush=True)
    scored = pd.concat([pd.read_csv(PARTS / f"part_{k:03d}.csv") for k in range(n_parts)], ignore_index=True)
    scored.to_csv(PARAS_OUT, index=False)
    docs = documents(scored)
    docs.to_csv(DOCS_OUT, index=False)
    print(f"\nSaved {len(scored):,} paragraph scores and {len(docs):,} release scores")
    report(docs)


def report(docs):
    docs = docs.copy()
    docs["year"] = docs["filing_date"].astype(str).str[:4]
    print("\nAverage FinBERT tone of earnings releases (-1 = negative, +1 = positive)")
    print(docs.groupby("year")["finbert"].mean().round(3).to_string())
    print("\nBy sector")
    print(docs.groupby("sector")["finbert"].mean().round(3).sort_values().to_string())
    lm = Path(DATA / "scores" / "lm_documents.csv")
    if lm.exists():
        both = docs.merge(pd.read_csv(lm)[["accession", "tone", "tone_new_change"]], on="accession")
        print(f"\nAgreement with the dictionary method: correlation of tone levels "
              f"{both['finbert'].corr(both['tone']):.2f}, of quarter-to-quarter changes "
              f"{both['finbert_new_change'].corr(both['tone_new_change']):.2f}")


def examples(n=5):
    docs = pd.read_csv(DOCS_OUT).dropna(subset=["finbert_new_change"])
    cols = ["ticker", "filing_date", "n_words_new", "finbert_new", "finbert_new_change"]
    print("Biggest shifts toward CAUTIOUS language (FinBERT)")
    print(docs.nsmallest(n, "finbert_new_change")[cols].round(3).to_string(index=False))
    print("\nBiggest shifts toward CONFIDENT language (FinBERT)")
    print(docs.nlargest(n, "finbert_new_change")[cols].round(3).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--examples", action="store_true", help="show the biggest tone shifts from the last run")
    ap.add_argument("--cpu", action="store_true", help="use the CPU instead of the Apple chip's GPU (slower, steadier)")
    args = ap.parse_args(argv)
    examples() if args.examples else run("cpu" if args.cpu else None)


if __name__ == "__main__":
    main()
