"""Week 5, method 3: tone from a large language model (Claude Haiku 5.5).

The model reads earnings-release paragraphs, 20 at a time, with company names and dates hidden
(to limit look-ahead bias: the model may have read news about these companies), and rates each on
the same 1-5 scale as the hand labels, says whether guidance was raised / lowered / maintained, and
gives a one-line reason. Every response is cached, so re-runs are free and results never change.

Setup: an Anthropic API key in the ANTHROPIC_API_KEY environment variable (never in the code).

Usage (from the project folder):
    python src/score_llm.py --labeled            # pilot: only your hand-labeled paragraphs
    python src/score_llm.py --all --max-cost 3   # every release paragraph that is new vs. last quarter

Outputs:
    data/scores/llm_paragraphs.csv   one row per scored paragraph
    data/scores/llm_documents.csv    one row per release (after --all)
"""
import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from config import CLEAN, DATA

MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10, 0.50          # USD per million tokens (prompts under 100K tokens)
PROMPT_VERSION = 1                         # bump when the prompt changes, so the cache is not reused
BATCH = 20
WORKERS = 4
MIN_NEW_WORDS = 100                        # same rule as the other methods
SCORES = DATA / "scores"
CACHE = SCORES / "llm_cache"
PARAS_OUT = SCORES / "llm_paragraphs.csv"
DOCS_OUT = SCORES / "llm_documents.csv"
API_URL = "https://api.anthropic.com/v1/messages"

SYSTEM = """You are a careful equity research analyst. You rate the tone of paragraphs from company \
earnings press releases. Judge how confident or cautious management sounds from the language itself, \
not whether the numbers are good. Company names and dates are hidden as [COMPANY], [DATE], [YEAR].

Scale:
1 = clearly cautious: weak results, lowered outlook, explicit warnings or worry
2 = somewhat cautious: hedged, mentions headwinds or uncertainty, mixed but leaning negative
3 = neutral: factual reporting or description with no clear tone
4 = somewhat confident: positive results or outlook, measured language
5 = clearly confident: strong, enthusiastic, record results or raised outlook

Guidance: "raised", "lowered", "maintained" if the paragraph says the company's outlook or guidance \
changed or was reaffirmed; otherwise "none".

Reply with only a JSON array, one object per paragraph, in order:
[{"id": 1, "tone": 4, "guidance": "none", "reason": "under 15 words"}]"""


# ---------- one request ----------

def build_prompt(texts):
    return "\n\n".join(f"Paragraph {i + 1}:\n{t}" for i, t in enumerate(texts))


def parse_reply(text, n):
    """The model's JSON array -> list of n dicts (missing or bad entries become None)."""
    match = re.search(r"\[.*\]", text, re.S)
    out = [None] * n
    if not match:
        return out
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return out
    for it in items if isinstance(items, list) else []:
        try:
            i, tone = int(it["id"]) - 1, int(it["tone"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= i < n and 1 <= tone <= 5:
            g = str(it.get("guidance", "none")).lower()
            out[i] = {"tone": tone, "guidance": g if g in {"raised", "lowered", "maintained"} else "none",
                      "reason": str(it.get("reason", ""))[:200]}
    return out


def call_api(texts, retries=6):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("ANTHROPIC_API_KEY is not set. See the setup steps in the README.")
    body = {"model": MODEL, "max_tokens": 4000, "system": SYSTEM,
            "messages": [{"role": "user", "content": build_prompt(texts)}]}
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    for attempt in range(retries):
        try:
            r = requests.post(API_URL, headers=headers, json=body, timeout=120)
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(min(60, 2 ** attempt * 3))  # dropped connection or slow network: wait, then retry
            continue
        if r.status_code == 200:
            data = r.json()
            text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            return {"text": text, "usage": data.get("usage", {})}
        if r.status_code in (429, 500, 502, 503, 529):
            time.sleep(min(60, 2 ** attempt * 3))
            continue
        raise SystemExit(f"API error {r.status_code}: {r.text[:300]}")
    raise SystemExit("The API could not be reached after several tries (network, rate limit or overload). "
                     "Everything scored so far is saved; run the same command again later to continue.")


def score_batch(texts):
    """Cached call: same model, prompt version and texts -> same answer, at no cost."""
    h = hashlib.sha1(json.dumps([MODEL, PROMPT_VERSION, SYSTEM, texts]).encode()).hexdigest()
    path = CACHE / f"{h}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        return cached, False
    reply = call_api(texts)
    reply["parsed"] = parse_reply(reply["text"], len(texts))
    if any(reply["parsed"]):  # an unusable reply is not cached, so the next run retries it
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(reply))
    return reply, True


def cost(usage):
    return (usage.get("input_tokens", 0) * PRICE_IN + usage.get("output_tokens", 0) * PRICE_OUT) / 1e6


# ---------- selecting and masking paragraphs ----------

def masked(df):
    from make_labeling import company_names, mask
    names = company_names()
    return [mask(t, tk, names) for t, tk in zip(df["text"], df["ticker"])]


def select(labeled):
    if labeled:
        key = pd.read_csv(DATA / "labels" / "sample.csv")
        labels = pd.read_csv(DATA / "labels" / "my_labels.csv")
        df = key[key["item"].isin(labels["item"])].copy()
        df["masked"] = df["shown_text"]
        return df
    paras = pd.read_csv(CLEAN / "paragraphs.csv.gz")
    new = paras["is_new"].astype(str).str.lower()
    # New paragraphs, plus every paragraph of each company's first release (nothing to compare it with).
    df = paras[(paras["section"] == "release") & (new != "false")].copy()
    df["masked"] = masked(df)
    return df


# ---------- run ----------

def run(labeled, max_cost):
    df = select(labeled).reset_index(drop=True)
    texts = df["masked"].tolist()
    batches = [list(range(i, min(i + BATCH, len(texts)))) for i in range(0, len(texts), BATCH)]
    est = len(batches) * (600 * PRICE_IN + 900 * PRICE_OUT) / 1e6 + sum(len(t.split()) for t in texts) * 1.4 * PRICE_IN / 1e6
    print(f"{len(texts):,} paragraphs in {len(batches)} requests to {MODEL}; rough cost estimate ${est:.2f}")

    results, spent, new_calls = [None] * len(texts), 0.0, 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [(idx, pool.submit(score_batch, [texts[i] for i in idx])) for idx in batches]
        for k, (idx, fut) in enumerate(futures, 1):
            reply, fresh = fut.result()
            if fresh:
                spent += cost(reply["usage"])
                new_calls += 1
            for i, r in zip(idx, reply["parsed"]):
                results[i] = r
            if spent > max_cost:
                pool.shutdown(cancel_futures=True)
                print(f"Stopped: spending reached ${spent:.2f}, above --max-cost ${max_cost:.2f}. Cached work is kept.")
                break
            if k % 25 == 0 or k == len(futures):
                print(f"    {k}/{len(futures)} requests, ${spent:.3f} spent this run", flush=True)

    df["llm_tone"] = [r["tone"] if r else None for r in results]
    df["guidance"] = [r["guidance"] if r else None for r in results]
    df["reason"] = [r["reason"] if r else None for r in results]
    missing = df["llm_tone"].isna().sum()
    print(f"\nScored {len(df) - missing:,} of {len(df):,} paragraphs "
          f"({new_calls} new requests, ${spent:.3f} this run; cached requests cost nothing)")
    if missing:
        print(f"{missing} paragraphs got no usable answer. Run the same command again: only those are retried.")

    cols = ["accession", "para", "llm_tone", "guidance", "reason"]
    SCORES.mkdir(parents=True, exist_ok=True)
    if labeled and PARAS_OUT.exists():  # keep full-run scores; add the labeled ones
        old = pd.read_csv(PARAS_OUT)
        merged = pd.concat([old, df[cols]]).drop_duplicates(["accession", "para"], keep="last")
        merged.to_csv(PARAS_OUT, index=False)
    else:
        df[cols].to_csv(PARAS_OUT, index=False)
    if not labeled:
        documents(df).to_csv(DOCS_OUT, index=False)
        print(f"Saved release-level scores to {DOCS_OUT}")
    print(f"Saved {PARAS_OUT}. Next: python src/evaluate.py")


def documents(df):
    """Release tone from the model: word-weighted average of (tone - 3) / 2, from -1 to +1."""
    d = df.dropna(subset=["llm_tone"]).copy()
    d["x"] = (d["llm_tone"] - 3) / 2
    d["w"] = d["words"].clip(lower=1)
    g = d.groupby(["ticker", "sector", "accession", "filing_date", "period_end"], dropna=False)
    docs = g.apply(lambda x: pd.Series({
        "n_words_new": x["w"].sum(),
        "llm_new": (x["x"] * x["w"]).sum() / x["w"].sum(),
        "guidance_raised": (x["guidance"] == "raised").any(),
        "guidance_lowered": (x["guidance"] == "lowered").any()}), include_groups=False).reset_index()
    docs.loc[docs["n_words_new"] < MIN_NEW_WORDS, "llm_new"] = float("nan")
    docs = docs.sort_values(["ticker", "filing_date"])
    docs["llm_new_change"] = docs.groupby("ticker")["llm_new"].diff()
    return docs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--labeled", action="store_true", help="score only the hand-labeled paragraphs (pilot)")
    group.add_argument("--all", action="store_true", help="score every new release paragraph")
    ap.add_argument("--max-cost", type=float, default=1.0, help="stop if this run spends more than this, in USD")
    args = ap.parse_args(argv)
    run(args.labeled, args.max_cost)


if __name__ == "__main__":
    main()
