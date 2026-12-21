"""Week 6, step 5: what Wall Street expected, so we can control for the earnings surprise.

Pulls each company's history of analyst EPS estimates vs. reported EPS from Yahoo Finance (via
yfinance; unofficial data, so spot-check it) and matches each earnings date to a release.

    eps_surprise   (reported EPS - analysts' estimate) / share price before the release
    beat           1 if reported EPS beat the estimate, 0 otherwise

Usage (from the project folder):
    python src/surprises.py

Output:
    data/scores/surprises.csv   one row per earnings release (where Yahoo has the estimate)
"""
import time

import numpy as np
import pandas as pd

from config import DATA

OUT = DATA / "scores" / "surprises.csv"
MATCH_DAYS = 3


def history(ticker, tries=3):
    import yfinance as yf
    for attempt in range(tries):
        try:
            df = yf.Ticker(ticker).get_earnings_dates(limit=40)
            if df is not None and len(df):
                df = df.reset_index()
                df.columns = [str(c) for c in df.columns]
                date_col = [c for c in df.columns if "date" in c.lower()][0]
                df["earnings_date"] = pd.to_datetime(df[date_col], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
                est = [c for c in df.columns if "estimate" in c.lower()][0]
                rep = [c for c in df.columns if "reported" in c.lower()][0]
                return df.rename(columns={est: "eps_estimate", rep: "eps_reported"})[["earnings_date", "eps_estimate", "eps_reported"]]
        except Exception as e:  # rate limits and missing data: wait and retry
            if attempt == tries - 1:
                print(f"   {ticker}: no estimates ({str(e)[:80]})")
        time.sleep(3 * (attempt + 1))
    return pd.DataFrame(columns=["earnings_date", "eps_estimate", "eps_reported"])


def main():
    react = pd.read_csv(DATA / "scores" / "reactions.csv", parse_dates=["day0"])
    fund = pd.read_csv(DATA / "scores" / "fundamentals.csv")[["accession", "price_before"]]
    rel = react.merge(fund, on="accession", how="left")
    rel["filing_date"] = pd.to_datetime(rel["filing_date"])
    rows = []
    for ticker, g in rel.groupby("ticker"):
        h = history(ticker).dropna(subset=["eps_estimate", "eps_reported"])
        matched = 0
        for r in g.itertuples():
            near = h[(h["earnings_date"] - r.filing_date).abs() <= pd.Timedelta(days=MATCH_DAYS)]
            if not len(near):
                continue
            e = near.iloc[0]
            price = r.price_before
            rows.append({"accession": r.accession, "ticker": ticker, "earnings_date": e["earnings_date"].date(),
                         "eps_estimate": e["eps_estimate"], "eps_reported": e["eps_reported"],
                         "eps_surprise": (e["eps_reported"] - e["eps_estimate"]) / price if price and np.isfinite(price) else np.nan,
                         "beat": int(e["eps_reported"] > e["eps_estimate"])})
            matched += 1
        print(f"   {ticker}: estimates for {matched}/{len(g)} releases", flush=True)
        time.sleep(1)
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\nSaved {OUT}: estimates for {len(out):,} of {len(rel):,} releases ({len(out) / len(rel):.0%})")
    if len(out):
        print(f"Beat the estimate: {out['beat'].mean():.0%} of releases (typically about three in four for large companies)")
        print("\nSpot-check a few you know:")
        print(out.sample(min(5, len(out)), random_state=1)[["ticker", "earnings_date", "eps_estimate", "eps_reported"]].to_string(index=False))


if __name__ == "__main__":
    main()
