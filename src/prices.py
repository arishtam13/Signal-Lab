"""Week 6, step 1: daily stock prices for the 75 companies and the S&P 500 (SPY).

Downloads split- and dividend-adjusted daily closes from Yahoo Finance (via the free yfinance
package) and saves a copy, so every later result can be reproduced even if the source changes.

Usage (from the project folder):
    pip install -r requirements.txt      # adds yfinance
    python src/prices.py

Output:
    data/prices/prices.csv   date, ticker, close (adjusted)
"""
import time

import pandas as pd

from config import COMPANIES_CSV, DATA, START_DATE

PRICES = DATA / "prices" / "prices.csv"
MARKET = "SPY"
# Yahoo symbols that differ from SEC tickers, if any.
YAHOO = {}


def download(tickers, start, tries=4):
    import yfinance as yf
    for attempt in range(tries):
        try:
            raw = yf.download([YAHOO.get(t, t) for t in tickers], start=start, auto_adjust=True,
                              progress=False, threads=False, group_by="ticker")
            if raw is not None and not raw.empty:
                return raw
        except Exception as e:  # network errors and rate limits: wait and retry
            print(f"   download problem ({e}); retrying")
        time.sleep(10 * (attempt + 1))
    raise SystemExit("Could not download prices. Check your internet connection and try again in a few minutes.")


def main():
    tickers = pd.read_csv(COMPANIES_CSV)["ticker"].str.upper().tolist() + [MARKET]
    # Start a month early so the first releases have a prior trading day.
    start = (pd.Timestamp(START_DATE) - pd.Timedelta(days=40)).strftime("%Y-%m-%d")
    print(f"Downloading daily prices for {len(tickers)} symbols from {start}")
    frames = []
    for i in range(0, len(tickers), 20):  # small groups are gentler on the free service
        chunk = tickers[i:i + 20]
        raw = download(chunk, start)
        for t in chunk:
            sym = YAHOO.get(t, t)
            try:
                s = raw[sym]["Close"] if len(chunk) > 1 else raw["Close"]
            except KeyError:
                continue
            s = s.dropna()
            if len(s):
                frames.append(pd.DataFrame({"date": s.index.strftime("%Y-%m-%d"), "ticker": t, "close": s.values}))
        print(f"   {min(i + 20, len(tickers))}/{len(tickers)} symbols")
    prices = pd.concat(frames, ignore_index=True)
    PRICES.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(PRICES, index=False)

    got = prices.groupby("ticker")["date"].agg(["min", "max", "count"])
    missing = sorted(set(tickers) - set(got.index))
    late = got[pd.to_datetime(got["min"]) > pd.Timestamp(start) + pd.Timedelta(days=30)]
    print(f"\nSaved {len(prices):,} prices for {len(got)} symbols to {PRICES}")
    print(f"Dates: {prices['date'].min()} to {prices['date'].max()}")
    if missing:
        print("No prices found for:", ", ".join(missing))
    if len(late):
        print("History starts late for:", ", ".join(f"{t} ({r['min']})" for t, r in late.iterrows()))


if __name__ == "__main__":
    main()
