"""Week 6, step 2: how each stock reacted to each earnings release.

Day 0 is the first trading day the market could react:
    filed before 4:00 pm New York time on a trading day -> that day
    filed after 4:00 pm, or on a weekend or holiday       -> the next trading day
(SEC acceptance times are in UTC and are converted to New York time.)

Abnormal return = the stock's return minus the S&P 500's (SPY) over the same days:
    ar_2d   close of day -1 to close of day +1   (main measure, as pre-registered)
    ar_1d   close of day -1 to close of day 0
    ar_5d   close of day -1 to close of day +5   (does the move keep going or reverse?)
    ar_drift close of day +1 to close of day +20 (after the reaction: once the surprise is priced in)

Usage (from the project folder):
    python src/reactions.py
    python src/reactions.py --preview     # first look: average reaction by tone-change group

Output:
    data/scores/reactions.csv   one row per earnings release
"""
import argparse

import numpy as np
import pandas as pd

from config import DATA, FILINGS_CSV

PRICES = DATA / "prices" / "prices.csv"
OUT = DATA / "scores" / "reactions.csv"
MARKET = "SPY"
CLOSE = 16  # 4:00 pm New York time


def reaction_day(accepted_utc, trading_days):
    """First trading day whose close reflects the filing."""
    ny = pd.Timestamp(accepted_utc).tz_convert("America/New_York")
    day = ny.normalize().tz_localize(None)
    i = trading_days.searchsorted(day)          # this date, or the next trading day if it isn't one
    if i < len(trading_days) and trading_days[i] == day and ny.hour >= CLOSE:
        return i + 1                             # filed after the close: the next trading day
    return i


def build():
    prices = pd.read_csv(PRICES, parse_dates=["date"])
    wide = prices.pivot(index="date", columns="ticker", values="close").sort_index()
    days = wide.index[wide[MARKET].notna()]
    wide = wide.loc[days]

    f = pd.read_csv(FILINGS_CSV, keep_default_na=False, na_values={"period_end": [""]})
    rel = f[(f["kind"] == "release") & (f["status"] == "ok") & (~f["duplicate"].astype(str).str.lower().eq("true"))].copy()
    rel["accepted"] = pd.to_datetime(rel["acceptance_datetime"], utc=True)

    rows = []
    for r in rel.itertuples():
        i0 = reaction_day(r.accepted, days)
        row = {"ticker": r.ticker, "accession": r.accession, "filing_date": r.filing_date,
               "accepted_ny": r.accepted.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M"),
               "day0": days[i0].strftime("%Y-%m-%d") if i0 < len(days) else None}
        if r.ticker in wide and 1 <= i0:
            p, m = wide[r.ticker].values, wide[MARKET].values
            windows = (("ar_1d", i0 - 1, i0), ("ar_2d", i0 - 1, i0 + 1), ("ar_5d", i0 - 1, i0 + 5),
                       ("ar_drift", i0 + 1, i0 + 20))   # drift: after the reaction, day +1 close to day +20 close
            for name, start, end in windows:
                if end < len(days):
                    stock, market = p[end] / p[start] - 1, m[end] / m[start] - 1
                    row[name] = stock - market if np.isfinite(stock) else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    ok = out["ar_2d"].notna()
    print(f"Reactions for {ok.sum():,} of {len(out):,} releases saved to {OUT}")
    if (~ok).sum():
        print(f"   no reaction for {(~ok).sum()} releases")
    pre = pd.to_datetime(out["accepted_ny"]).dt.hour < 9
    print(f"   {pre.mean():.0%} filed before the open, {(pd.to_datetime(out['accepted_ny']).dt.hour >= CLOSE).mean():.0%} after the close")
    a = out.loc[ok, "ar_2d"]
    print(f"   typical 2-day move vs. the market: median size {a.abs().median():.1%}, "
          f"1 in 10 moves bigger than {a.abs().quantile(.9):.1%}")
    print("\nBiggest drops")
    print(out.nsmallest(5, "ar_2d")[["ticker", "day0", "ar_2d"]].assign(ar_2d=lambda d: d["ar_2d"].map("{:+.1%}".format)).to_string(index=False))
    print("\nBiggest jumps")
    print(out.nlargest(5, "ar_2d")[["ticker", "day0", "ar_2d"]].assign(ar_2d=lambda d: d["ar_2d"].map("{:+.1%}".format)).to_string(index=False))


def preview():
    """Average 2-day reaction by fifth of tone change, for each method. No controls yet."""
    react = pd.read_csv(OUT)
    methods = {"Dictionary": ("lm_documents.csv", "tone_new_change"),
               "FinBERT": ("finbert_documents.csv", "finbert_new_change"),
               "AI model": ("llm_documents.csv", "llm_new_change")}
    for name, (file, col) in methods.items():
        path = DATA / "scores" / file
        if not path.exists():
            continue
        s = pd.read_csv(path)
        if "section" in s:
            s = s[s["section"] == "release"]
        d = s[["accession", col]].merge(react[["accession", "ar_2d"]], on="accession").dropna()
        d["fifth"] = pd.qcut(d[col], 5, labels=["most cautious shift", "2", "3", "4", "most confident shift"])
        means = d.groupby("fifth", observed=True)["ar_2d"].agg(["mean", "count"])
        print(f"\n{name}: average 2-day reaction vs. the market, by tone change (n = {len(d):,})")
        for k, r in means.iterrows():
            print(f"   {k:22s} {r['mean']:+.2%}   ({int(r['count'])} releases)")
        print(f"   spread, most confident minus most cautious: {means['mean'].iloc[-1] - means['mean'].iloc[0]:+.2%}")
    print("\nFirst look only: no controls for the actual results yet. The real test comes next.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", action="store_true", help="average reaction by tone-change group")
    args = ap.parse_args(argv)
    preview() if args.preview else build()


if __name__ == "__main__":
    main()
