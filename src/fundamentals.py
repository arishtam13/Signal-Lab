"""Week 6, step 3: each quarter's actual results, from the SEC's structured (XBRL) financial data.

For every company: quarterly revenue and diluted earnings per share (EPS), as first reported.
Fourth quarters are usually only reported as full-year totals, so Q4 = full year minus Q1-Q3.
Then for each earnings release:
    rev_growth   revenue vs. the same quarter a year earlier
    eps_change   EPS change vs. the same quarter a year earlier, divided by the share price before
                 the release (the standard way to compare EPS changes across companies)

Usage (from the project folder; needs SEC_USER_AGENT set, as for collect.py):
    python src/fundamentals.py

Output:
    data/scores/fundamentals.csv   one row per earnings release
"""
import numpy as np
import pandas as pd

from config import DATA, FILINGS_CSV
from edgar import fetch_json

FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
OUT = DATA / "scores" / "fundamentals.csv"
PRICES = DATA / "prices" / "prices.csv"
# Revenue is tagged differently by industry; earlier tags are preferred.
REVENUE_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "RevenuesNetOfInterestExpense", "SalesRevenueGoodsNet"]
EPS_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic"]
MATCH_DAYS = 10          # a release's quarter-end and the XBRL period end can differ by a few days


def facts_frame(facts, tag, unit):
    """All values reported for one tag, with period length in days."""
    try:
        rows = facts["facts"]["us-gaap"][tag]["units"][unit]
    except KeyError:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if df.empty or "start" not in df:
        return pd.DataFrame()
    df["start"], df["end"], df["filed"] = (pd.to_datetime(df[c]) for c in ("start", "end", "filed"))
    df["days"] = (df["end"] - df["start"]).dt.days
    return df


def quarterly(df, additive=True):
    """One value per quarter-end, as first reported. Q4 derived from the annual figure when missing."""
    if df.empty:
        return pd.Series(dtype=float)
    first = df.sort_values("filed").drop_duplicates(["start", "end"], keep="first")
    q = first[first["days"].between(80, 100)].set_index("end")["val"]
    q = q[~q.index.duplicated()]
    if additive:
        for a in first[first["days"].between(350, 380)].itertuples():
            if any(abs((e - a.end).days) <= MATCH_DAYS for e in q.index):
                continue  # the fourth quarter was reported directly
            inside = q[(q.index > a.start) & (q.index < a.end - pd.Timedelta(days=MATCH_DAYS))]
            if len(inside) == 3:
                q.loc[a.end] = a.val - inside.sum()
    return q.sort_index()


def series_for(facts, tags, unit, additive):
    """Quarterly series per tag, in preference order."""
    return [(tag, quarterly(facts_frame(facts, tag, unit), additive)) for tag in tags]


def value_at(series, end):
    """Value for the quarter ending near `end` and the same quarter one year earlier."""
    if series.empty or pd.isna(end):
        return np.nan, np.nan
    near = series[(series.index >= end - pd.Timedelta(days=MATCH_DAYS)) & (series.index <= end + pd.Timedelta(days=MATCH_DAYS))]
    ago = series[(series.index >= end - pd.Timedelta(days=365 + MATCH_DAYS)) & (series.index <= end - pd.Timedelta(days=365 - MATCH_DAYS))]
    return (near.iloc[-1] if len(near) else np.nan), (ago.iloc[-1] if len(ago) else np.nan)


def growth(series_list, end):
    """Year-over-year growth from the first tag that has both quarters (same tag, so same definition)."""
    for _, s in series_list:
        now, before = value_at(s, end)
        if np.isfinite(now) and np.isfinite(before) and before > 0:
            return now / before - 1
    return np.nan


def eps_pair(series_list, end):
    for _, s in series_list:
        now, before = value_at(s, end)
        if np.isfinite(now) and np.isfinite(before):
            return now, before
    return np.nan, np.nan


def main():
    f = pd.read_csv(FILINGS_CSV, keep_default_na=False, na_values={"period_end": [""]})
    rel = f[(f["kind"] == "release") & (f["status"] == "ok") & (~f["duplicate"].astype(str).str.lower().eq("true"))].copy()
    rel["period_end"] = pd.to_datetime(rel["period_end"])
    prices = pd.read_csv(PRICES, parse_dates=["date"])
    react = pd.read_csv(DATA / "scores" / "reactions.csv", parse_dates=["day0"])[["accession", "day0"]]
    rel = rel.merge(react, on="accession", how="left")

    rows = []
    for ticker, g in rel.groupby("ticker"):
        ciks = sorted(set(g["cik"].astype(int)))
        rev, eps = [], []
        for cik in ciks:  # BlackRock files under two SEC IDs
            facts = fetch_json(FACTS_URL.format(cik=cik))
            rev += series_for(facts, REVENUE_TAGS, "USD", additive=True)
            eps += series_for(facts, EPS_TAGS, "USD/shares", additive=True)
        px = prices[prices["ticker"] == ticker].set_index("date")["close"].sort_index()
        for r in g.itertuples():
            e_now, e_before = eps_pair(eps, r.period_end)
            before_day0 = px[px.index < r.day0] if pd.notna(r.day0) else px.iloc[:0]
            price = before_day0.iloc[-1] if len(before_day0) else np.nan
            rows.append({"ticker": ticker, "accession": r.accession, "period_end": r.period_end,
                         "rev_growth": growth(rev, r.period_end),
                         "eps": e_now, "eps_year_ago": e_before, "price_before": price,
                         "eps_change": (e_now - e_before) / price if price and np.isfinite(price) else np.nan})
        print(f"   {ticker}: revenue for {np.isfinite([x['rev_growth'] for x in rows[-len(g):]]).sum()}/{len(g)}, "
              f"EPS for {np.isfinite([x['eps_change'] for x in rows[-len(g):]]).sum()}/{len(g)} releases", flush=True)

    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\nSaved {OUT}")
    print(f"Revenue growth found for {out['rev_growth'].notna().mean():.0%} of releases, "
          f"EPS change for {out['eps_change'].notna().mean():.0%}")
    print(f"Median revenue growth {out['rev_growth'].median():+.1%}; "
          f"middle half of EPS changes {out['eps_change'].quantile(.25):+.2%} to {out['eps_change'].quantile(.75):+.2%} of price")


if __name__ == "__main__":
    main()
