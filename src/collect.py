"""Weeks 1-2: collect earnings releases (8-K Item 2.02, Exhibit 99.1) and 10-Q/10-K filings from EDGAR.

Usage (from the project folder):
    python src/collect.py --tickers AAPL MSFT     # try two companies first
    python src/collect.py                          # all companies in data/companies.csv
    python src/collect.py --no-download            # build data/filings.csv only
    python src/collect.py --summary                # check counts per company

The run is resumable: files already in data/raw are skipped.
"""
import argparse
import re
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from config import COMPANIES_CSV, FILINGS_CSV, RAW, START_DATE
from edgar import fetch, fetch_cached, fetch_json

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}"

COLUMNS = ["accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "form", "items", "primaryDocument"]
PERIODIC = {"10-Q", "10-K"}
MAX_DAYS_AFTER_PERIOD = 100  # an earnings release comes within ~100 days of its quarter's end


# ---------- ticker -> CIK ----------

def load_ticker_map():
    raw = fetch_json(TICKERS_URL)
    return {row["ticker"].upper(): int(row["cik_str"]) for row in raw.values()}


# ---------- submissions ----------

def load_submissions(ciks, start=START_DATE):
    """All filings for one company as a DataFrame, across every SEC ID (CIK) it has filed under."""
    if isinstance(ciks, int):
        ciks = [ciks]
    frames = []
    for cik in ciks:
        main = fetch_json(SUBMISSIONS_URL.format(name=f"CIK{cik:010d}.json"), cached=False)
        pages = [main["filings"]["recent"]]
        for page in main["filings"].get("files", []):
            if page.get("filingTo", "9999") >= start_minus_lookback(start):
                pages.append(fetch_json(SUBMISSIONS_URL.format(name=page["name"])))
        for block in pages:
            df = pd.DataFrame(block)
            if df.empty:
                continue
            for col in COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            df = df[COLUMNS].fillna("").astype(str)
            df["filer_cik"] = cik
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def start_minus_lookback(start):
    """Periodic filings from just before START_DATE are needed to date the first releases."""
    return (pd.Timestamp(start) - timedelta(days=200)).strftime("%Y-%m-%d")


def build_company_table(subs, ticker, cik, sector, start=START_DATE):
    """Pick earnings releases and 10-Q/10-K filings, and give each release its quarter-end date."""
    subs = subs.copy()
    subs["filingDate"] = pd.to_datetime(subs["filingDate"])
    subs["reportDate"] = pd.to_datetime(subs["reportDate"], errors="coerce")

    periodic = subs[subs["form"].isin(PERIODIC)].copy()
    periodic["period_end"] = periodic["reportDate"]
    period_ends = periodic["period_end"].dropna().sort_values().unique()

    is_release = (subs["form"] == "8-K") & subs["items"].astype(str).str.contains(r"\b2\.02\b")
    releases = subs[is_release].copy()
    releases["period_end"] = releases["filingDate"].apply(lambda d: match_period(d, period_ends))
    # A release from the last few weeks may come before its 10-Q exists: estimate its quarter-end.
    releases["period_estimated"] = releases["period_end"].isna()
    releases.loc[releases["period_estimated"], "period_end"] = releases.loc[
        releases["period_estimated"], "filingDate"].apply(lambda d: estimate_period(d, period_ends))
    releases["period_estimated"] &= releases["period_end"].notna()

    releases["kind"] = "release"
    periodic["kind"] = periodic["form"].str.lower().str.replace("-", "")
    out = pd.concat([releases, periodic], ignore_index=True)
    out = out[out["filingDate"] >= pd.Timestamp(start)]

    out = out.rename(columns={"accessionNumber": "accession", "filingDate": "filing_date",
                              "acceptanceDateTime": "acceptance_datetime"})
    out.insert(0, "ticker", ticker)
    out.insert(1, "cik", out.pop("filer_cik") if "filer_cik" in out else cik)
    out.insert(2, "sector", sector)
    out["period_estimated"] = out.get("period_estimated", False)
    out["period_estimated"] = out["period_estimated"].map(lambda v: bool(v) if pd.notna(v) else False)
    out = mark_duplicates(out)
    keep = ["ticker", "cik", "sector", "kind", "form", "accession", "filing_date", "acceptance_datetime",
            "period_end", "period_estimated", "items", "primaryDocument", "duplicate"]
    return out[keep].sort_values(["filing_date", "kind"]).reset_index(drop=True)


def match_period(filing_date, period_ends):
    """Latest quarter-end before the release, if it is recent enough to be the quarter being reported."""
    earlier = [p for p in period_ends if p < filing_date]
    if not earlier:
        return pd.NaT
    latest = earlier[-1]
    return latest if (filing_date - latest).days <= MAX_DAYS_AFTER_PERIOD else pd.NaT


def estimate_period(filing_date, period_ends):
    """Quarter-end for a release filed before its 10-Q: the last known quarter-end plus three months."""
    earlier = [p for p in period_ends if p < filing_date]
    if not earlier:
        return pd.NaT
    guess = pd.Timestamp(earlier[-1]) + pd.DateOffset(months=3)
    return guess if 0 < (filing_date - guess).days <= MAX_DAYS_AFTER_PERIOD else pd.NaT


def mark_duplicates(table):
    """Several releases can map to one quarter (pre-announcements, conference updates).
    Keep the real earnings release: the downloaded one with the biggest document (it carries the
    full financial tables); before downloading, the latest one. Flag the rest as duplicates."""
    t = table.copy()
    size = t["local_path"].apply(_file_size) if "local_path" in t else pd.Series(0, index=t.index)
    ok = (t["status"] == "ok") if "status" in t else pd.Series(True, index=t.index)
    t["_rank"] = list(zip(ok, size, t["filing_date"]))
    t["duplicate"] = False
    has_period = t["period_end"].notna()
    for _, idx in t[has_period].groupby(["ticker", "kind", "period_end"]).groups.items():
        if len(idx) > 1:
            best = max(idx, key=lambda i: t.at[i, "_rank"])
            t.loc[[i for i in idx if i != best], "duplicate"] = True
    return t.drop(columns="_rank")


def _file_size(path):
    try:
        return Path(str(path)).stat().st_size if isinstance(path, str) and path else 0
    except OSError:
        return 0


# ---------- documents ----------

def document_url(row):
    acc = row["accession"].replace("-", "")
    base = ARCHIVE.format(cik=row["cik"], acc=acc)
    if row["kind"] != "release":
        return f"{base}/{row['primaryDocument']}"
    index_html = fetch_cached(f"{base}/{row['accession']}-index.htm")
    name = find_exhibit(index_html)
    return f"{base}/{name}" if name else ""


def find_exhibit(index_html):
    """File name of Exhibit 99.1 (or the first EX-99) from a filing's index page."""
    soup = BeautifulSoup(index_html, "html.parser")
    rows = []
    for tr in soup.select("table.tableFile tr"):
        cells = tr.find_all("td")
        if len(cells) >= 4 and cells[2].find("a"):
            href = cells[2].find("a")["href"].replace("/ix?doc=", "")
            rows.append((cells[3].get_text(strip=True).upper(), href.rsplit("/", 1)[-1]))
    for wanted in ("EX-99.1", "EX-99"):
        for doc_type, name in rows:
            if doc_type.startswith(wanted) and re.search(r"\.(htm|html|txt)$", name, re.I):
                return name
    return ""


def local_path(row):
    return RAW / row["ticker"] / f"{row['accession']}_{row['kind']}.htm"


def download(table):
    statuses = []
    for i, row in table.iterrows():
        path = local_path(row)
        if path.exists():
            statuses.append(("ok", str(path)))
            continue
        try:
            url = document_url(row)
            if not url:
                statuses.append(("no exhibit 99", ""))
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(fetch(url), encoding="utf-8")
            statuses.append(("ok", str(path)))
        except Exception as e:  # keep going; failures are listed in filings.csv
            statuses.append((f"error: {e}", ""))
        if (i + 1) % 25 == 0:
            print(f"    {i + 1}/{len(table)} documents")
    table = table.copy()
    table["status"] = [s for s, _ in statuses]
    table["local_path"] = [p for _, p in statuses]
    return table


# ---------- run ----------

def summary(table):
    rel = table[(table["kind"] == "release") & ~table["duplicate"]]
    counts = rel.groupby("ticker").size()
    print(f"\n{len(rel)} earnings releases for {counts.size} companies "
          f"(median {int(counts.median()) if counts.size else 0} per company)")
    low = counts[counts < 15]
    if len(low):
        print("Fewer than 15 releases, check these:", ", ".join(f"{t} ({n})" for t, n in low.items()))
    if "status" in table:
        bad = table[table["status"] != "ok"]
        if len(bad):
            print(f"{len(bad)} documents not downloaded; see the 'status' column in {FILINGS_CSV.name}")
    undated = rel["period_end"].isna().sum()
    if undated:
        print(f"{undated} releases could not be matched to a quarter (period_end is empty)")
    if "period_estimated" in rel:
        est = rel["period_estimated"].astype(str).str.lower().eq("true").sum()
        if est:
            print(f"{est} recent releases have an estimated quarter-end (their 10-Q isn't filed yet)")
    print(f"{int(table['duplicate'].astype(str).str.lower().eq('true').sum())} extra 8-Ks per quarter set aside as duplicates")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="*", help="only these tickers")
    ap.add_argument("--no-download", action="store_true", help="build the filing table without downloading documents")
    ap.add_argument("--summary", action="store_true", help="print counts from an existing filings.csv and stop")
    args = ap.parse_args(argv)

    if args.summary:
        table = pd.read_csv(FILINGS_CSV, parse_dates=["filing_date", "period_end"], keep_default_na=False,
                            na_values={"period_end": [""]})
        summary(table)
        return

    companies = pd.read_csv(COMPANIES_CSV)
    if args.tickers:
        companies = companies[companies["ticker"].isin([t.upper() for t in args.tickers])]
    ciks = load_ticker_map()

    tables = []
    for _, c in companies.iterrows():
        ticker = c["ticker"].upper()
        cik = ciks.get(ticker.replace(".", "-"))
        if cik is None:
            print(f"{ticker}: not in SEC's ticker list, skipped (check whether the ticker changed)")
            continue
        all_ciks = [cik] + [int(float(x)) for x in str(c.get("extra_ciks", "") or "").split(";") if x.strip() not in ("", "nan")]
        print(f"{ticker}: reading filing list")
        t = build_company_table(load_submissions(all_ciks), ticker, cik, c["sector"])
        if not args.no_download:
            print(f"{ticker}: downloading {len(t)} documents")
            t = download(t)
        tables.append(t)

    if not tables:
        sys.exit("Nothing collected.")
    table = pd.concat(tables, ignore_index=True)
    if args.tickers and FILINGS_CSV.exists():  # merge with an earlier full run
        old = pd.read_csv(FILINGS_CSV, parse_dates=["filing_date", "period_end"])
        table = pd.concat([old[~old["ticker"].isin(table["ticker"])], table], ignore_index=True)
    table = mark_duplicates(table)
    table.to_csv(FILINGS_CSV, index=False)
    print(f"\nSaved {len(table)} rows to {FILINGS_CSV}")
    summary(table)


if __name__ == "__main__":
    main()
