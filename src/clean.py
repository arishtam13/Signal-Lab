"""Week 3: turn downloaded filings into clean, comparable paragraphs.

For each earnings release: keep management's narrative (headline, results, quotes, outlook) and drop
the conference-call notice, "About the company", non-GAAP notes, forward-looking statements, contacts
and financial tables.
For each 10-Q / 10-K: keep the MD&A section (Management's Discussion and Analysis), without tables.
Then each paragraph is compared with the same company's previous document of the same type and
flagged as new or repeated (repeated = mostly the same words as last quarter, numbers ignored).

Usage (from the project folder):
    python src/clean.py                    # everything (first run ~20-40 min; later runs reuse the cache)
    python src/clean.py --tickers AAPL     # one or more companies
    python src/clean.py --show AAPL        # print the cleaned text of AAPL's latest release to check it
    python src/clean.py --summary          # counts and extraction problems

Outputs:
    data/clean/paragraphs.csv.gz   one row per paragraph
    data/clean/documents.csv       one row per document, with extraction status
"""
import argparse
import warnings
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from config import CLEAN, FILINGS_CSV, ROOT

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

CACHE = CLEAN / "docs"
PARAS_CSV = CLEAN / "paragraphs.csv.gz"
DOCS_CSV = CLEAN / "documents.csv"

CLEANER_VERSION = 2      # bump when the rules change, so cached documents are cleaned again
MIN_WORDS = 8            # shorter blocks are headings, page numbers or table scraps
SHINGLE = 3              # words per shingle when comparing with last quarter
REPEATED_IF = 0.6        # share of a paragraph's shingles found last quarter to count as repeated

# A short block matching this ends a release's narrative.
STOP = re.compile(
    r"^(about\s+[\w .,&'’()-]{2,60}$|(use of\s+)?non[- ]gaap|forward[- ]looking|cautionary|safe harbor|"
    r"contacts?\b|investor (relations|contacts?)|media (relations|contacts?)|supplemental|"
    r"reconciliation|(condensed\s+)?consolidated\s+(statements?|balance)|.*\band subsidiar|.*\(unaudited\)$|"
    r".*\b(earnings|conference) call\b.*$|.*\bwebcast\b.*$|notes? to (the )?(financial|reconciliation))",
    re.I)
# A paragraph matching this is boilerplate wherever it appears.
DROP = re.compile(
    r"(forward[- ]looking statements?|conference call|webcast|dial[- ]in|replay will be|"
    r"investor relations website|integral part of (these|this)|this press release (contains|includes)|non-gaap (financial )?measures?\b.*"
    r"(should not|in addition to|supplement)|is a registered trademark|press release (is|was) (also )?available)",
    re.I)
MDNA_START = re.compile(r"(management.{0,3}s discussion and analysis|^financial review$)", re.I)
# Headings that end the MD&A: the next Item, Part II, or the financial statements themselves.
MDNA_END = re.compile(
    r"(^item\s*(3|4|7a|8)\b|quantitative and qualitative disclosures? about market risk|"
    r"financial statements and supplementary data|^controls and procedures|^part ii\b|^legal proceedings|"
    r"^statements? of consolidated (income|operations|earnings)|"
    r"^(condensed )?consolidated statements? of (income|operations|earnings)|"
    r"^notes to (the )?(condensed )?consolidated financial statements|report of independent registered|"
    r"^signatures?$)", re.I)
SECTION_HEADING = re.compile(
    r"(^(item|part)\s*[\dIV]+[A-Z]?\b|management.{0,3}s discussion and analysis|^financial review$|"
    r"quantitative and qualitative disclosures)", re.I)
PAGE_FURNITURE = re.compile(r"(form 10-[qk](\s*\d+)?\s*$|^page \d+|^\d+\s*$)", re.I)
CROSS_REFERENCE = re.compile(r"\b(see|refer|included|incorporated|following|under the caption|discussed)\b", re.I)
STATEMENTS_TITLE = re.compile(r"^(CONDENSED )?CONSOLIDATED (INCOME STATEMENTS?|BALANCE SHEETS?|STATEMENTS? OF)")


def heading_like(b):
    """A section heading, not a sentence that mentions one."""
    return (re.match(r"(item|part)\s*[\dIV]", b, re.I) is not None
            or (words(b) <= 20 and not b.rstrip().endswith(".") and not CROSS_REFERENCE.search(b)))


# ---------- HTML to blocks ----------

def html_blocks(path):
    """Text blocks in reading order, with tables, scripts and hidden XBRL headers removed."""
    html = Path(path).read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "ix:header"]):
        tag.decompose()
    # Tables go, except text that some companies lay out inside table cells:
    # sentences (12+ words) and section headings are kept, in place, as their own blocks.
    for table in soup.find_all("table"):
        keep = []
        for cell in table.find_all(["td", "th"]):
            if cell.find(["td", "th"]):
                continue
            text = re.sub(r"\s+", " ", cell.get_text(" ")).strip()
            if words(text) >= 12 or (words(text) <= 20 and SECTION_HEADING.search(text)):
                keep.append(text)
        for text in keep:
            div = soup.new_tag("div")
            div.string = text
            table.insert_before(div)
        table.decompose()
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        tag.decompose()
    blocks = []
    for el in soup.find_all(["p", "div", "li", "h1", "h2", "h3", "h4"]):
        if el.find(["p", "div", "li", "h1", "h2", "h3", "h4"]):
            continue  # only leaf blocks, so text is not repeated
        text = re.sub(r"\s+", " ", el.get_text(" ")).strip()
        if text:
            blocks.append(text)
    # Some older filings are one big <font> or <pre>: fall back to line splits.
    if len(blocks) < 5:
        text = soup.get_text("\n")
        blocks = [re.sub(r"\s+", " ", t).strip() for t in re.split(r"\n\s*\n", text) if t.strip()]
    return tidy(blocks)


def tidy(blocks):
    """Drop repeated blocks and re-join lines that a layout split mid-sentence."""
    out = []
    for b in blocks:
        core = b.lstrip("•·▪●-–— ").strip()
        if out and core == out[-1].lstrip("•·▪●-–— ").strip():
            continue
        if out and not re.search(r"[.!?:;”\"’)]$", out[-1]) and re.match(r"^[a-z0-9(%$]", core):
            out[-1] = f"{out[-1]} {core}"
            continue
        out.append(b)
    return out


def words(text):
    return len(text.split())


# ---------- sections ----------

def release_narrative(blocks):
    """Management's narrative from an earnings release: everything before the boilerplate begins."""
    kept, seen_text = [], 0
    for b in blocks:
        short = words(b) <= 14
        if short and seen_text >= 3 and STOP.match(b.strip(" .:-–—•")):
            break
        if words(b) < MIN_WORDS or DROP.search(b) or b.lower().startswith("exhibit 99"):
            continue
        kept.append(b)
        seen_text += 1
    return kept


def mdna_section(blocks):
    """The MD&A section of a 10-Q or 10-K: from an MD&A heading to the next section heading.
    Several start headings can exist (table of contents, running page headers): the one that
    yields the most text wins, which skips the table of contents and keeps the whole section."""
    def is_start(b):
        return bool(MDNA_START.search(b)) and heading_like(b) and (words(b) <= 20 or re.match(r"item\s*[27]\b", b, re.I))
    starts = [i for i, b in enumerate(blocks) if is_start(b)]
    best = []
    for s in starts:
        end = len(blocks)
        for j in range(s + 1, len(blocks)):
            b = blocks[j].strip(" .:-–—•")
            if words(b) <= 20 and heading_like(b) and (MDNA_END.search(b) or STATEMENTS_TITLE.match(b)):
                end = j
                break
        body = [b for b in blocks[s + 1:end]
                if words(b) >= MIN_WORDS and not DROP.search(b) and not is_start(b)
                and not PAGE_FURNITURE.search(b)]
        if sum(map(words, body)) > sum(map(words, best)):
            best = body
    return best


def extract(row):
    """Clean one document; cache the result so later runs are instant."""
    cache = CACHE / f"{row['accession']}_{row['kind']}.json"
    if cache.exists():
        cached = json.loads(cache.read_text())
        if cached.get("version") == CLEANER_VERSION and not str(cached.get("status", "")).startswith("error"):
            return cached
    # Find the file inside this project folder, wherever the project has been moved.
    path = ROOT / "data" / "raw" / row["ticker"] / Path(str(row["local_path"])).name
    try:
        blocks = html_blocks(path)
        if row["kind"] == "release":
            paras, section = release_narrative(blocks), "release"
        else:
            paras, section = mdna_section(blocks), "mdna"
        status = "ok" if sum(map(words, paras)) >= (60 if section == "release" else 300) else "too short"
    except Exception as e:  # keep going; the document is listed with its error
        paras, section, status = [], "", f"error: {e}"
    out = {"version": CLEANER_VERSION, "accession": row["accession"], "kind": row["kind"], "section": section,
           "status": status, "paragraphs": paras}
    if not status.startswith("error"):  # errors are retried on the next run
        CACHE.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out))
    return out


# ---------- new vs repeated ----------

def shingles(text):
    toks = re.sub(r"\d[\d,.]*", "#", text.lower())
    toks = re.findall(r"[a-z#]+", toks)
    return {" ".join(toks[i:i + SHINGLE]) for i in range(max(1, len(toks) - SHINGLE + 1))}


def mark_new(paras):
    """For each company and section, compare every paragraph with the previous document's paragraphs."""
    paras = paras.sort_values(["ticker", "section", "filing_date", "para"]).copy()
    contain = []
    for _, doc_group in paras.groupby(["ticker", "section"], sort=False):
        prev = None
        for _, doc in doc_group.groupby("accession", sort=False):
            for text in doc["text"]:
                s = shingles(text)
                contain.append(len(s & prev) / len(s) if prev and s else 0.0)
            prev = set().union(*[shingles(t) for t in doc["text"]])
    paras["containment"] = [round(c, 3) for c in contain]
    paras["is_new"] = (paras["containment"] < REPEATED_IF).astype("object")
    # The first document of each company has nothing to compare with.
    first = paras.groupby(["ticker", "section"])["filing_date"].transform("min") == paras["filing_date"]
    paras.loc[first, "is_new"] = None
    return paras


# ---------- run ----------

def load_documents(tickers=None):
    t = pd.read_csv(FILINGS_CSV, keep_default_na=False, na_values={"period_end": [""]})
    t = t[(t["status"] == "ok") & (~t["duplicate"].astype(str).str.lower().eq("true"))]
    if tickers:
        t = t[t["ticker"].isin([x.upper() for x in tickers])]
    return t.reset_index(drop=True)


def run(tickers=None, workers=None):
    docs = load_documents(tickers)
    print(f"Cleaning {len(docs)} documents ({(docs['kind'] == 'release').sum()} releases, "
          f"{(docs['kind'] != 'release').sum()} 10-Q/10-K)")
    rows = docs.to_dict("records")
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, res in enumerate(pool.map(extract, rows, chunksize=4), 1):
            results.append(res)
            if i % 100 == 0 or i == len(rows):
                print(f"    {i}/{len(rows)} documents")

    by_acc = {(r["accession"], r["kind"]): r for r in results}
    doc_rows, para_rows = [], []
    for d in rows:
        r = by_acc[(d["accession"], d["kind"])]
        n_words = sum(map(words, r["paragraphs"]))
        doc_rows.append({"ticker": d["ticker"], "sector": d["sector"], "accession": d["accession"],
                         "kind": d["kind"], "section": r["section"], "filing_date": d["filing_date"],
                         "acceptance_datetime": d["acceptance_datetime"], "period_end": d["period_end"],
                         "status": r["status"], "paragraphs": len(r["paragraphs"]), "words": n_words})
        for k, text in enumerate(r["paragraphs"]):
            para_rows.append({"ticker": d["ticker"], "sector": d["sector"], "accession": d["accession"],
                              "kind": d["kind"], "section": r["section"], "filing_date": d["filing_date"],
                              "period_end": d["period_end"], "para": k, "text": text, "words": words(text)})

    documents = pd.DataFrame(doc_rows)
    paras = mark_new(pd.DataFrame(para_rows)) if para_rows else pd.DataFrame()
    if tickers:  # merge with an earlier run's other companies
        old_docs, old_paras = read_csv_or_empty(DOCS_CSV), read_csv_or_empty(PARAS_CSV)
        if len(old_docs):
            documents = pd.concat([old_docs[~old_docs["ticker"].isin(documents["ticker"])], documents])
        if len(old_paras):
            paras = pd.concat([old_paras[~old_paras["ticker"].isin([t.upper() for t in tickers])], paras])
    CLEAN.mkdir(parents=True, exist_ok=True)
    documents.to_csv(DOCS_CSV, index=False)
    paras.to_csv(PARAS_CSV, index=False)
    print(f"\nSaved {len(paras):,} paragraphs to {PARAS_CSV}")
    summary(documents, paras)


def read_csv_or_empty(path):
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def summary(documents=None, paras=None):
    documents = read_csv_or_empty(DOCS_CSV) if documents is None else documents
    paras = read_csv_or_empty(PARAS_CSV) if paras is None else paras
    if documents.empty:
        print("Nothing cleaned yet: run python src/clean.py first.")
        return
    print()
    for section, label in (("release", "Earnings releases"), ("mdna", "MD&A sections")):
        kind = documents["kind"] == "release" if section == "release" else documents["kind"] != "release"
        d = documents[kind]
        ok = d[d["status"] == "ok"]
        p = paras[paras["section"] == section] if len(paras) else paras
        new = p["is_new"].dropna().astype(str).str.lower().eq("true").mean() if len(p) else 0
        print(f"{label}: {len(ok)}/{len(d)} extracted, median {int(ok['words'].median()) if len(ok) else 0} words, "
              f"{new:.0%} of paragraphs new vs. last quarter")
        bad = d[d["status"] != "ok"]
        if len(bad):
            worst = bad.groupby("ticker").size().sort_values(ascending=False).head(8)
            print(f"   not extracted: {len(bad)} ({', '.join(f'{t} {n}' for t, n in worst.items())})")


def show(ticker):
    paras = read_csv_or_empty(PARAS_CSV)
    if paras.empty:
        print("Nothing cleaned yet: run python src/clean.py first.")
        return
    p = paras[(paras["ticker"] == ticker.upper()) & (paras["section"] == "release")]
    if p.empty:
        print(f"No release paragraphs for {ticker}")
        return
    latest = p[p["filing_date"] == p["filing_date"].max()]
    print(f"{ticker.upper()} release filed {latest['filing_date'].iloc[0]} ({len(latest)} paragraphs)\n")
    for _, r in latest.iterrows():
        tag = "NEW " if str(r["is_new"]).lower() == "true" else "same" if str(r["is_new"]).lower() == "false" else "    "
        print(f"[{tag}] {r['text']}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="*", help="only these tickers")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: all cores)")
    ap.add_argument("--show", metavar="TICKER", help="print a company's latest cleaned release")
    ap.add_argument("--summary", action="store_true", help="print counts from the last run")
    args = ap.parse_args(argv)
    if args.show:
        show(args.show)
    elif args.summary:
        summary()
    else:
        run(args.tickers, args.workers)


if __name__ == "__main__":
    main()
