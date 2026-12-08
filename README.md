# Signal Lab: does management's language move stocks?

Does a change in the tone of a company's earnings release predict how its stock reacts, beyond what the reported numbers explain? This project scores 1,789 earnings releases from 75 S&P 500 companies (January 2021 onward) with three methods: a finance dictionary, FinBERT and a large language model. It grades each against hand-labeled passages and tests the scores against two-day abnormal stock returns.

**Status:** weeks 1–2 done: 1,789 earnings releases collected for all 75 companies (median 24 per company). Week 3 done: 1,788 of 1,789 releases and 1,744 of 1,792 MD&A sections cleaned into 343,569 paragraphs, each flagged new or repeated vs. last quarter. (Missing MD&As are mostly 10-Ks that place MD&A in a separate annual-report exhibit.) Next: tone scoring.

## Pre-registration

Written before looking at any results.

- **Hypothesis:** a more cautious tone than the same company's previous quarter predicts a lower two-day abnormal return, after controlling for revenue growth, EPS change and guidance direction.
- **Main test:** regression of abnormal return (day 0 to day +1, stock minus S&P 500) on tone change plus controls and sector and quarter effects, with standard errors clustered by company. Run once per method.
- **Out-of-sample check:** fit on fiscal 2021–2024, test on fiscal 2025 onward.
- **What counts as a finding:** a tone-change effect that keeps its sign and stays significant at 5% in the out-of-sample years. Every variant tried will be reported.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export SEC_USER_AGENT="Your Name your@email.com"      # required by the SEC; Windows: set SEC_USER_AGENT=...
python src/collect.py --tickers AAPL MSFT              # try two companies first
python src/collect.py                                   # then all 75 (about 30-45 minutes)
python src/collect.py --summary                         # check counts
python src/clean.py                                     # week 3: clean text (20-40 minutes)
python src/clean.py --show AAPL                         # read one cleaned release
python -m pytest tests                                  # offline checks of the collection logic
```

## Data

| Source | Used for | Terms |
| --- | --- | --- |
| [SEC EDGAR](https://www.sec.gov/os/accessing-edgar-data) | Earnings releases (8-K Item 2.02, Exhibit 99.1), 10-Q and 10-K filings | Public. Declared User-Agent, under 10 requests per second. |
| [Loughran-McDonald Master Dictionary](https://sraf.nd.edu/loughranmcdonald-master-dictionary/) | Dictionary tone scores (week 4) | For individual research use. |

`data/filings.csv` lists every document with its filing date, SEC acceptance time and the quarter it reports (`period_end`). Raw documents go in `data/raw/<TICKER>/` and are not committed to git; anyone can rebuild them with `collect.py`.

## Layout

```
data/companies.csv   75 tickers, 15 per sector
data/filings.csv     one row per document (built by collect.py)
src/config.py        settings
src/edgar.py         polite EDGAR client: User-Agent, rate limit, retries, cache
src/collect.py       weeks 1-2: find and download filings
src/clean.py         week 3: release narratives and MD&A paragraphs, flagged new or repeated
tests/               offline tests
notebooks/           exploration
site/                exports for the portfolio page
```
