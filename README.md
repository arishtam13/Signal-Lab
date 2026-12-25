# Signal Lab
# Signal Lab: does management's language move stocks?

Does a change in the tone of a company's earnings release predict how its stock reacts, beyond what the reported numbers explain? This project scores 1,789 earnings releases from 75 S&P 500 companies (January 2021 onward) with three methods: a finance dictionary, FinBERT and a large language model. It grades each against hand-labeled passages and tests the scores against two-day abnormal stock returns.

**Status:** analysis complete (weeks 1–6). Interactive results page: `site/signal-lab.html`.

## Results

**When management's tone becomes more confident than last quarter, the stock does better over the next two days, beyond what the reported numbers, guidance and analyst expectations explain.**

| | Dictionary (Loughran-McDonald) | FinBERT | AI model (Claude Haiku 5.5) |
| --- | --- | --- | --- |
| Agreement with 99 hand-labeled paragraphs (rank correlation) | 0.34 | 0.68 | 0.68 |
| Effect of a 1 SD shift toward confidence on 2-day abnormal return | +0.23 pp (p = 0.10) | **+0.50 pp (p = 0.007)** | **+0.51 pp (p = 0.004)** |
| ... also controlling for the EPS surprise vs. analyst estimates | +0.13 pp (p = 0.32) | **+0.41 pp (p = 0.020)** | **+0.37 pp (p = 0.034)** |
| 2021–2024 only | +0.14 pp (p = 0.38) | **+0.54 pp (p = 0.033)** | **+0.48 pp (p = 0.048)** |
| 2025–2026 only | +0.40 pp (p = 0.11) | +0.42 pp (p = 0.12) | +0.56 pp (p = 0.06) |
| Drift, days +2 to +20 | +0.05 pp (p = 0.75) | −0.23 pp (p = 0.17) | −0.19 pp (p = 0.26) |

Regressions control for revenue growth, EPS change, guidance raised/lowered, sector and calendar quarter, with standard errors clustered by company. The most-confident fifth of tone shifts beat the most-cautious fifth by about 1.1–1.2 percentage points over two days after controls.

**Reading it honestly**
- The methods that agree best with human judgment are the ones that predict returns; the word list does worst on both tests.
- About a quarter of the effect overlaps with the earnings surprise; three quarters remain.
- FinBERT and the AI model carry largely the same signal (in one regression, each falls to about +0.31 pp, neither significant).
- **Pre-registered check not met:** the effect keeps its sign and size in 2025–2026, but that period alone (≈525 releases) is not significant at 5%. More companies would settle it.
- With a stricter threshold for testing three methods (p < 0.017), both AI methods pass in the main test but not once analyst expectations are added.
- No drift after day 2: the market absorbs the information quickly.
- Known blind spot: guidance cut only in the numbers, inside last quarter's unchanged sentence (e.g. lululemon, June 2025), is invisible to tone methods.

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
