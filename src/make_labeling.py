"""Week 5: build the hand-labeling page.

Picks 200 earnings-release paragraphs that are new vs. last quarter, spread evenly across the five
sectors and the six years, hides company names, people's titles stay but dates and years are
masked, and writes a self-contained page you open in your browser to label them.

Usage (from the project folder):
    python src/make_labeling.py
    open labeling/label.html            # Mac: opens the page in your browser

Your labels save in the browser as you go. When finished, click "Download my labels" and move
the file into data/labels/ (keep the name my_labels.csv).

Outputs:
    labeling/label.html        the labeling page (no company names, no model scores)
    data/labels/sample.csv     the answer key: which company and filing each item came from
"""
import argparse
import json
import re

import pandas as pd

from config import CLEAN, DATA, ROOT

N_ITEMS = 200
SEED = 2026
MIN_WORDS, MAX_WORDS = 25, 160
OUT_HTML = ROOT / "labeling" / "label.html"
KEY_CSV = DATA / "labels" / "sample.csv"
MONTHS = r"(January|February|March|April|May|June|July|August|September|October|November|December|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sept?\.?|Oct\.?|Nov\.?|Dec\.?)"
COMMON_WORDS = {"american", "bank", "united", "texas", "home", "waste", "general", "international", "union",
                "first", "national", "charles", "northern", "southern", "western", "eastern", "advanced",
                "goldman", "morgan", "service", "intuitive", "thermo", "abbott", "costco", "walt"} - {"goldman", "costco", "abbott"}
BRANDS = {"BAC": ["Bank of America"], "UPS": ["UPS"], "TXN": ["Texas Instruments", "TI"], "HD": ["The Home Depot", "Home Depot"],
          "WM": ["WM", "Waste Management"], "AXP": ["American Express", "Amex"], "UNP": ["Union Pacific"],
          "JPM": ["JPMorgan Chase", "JPMorgan", "J.P. Morgan"], "GS": ["Goldman Sachs"], "MS": ["Morgan Stanley"],
          "C": ["Citigroup", "Citi"], "WFC": ["Wells Fargo"], "USB": ["U.S. Bancorp", "U.S. Bank"], "PNC": ["PNC"],
          "SCHW": ["Charles Schwab", "Schwab"], "SPGI": ["S&P Global"], "MRSH": ["Marsh McLennan", "Marsh"],
          "TRV": ["Travelers"], "CB": ["Chubb"], "BLK": ["BlackRock"], "TMO": ["Thermo Fisher"], "ISRG": ["Intuitive"],
          "LLY": ["Lilly", "Eli Lilly"], "JNJ": ["Johnson & Johnson", "J&J"], "BMY": ["Bristol Myers Squibb", "BMS"],
          "UNH": ["UnitedHealth", "UnitedHealthcare", "Optum"], "CVS": ["CVS Health", "CVS", "Aetna"],
          "MCD": ["McDonald's", "McDonald’s"], "KO": ["Coca-Cola"], "PG": ["P&G", "Procter & Gamble"],
          "LOW": ["Lowe's", "Lowe’s"], "TGT": ["Target"], "COST": ["Costco"], "WMT": ["Walmart", "Sam's Club"],
          "SBUX": ["Starbucks"], "CMG": ["Chipotle"], "ROST": ["Ross", "Ross Dress for Less", "dd's DISCOUNTS"],
          "TJX": ["TJX", "T.J. Maxx", "Marshalls", "HomeGoods"], "NKE": ["Nike", "NIKE"], "LULU": ["lululemon"],
          "PEP": ["PepsiCo", "Frito-Lay"], "IBM": ["IBM"], "CRM": ["Salesforce"], "NOW": ["ServiceNow"],
          "ADBE": ["Adobe"], "INTU": ["Intuit", "TurboTax", "QuickBooks"], "AMD": ["AMD"], "AVGO": ["Broadcom"],
          "QCOM": ["Qualcomm"], "NVDA": ["NVIDIA"], "ACN": ["Accenture"], "CSCO": ["Cisco"], "ORCL": ["Oracle"],
          "CAT": ["Caterpillar"], "DE": ["Deere", "John Deere"], "HON": ["Honeywell"], "FDX": ["FedEx"],
          "LMT": ["Lockheed Martin", "Lockheed"], "RTX": ["RTX", "Raytheon", "Pratt & Whitney", "Collins Aerospace"],
          "PH": ["Parker Hannifin", "Parker"], "EMR": ["Emerson"], "ETN": ["Eaton"], "ITW": ["ITW", "Illinois Tool Works"],
          "CSX": ["CSX"], "NSC": ["Norfolk Southern"], "ABT": ["Abbott"], "DHR": ["Danaher"], "AMGN": ["Amgen"],
          "GILD": ["Gilead"], "MDT": ["Medtronic"], "MRK": ["Merck", "MSD"], "PFE": ["Pfizer"], "ABBV": ["AbbVie"],
          "AAPL": ["Apple"], "MSFT": ["Microsoft"]}
SUFFIXES = r"\b(inc|incorporated|corp|corporation|co|company|companies|plc|ltd|limited|group|holdings?|the)\b\.?"


def company_names():
    """Name variants per ticker from SEC's company list (already cached by collect.py)."""
    try:
        from collect import TICKERS_URL, load_ticker_map  # noqa: F401
        from edgar import fetch_json
        raw = fetch_json(TICKERS_URL)
    except SystemExit:
        raw = {}
    names = {}
    for row in raw.values():
        title = re.sub(r"\s*/.*$", "", row["title"])           # "COSTCO WHOLESALE CORP /NEW" -> "COSTCO WHOLESALE CORP"
        core = re.sub(SUFFIXES, "", title, flags=re.I)
        core = re.sub(r"[,]+", " ", core).strip(" .&-")
        variants = {title, core}
        first = core.split()[0] if core.split() else ""
        if len(first) >= 4 and first.lower() not in COMMON_WORDS:
            variants.add(first)          # "Honeywell", "Microsoft", "Chubb"; not "United", "Home", "Bank"
        ticker = row["ticker"].upper()
        variants |= set(BRANDS.get(ticker, []))
        names[ticker] = sorted((v for v in variants if v), key=len, reverse=True)
    return names


def mask(text, ticker, names):
    for n in names.get(ticker, []):
        text = re.sub(rf"(?<![\w]){re.escape(n)}(?![\w])", "[COMPANY]", text, flags=re.I)
    # Tickers only where they appear as tickers ("NYSE: HON"), never as words ("now", "low").
    text = re.sub(r"\b(NYSE|NASDAQ|Nasdaq|NYSE American)\s*:\s*[A-Z.]{1,6}\b", r"\1: [COMPANY]", text)
    text = re.sub(rf"\b{MONTHS}\s+\d{{1,2}}(,\s*\d{{4}})?", "[DATE]", text)
    text = re.sub(r"\b(19|20)\d{2}\b", "[YEAR]", text)
    text = re.sub(r"\b(fiscal\s+)?(FY|Q[1-4])\s?'?\d{2}\b", r"\2[YY]", text, flags=re.I)
    text = re.sub(r"(\[COMPANY\]\s*){2,}", "[COMPANY] ", text)
    return text


def pick(paras):
    p = paras[(paras["section"] == "release")
              & (paras["is_new"].astype(str).str.lower() == "true")
              & paras["words"].between(MIN_WORDS, MAX_WORDS)].copy()
    p["year"] = p["filing_date"].astype(str).str[:4]
    p = p.drop_duplicates("text")
    groups = p.groupby(["sector", "year"])
    per = max(1, N_ITEMS // groups.ngroups)
    sample = groups.apply(lambda g: g.sample(min(len(g), per), random_state=SEED)).reset_index(drop=True)
    if len(sample) < N_ITEMS:
        rest = p.drop(index=p.index[p["text"].isin(sample["text"])])
        sample = pd.concat([sample, rest.sample(N_ITEMS - len(sample), random_state=SEED)])
    return sample.sample(frac=1, random_state=SEED).head(N_ITEMS).reset_index(drop=True)


def build():
    paras = pd.read_csv(CLEAN / "paragraphs.csv.gz")
    sample = pick(paras)
    names = company_names()
    sample["item"] = [f"L{i + 1:03d}" for i in range(len(sample))]
    sample["shown_text"] = [mask(t, tk, names) for t, tk in zip(sample["text"], sample["ticker"])]
    KEY_CSV.parent.mkdir(parents=True, exist_ok=True)
    sample[["item", "ticker", "sector", "accession", "para", "filing_date", "words", "text", "shown_text"]] \
        .to_csv(KEY_CSV, index=False)
    items = [{"id": r.item, "text": r.shown_text} for r in sample.itertuples()]
    page = TEMPLATE.replace("__ITEMS__", json.dumps(items).replace("</", "<\\/"))
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(page, encoding="utf-8")
    print(f"Wrote {len(items)} items to {OUT_HTML}")
    print(f"  by sector: {sample['sector'].value_counts().to_dict()}")
    print(f"  by year:   {sample['filing_date'].astype(str).str[:4].value_counts().sort_index().to_dict()}")
    print(f"Answer key (don't open it until you're done labeling): {KEY_CSV}")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Signal Lab labeling</title>
<style>
:root{color-scheme:light dark;--bg:light-dark(#fafafa,#121214);--card:light-dark(#fff,#1b1b1f);--ink:light-dark(#141414,#ececef);--mut:light-dark(#6b6b72,#a0a0a8);--line:light-dark(#e4e4e8,#2a2a30);--c1:#c2410c;--c2:#ea8a45;--c3:#8a8a93;--c4:#4f9a6b;--c5:#1f7a46}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}
.w{max-width:860px;margin:0 auto;padding:24px 18px 60px}
header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px}
h1{font-size:22px;margin:0}.mut{color:var(--mut);font-size:14px}
.bar{height:6px;background:var(--line);border-radius:9px;margin:14px 0 22px;overflow:hidden}.bar i{display:block;height:100%;background:var(--ink);width:0;transition:width .3s}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:clamp(20px,4vw,34px)}
.id{font-size:13px;color:var(--mut);display:flex;justify-content:space-between}
.text{font-size:19px;line-height:1.65;margin:14px 0 26px;min-height:120px}
.text mark{background:color-mix(in srgb,var(--mut) 18%,transparent);color:inherit;border-radius:4px;padding:0 3px}
.scores{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px}
.scores button{min-height:74px;border-radius:12px;border:1.5px solid var(--line);background:var(--card);color:var(--ink);font:inherit;cursor:pointer;display:grid;place-items:center;gap:2px;padding:8px 4px}
.scores button b{font-size:22px}.scores button span{font-size:12.5px;color:var(--mut);line-height:1.2;text-align:center}
.scores button:hover,.scores button:focus-visible{outline:none;border-color:var(--ink)}
.scores button.on{color:#fff;border-color:transparent}.scores button.on span{color:#fff}
.s1.on{background:var(--c1)}.s2.on{background:var(--c2)}.s3.on{background:var(--c3)}.s4.on{background:var(--c4)}.s5.on{background:var(--c5)}
.row{display:flex;flex-wrap:wrap;gap:10px;justify-content:space-between;align-items:center;margin-top:16px}
.row button,.row label{font:inherit;font-size:14px}.ghost{background:none;border:1px solid var(--line);color:var(--ink);border-radius:999px;min-height:40px;padding:0 16px;cursor:pointer}
.ghost:hover{border-color:var(--ink)}
details{margin-top:26px;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 18px}
summary{cursor:pointer;font-weight:600}
.guide{display:grid;gap:10px;margin-top:12px}.g{display:grid;grid-template-columns:2.2em minmax(0,1fr);gap:10px;font-size:15px}
.g b{font-size:18px}.g p{margin:0}.g em{color:var(--mut)}
.done{text-align:center;padding:30px 10px}.done h2{margin:0 0 8px}
.dl{background:var(--ink);color:var(--bg);border:0;border-radius:999px;min-height:46px;padding:0 22px;font:inherit;font-weight:600;cursor:pointer}
kbd{font:12px ui-monospace,monospace;border:1px solid var(--line);border-radius:5px;padding:1px 5px}
@media(max-width:560px){.scores button span{display:none}.scores button{min-height:56px}}
</style></head><body><div class="w">
<header><h1>Signal Lab: tone labeling</h1><span class="mut" id="count"></span></header>
<div class="bar"><i id="bar"></i></div>
<div id="main"></div>
<details id="guideBox" open><summary>Scoring guide</summary>
<p class="mut" style="margin:10px 0 0">How confident or cautious does management sound? Judge the words, not whether the numbers are good. Example sentences are made up.</p>
<div class="guide">
<div class="g"><b>1</b><p><strong>Clearly cautious.</strong> Weak results, lowered outlook, explicit warnings or worry. <em>"Demand deteriorated sharply and we are lowering our full-year guidance."</em></p></div>
<div class="g"><b>2</b><p><strong>Somewhat cautious.</strong> Hedged, mentions headwinds or uncertainty, mixed but leaning negative. <em>"Results were in line, though we remain mindful of a softer consumer environment."</em></p></div>
<div class="g"><b>3</b><p><strong>Neutral.</strong> Factual reporting or description with no clear tone. <em>"Revenue was $4.2 billion. Operating expenses included restructuring charges."</em></p></div>
<div class="g"><b>4</b><p><strong>Somewhat confident.</strong> Positive results or outlook, measured language. <em>"We delivered solid growth and continue to see healthy demand."</em></p></div>
<div class="g"><b>5</b><p><strong>Clearly confident.</strong> Strong, enthusiastic, record results or raised outlook. <em>"Record quarter with accelerating momentum; we are raising guidance."</em></p></div>
</div>
<p class="mut" style="margin:12px 0 0">Keys: <kbd>1</kbd>–<kbd>5</kbd> score · <kbd>S</kbd> skip if unclear · <kbd>←</kbd> back · <kbd>→</kbd> next. Aim for a steady pace: 20–40 seconds each.</p>
</details>
</div>
<script>
{
const ITEMS=__ITEMS__;
const KEY='signal-lab-labels-v1';
const NAMES={1:'Clearly cautious',2:'Somewhat cautious',3:'Neutral',4:'Somewhat confident',5:'Clearly confident'};
let state={labels:{},pos:0};
try{const s=JSON.parse(localStorage.getItem(KEY)||'null');if(s&&s.labels)state=s}catch(e){}
let shownAt=Date.now();
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(state))}catch(e){}};
const esc=s=>s.replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pretty=t=>esc(t).replace(/\[(COMPANY|DATE|YEAR|YY)\]/g,m=>`<mark>${m.slice(1,-1).toLowerCase()}</mark>`);
const doneCount=()=>Object.keys(state.labels).length;
const firstOpen=()=>{const i=ITEMS.findIndex(x=>!state.labels[x.id]);return i<0?ITEMS.length:i};
function render(){
 const n=doneCount();
 document.getElementById('count').textContent=`${n} of ${ITEMS.length} labeled`;
 document.getElementById('bar').style.width=(100*n/ITEMS.length)+'%';
 const main=document.getElementById('main');
 if(state.pos>=ITEMS.length){
  main.innerHTML=`<div class="card done"><h2>${n===ITEMS.length?'All done. Thank you!':'End of the list'}</h2>
  <p class="mut">${n} labeled${n<ITEMS.length?`, ${ITEMS.length-n} still open`:''}. Download your labels and move the file into <b>signal-lab/data/labels/</b>.</p>
  <div class="row" style="justify-content:center"><button class="dl" id="dl">Download my labels</button>${n<ITEMS.length?'<button class="ghost" id="open">Go to the first open item</button>':''}<button class="ghost" id="back">Back</button></div></div>`;
  document.getElementById('dl').onclick=download;
  const o=document.getElementById('open');if(o)o.onclick=()=>{state.pos=firstOpen();save();render()};
  document.getElementById('back').onclick=()=>go(-1);
  return}
 const it=ITEMS[state.pos],cur=state.labels[it.id];
 main.innerHTML=`<div class="card"><div class="id"><span>Item ${state.pos+1} of ${ITEMS.length}</span><span>${it.id}</span></div>
 <div class="text">${pretty(it.text)}</div>
 <div class="scores">${[1,2,3,4,5].map(k=>`<button class="s${k}${cur&&cur.label==k?' on':''}" data-k="${k}"><b>${k}</b><span>${NAMES[k]}</span></button>`).join('')}</div>
 <div class="row"><button class="ghost" id="prev">← Back</button>
 <button class="ghost" id="skip">${cur&&cur.label==='skip'?'Skipped ✓':'Skip (unclear)'}</button>
 <button class="ghost" id="next">Next →</button></div></div>
 <div class="row"><span class="mut">Progress saves automatically in this browser.</span><button class="ghost" id="dl2">Download my labels</button></div>`;
 main.querySelectorAll('.scores button').forEach(b=>b.onclick=()=>mark(+b.dataset.k));
 document.getElementById('prev').onclick=()=>go(-1);
 document.getElementById('next').onclick=()=>go(1);
 document.getElementById('skip').onclick=()=>mark('skip');
 document.getElementById('dl2').onclick=download;
 shownAt=Date.now()}
function mark(v){const it=ITEMS[state.pos];
 state.labels[it.id]={label:v,seconds:Math.round((Date.now()-shownAt)/1000),at:new Date().toISOString()};
 save();setTimeout(()=>go(1),v==='skip'?0:180);render()}
function go(d){state.pos=Math.max(0,Math.min(ITEMS.length,state.pos+d));save();render()}
function download(){
 const rows=[['item','label','seconds','labeled_at']].concat(ITEMS.filter(x=>state.labels[x.id]).map(x=>{const l=state.labels[x.id];return [x.id,l.label,l.seconds,l.at]}));
 const blob=new Blob([rows.map(r=>r.join(',')).join('\n')+'\n'],{type:'text/csv'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='my_labels.csv';document.body.appendChild(a);a.click();a.remove()}
document.addEventListener('keydown',e=>{if(e.target.closest('input,textarea'))return;
 if(state.pos<ITEMS.length&&/^[1-5]$/.test(e.key))mark(+e.key);
 else if(e.key==='s'||e.key==='S'){if(state.pos<ITEMS.length)mark('skip')}
 else if(e.key==='ArrowLeft')go(-1);else if(e.key==='ArrowRight')go(1)});
if(doneCount()===0)state.pos=0;
render();
}
</script></body></html>"""


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    build()


if __name__ == "__main__":
    main()
