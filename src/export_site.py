"""Week 7: export the results the Signal Lab web page shows, as one small JSON file.

Usage (from the project folder):
    python src/export_site.py

Output:
    site/signal_lab_data.json
"""
import json

import numpy as np
import pandas as pd

from config import CLEAN, DATA, ROOT

SCORES, RESULTS, LABELS = DATA / "scores", DATA / "results", DATA / "labels"
OUT = ROOT / "site" / "signal_lab_data.json"
# Worked examples (ticker, year-month of day 0): one where tone caught what the numbers hid, one it missed.
CASES = {"hit": ("LULU", "2025-09"), "miss": ("LULU", "2025-06")}


def clean(x):
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def records(df):
    return [{k: clean(v) for k, v in row.items()} for row in df.to_dict("records")]


def main():
    react = pd.read_csv(SCORES / "reactions.csv")
    filings = pd.read_csv(DATA / "filings.csv")
    paras = pd.read_csv(CLEAN / "paragraphs.csv.gz", usecols=["section"])
    results = pd.read_csv(RESULTS / "main_results.csv")
    quint = pd.read_csv(RESULTS / "quintiles.csv")
    board = pd.read_csv(LABELS / "scoreboard.csv")
    labels = pd.read_csv(LABELS / "my_labels.csv")

    meta = {"releases": int((filings["kind"] == "release").sum() - filings["duplicate"].astype(str).str.lower().eq("true")[filings["kind"] == "release"].sum()),
            "companies": int(filings["ticker"].nunique()),
            "paragraphs": int(len(paras)),
            "release_paragraphs": int((paras["section"] == "release").sum()),
            "first": str(react["day0"].min()), "last": str(react["day0"].max()),
            "hand_labels": int(labels["label"].astype(str).isin(list("12345")).sum()),
            "median_move": clean(react["ar_2d"].abs().median() * 100)}

    pick = lambda name: records(results[results["model"] == name])[0] if (results["model"] == name).any() else None  # noqa: E731
    methods = []
    for label in ("Dictionary", "FinBERT", "AI model"):
        b = board[board["method"].str.startswith(label.split()[0] if label != "Dictionary" else "Dictionary")]
        if label == "AI model":
            b = board[board["method"] == "Large language model"]
        methods.append({"method": label,
                        "labels": records(b)[0] if len(b) else None,
                        "main": pick(f"{label}: main"),
                        "with_expectations": pick(f"{label}: with expectations"),
                        "early": pick(f"{label}: 2021-2024"), "late": pick(f"{label}: 2025-2026"),
                        "drift": pick(f"{label}: drift days 2-20"),
                        "quintiles": [clean(v) for v in quint[quint["method"] == label].sort_values("fifth")["avg_return_pp"]]})

    # Company explorer: one row per release with each method's tone change and the 2-day reaction.
    fb = pd.read_csv(SCORES / "finbert_documents.csv")[["accession", "finbert_new_change"]]
    llm = pd.read_csv(SCORES / "llm_documents.csv")[["accession", "llm_new_change", "guidance_raised", "guidance_lowered"]]
    sur = pd.read_csv(SCORES / "surprises.csv")[["accession", "beat"]]
    sectors = pd.read_csv(DATA / "companies.csv")[["ticker", "sector"]]
    x = react.merge(fb, on="accession", how="left").merge(llm, on="accession", how="left").merge(sur, on="accession", how="left")
    x = x.merge(sectors, on="ticker", how="left").sort_values(["ticker", "day0"])
    companies = {}
    for t, g in x.groupby("ticker"):
        companies[t] = {"sector": g["sector"].iloc[0],
                        "rows": [[r.day0, clean(r.finbert_new_change), clean(r.llm_new_change),
                                  clean(r.ar_2d * 100 if pd.notna(r.ar_2d) else np.nan),
                                  1 if str(r.guidance_raised).lower() == "true" else -1 if str(r.guidance_lowered).lower() == "true" else 0,
                                  None if pd.isna(r.beat) else int(r.beat)]
                                 for r in g.itertuples()]}

    # Worked examples: each release, its reaction, and the model's reading of its most cautious paragraphs.
    lp_all = pd.read_csv(SCORES / "llm_paragraphs.csv")
    text_all = pd.read_csv(CLEAN / "paragraphs.csv.gz", usecols=["accession", "para", "text"])
    sur_all = pd.read_csv(SCORES / "surprises.csv")
    cases = {}
    for key, (ticker, ym) in CASES.items():
        c = x[(x["ticker"] == ticker) & (x["day0"].astype(str).str.startswith(ym))]
        if not len(c):
            continue
        acc = c["accession"].iloc[0]
        lp = lp_all[lp_all["accession"] == acc].merge(text_all[text_all["accession"] == acc], on=["accession", "para"])
        if key == "miss":
            # The outlook paragraphs, scored or not: a guidance cut written as new numbers in last quarter's
            # sentence counts as "repeated" (numbers are ignored when comparing wording), so no model reads it.
            lp = text_all[text_all["accession"] == acc].merge(lp_all[lp_all["accession"] == acc], on=["accession", "para"], how="left")
            lp = lp[lp["text"].str.contains("expect|guidance|outlook", case=False)].sort_values("para")
        else:
            lp = lp.sort_values(["llm_tone", "para"])
        s = sur_all[sur_all["accession"] == acc]
        cases[key] = {"ticker": ticker, "day0": c["day0"].iloc[0], "ar_2d": clean(c["ar_2d"].iloc[0] * 100),
                      "eps_estimate": clean(s["eps_estimate"].iloc[0]) if len(s) else None,
                      "eps_reported": clean(s["eps_reported"].iloc[0]) if len(s) else None,
                      "llm_change": clean(c["llm_new_change"].iloc[0]), "finbert_change": clean(c["finbert_new_change"].iloc[0]),
                      "guidance_lowered": str(c["guidance_lowered"].iloc[0]).lower() == "true",
                      "paragraphs": [{"tone": None if pd.isna(r.llm_tone) else int(r.llm_tone),
                                      "guidance": None if pd.isna(r.guidance) else r.guidance,
                                      "reason": None if pd.isna(r.reason) else r.reason,
                                      "excerpt": " ".join(str(r.text).split()[:50]) + ("…" if len(str(r.text).split()) > 50 else "")}
                                     for r in lp.head(4).itertuples()]}
    case = cases
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"meta": meta, "methods": methods, "companies": companies, "case": case}, indent=1))
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB): {len(companies)} companies, worked examples: {', '.join(case)}")


if __name__ == "__main__":
    main()
