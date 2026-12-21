"""Week 6, step 4: the main test (as pre-registered in the README).

Does a change in management's tone predict the 2-day abnormal return, after controlling for the
actual results? For each tone method:

    abnormal return (2 days) = tone change + revenue growth + EPS change + guidance raised / lowered
                               + sector and calendar-quarter effects
    standard errors clustered by company

Tone change is standardized (1 = one standard deviation), so its coefficient reads as "a typical
shift toward confident language goes with X percentage points of extra return".

Also reports:
    out-of-sample check   the same model estimated on 2021-2024 releases and on 2025-2026 releases
    controlled spread     average return by fifth of tone change, after removing what the controls explain
    robustness            1-day and 5-day returns; extreme returns trimmed
    horse race            FinBERT and the AI model in the same regression

Usage (from the project folder):
    pip install -r requirements.txt    # adds statsmodels
    python src/analysis.py

Output:
    data/results/main_results.csv, data/results/quintiles.csv
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from config import DATA

SCORES = DATA / "scores"
RESULTS = DATA / "results"
METHODS = {"Dictionary": ("lm_documents.csv", "tone_new_change"),
           "FinBERT": ("finbert_documents.csv", "finbert_new_change"),
           "AI model": ("llm_documents.csv", "llm_new_change")}
CONTROLS = "rev_growth + eps_change + guide_up + guide_down + C(sector) + C(quarter)"


def winsor(s, p=0.01):
    lo, hi = s.quantile(p), s.quantile(1 - p)
    return s.clip(lo, hi)


def load():
    react = pd.read_csv(SCORES / "reactions.csv")
    fund = pd.read_csv(SCORES / "fundamentals.csv")[["accession", "rev_growth", "eps_change"]]
    llm = pd.read_csv(SCORES / "llm_documents.csv")[["accession", "guidance_raised", "guidance_lowered"]]
    d = react.merge(fund, on="accession", how="left").merge(llm, on="accession", how="left")
    surprises = SCORES / "surprises.csv"
    if surprises.exists():
        d = d.merge(pd.read_csv(surprises)[["accession", "eps_surprise", "beat"]], on="accession", how="left")
    else:
        d["eps_surprise"], d["beat"] = np.nan, np.nan
    sectors = pd.read_csv(DATA / "companies.csv")[["ticker", "sector"]]
    d = d.merge(sectors, on="ticker", how="left")
    for name, (file, col) in METHODS.items():
        s = pd.read_csv(SCORES / file)
        if "section" in s:
            s = s[s["section"] == "release"]
        d = d.merge(s[["accession", col]].rename(columns={col: name}), on="accession", how="left")
    d["day0"] = pd.to_datetime(d["day0"])
    d["quarter"] = d["day0"].dt.to_period("Q").astype(str)
    d["year"] = d["day0"].dt.year
    d["guide_up"] = d["guidance_raised"].astype(str).str.lower().eq("true").astype(int)
    d["guide_down"] = d["guidance_lowered"].astype(str).str.lower().eq("true").astype(int)
    # Extreme values of the controls (tiny prior-year bases, one-off charges) are capped at the 1st/99th percentile.
    d["rev_growth"] = winsor(d["rev_growth"])
    d["eps_change"] = winsor(d["eps_change"])
    d["eps_surprise"] = winsor(d["eps_surprise"])
    for col in ("ar_1d", "ar_2d", "ar_5d", "ar_drift"):
        d[col] = d[col] * 100  # percentage points
    return d


def fit(d, y, tone_cols, extra=()):
    cols = [y, "rev_growth", "eps_change", "guide_up", "guide_down", "sector", "quarter", "ticker"] + tone_cols + list(extra)
    df = d.dropna(subset=cols).copy()
    for c in tone_cols:
        df[c + "_z"] = (df[c] - df[c].mean()) / df[c].std()
    rhs = " + ".join(c + "_z" for c in tone_cols) + " + " + CONTROLS + "".join(" + " + e for e in extra)
    model = smf.ols(f"{y} ~ {rhs}", data=df)
    res = model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df["ticker"])[0]})
    return res, df


def tone_row(res, col, n, label):
    k = col + "_z"
    lo, hi = res.conf_int().loc[k]
    return {"model": label, "n": n, "effect_pp_per_sd": res.params[k], "ci_low": lo, "ci_high": hi,
            "p_value": res.pvalues[k], "r2": res.rsquared}


def main():
    d = load()
    d = d.rename(columns={"AI model": "AI_model"})
    names = {"Dictionary": "Dictionary", "FinBERT": "FinBERT", "AI_model": "AI model"}
    d["ar_2d_trim"] = winsor(d["ar_2d"])
    rows = []

    print("MAIN TEST: 2-day abnormal return on tone change, controlling for results, guidance,")
    print("sector and calendar quarter; standard errors clustered by company.\n")
    print(f"{'method':12s} {'effect of 1 SD shift':>22s}   {'95% range':>18s}   {'p-value':>8s}   {'releases':>8s}")
    for col, label in names.items():
        res, df = fit(d, "ar_2d", [col])
        row = tone_row(res, col, len(df), f"{label}: main")
        rows.append(row)
        print(f"{label:12s} {row['effect_pp_per_sd']:+19.2f} pp   [{row['ci_low']:+.2f}, {row['ci_high']:+.2f}] pp   "
              f"{row['p_value']:8.3f}   {row['n']:8d}")

    print("\nCONTROLS (from the AI-model regression): what the numbers themselves explain")
    res, df = fit(d, "ar_2d", ["AI_model"])
    for c, what in (("rev_growth", "revenue growth (per +10%)"), ("eps_change", "EPS change (per +1% of price)"),
                    ("guide_up", "guidance raised"), ("guide_down", "guidance lowered")):
        scale = 0.1 if c == "rev_growth" else 0.01 if c == "eps_change" else 1
        print(f"   {what:32s} {res.params[c] * scale:+.2f} pp   (p = {res.pvalues[c]:.3f})")

    print("\nOUT-OF-SAMPLE CHECK: does the effect hold in each period on its own?")
    for col, label in names.items():
        parts = []
        for period, mask in (("2021-2024", d["year"] <= 2024), ("2025-2026", d["year"] >= 2025)):
            res, df = fit(d[mask], "ar_2d", [col])
            row = tone_row(res, col, len(df), f"{label}: {period}")
            rows.append(row)
            parts.append(f"{period}: {row['effect_pp_per_sd']:+.2f} pp (p = {row['p_value']:.3f}, n = {row['n']})")
        print(f"   {label:12s} " + "   ".join(parts))

    print("\nROBUSTNESS (effect of a 1 SD shift, pp)")
    print(f"   {'method':12s} {'1-day':>14s} {'2-day':>14s} {'5-day':>14s} {'2-day trimmed':>16s}")
    for col, label in names.items():
        cells = []
        for y in ("ar_1d", "ar_2d", "ar_5d", "ar_2d_trim"):
            res, df = fit(d, y, [col])
            row = tone_row(res, col, len(df), f"{label}: {y}")
            rows.append(row)
            star = "*" if row["p_value"] < 0.05 else " "
            cells.append(f"{row['effect_pp_per_sd']:+.2f}{star} (p={row['p_value']:.2f})")
        print(f"   {label:12s} " + " ".join(f"{c:>15s}" for c in cells))
    print("   * = p < 0.05")

    print("\nHORSE RACE: FinBERT and the AI model in the same regression")
    res, df = fit(d, "ar_2d", ["FinBERT", "AI_model"])
    for col, label in (("FinBERT", "FinBERT"), ("AI_model", "AI model")):
        row = tone_row(res, col, len(df), f"Horse race: {label}")
        rows.append(row)
        print(f"   {label:10s} {row['effect_pp_per_sd']:+.2f} pp   (p = {row['p_value']:.3f})")

    if d["eps_surprise"].notna().sum() > 200:
        print("\nWITH ANALYST EXPECTATIONS: adding the EPS surprise vs. Wall Street's estimate and whether it beat")
        print(f"{'':3s}{'method':12s} {'without':>22s}   {'with expectations':>26s}")
        for col, label in names.items():
            sub = d.dropna(subset=["eps_surprise", "beat"])
            r0, df0 = fit(sub, "ar_2d", [col])
            r1, df1 = fit(sub, "ar_2d", [col], extra=("eps_surprise", "beat"))
            a0, a1 = tone_row(r0, col, len(df0), f"{label}: same sample"), tone_row(r1, col, len(df1), f"{label}: with expectations")
            rows += [a0, a1]
            print(f"   {label:12s} {a0['effect_pp_per_sd']:+.2f} pp (p = {a0['p_value']:.3f})   "
                  f"{a1['effect_pp_per_sd']:+.2f} pp (p = {a1['p_value']:.3f}, n = {a1['n']})")
        r1, _ = fit(d.dropna(subset=["eps_surprise", "beat"]), "ar_2d", ["AI_model"], extra=("eps_surprise", "beat"))
        print(f"   (beating the estimate itself: {r1.params['beat']:+.2f} pp, p = {r1.pvalues['beat']:.3f})")

    print("\nAFTER THE REACTION: does tone predict drift from day +2 to day +20, once the surprise is priced in?")
    for col, label in names.items():
        res, df = fit(d, "ar_drift", [col])
        row = tone_row(res, col, len(df), f"{label}: drift days 2-20")
        rows.append(row)
        print(f"   {label:12s} {row['effect_pp_per_sd']:+.2f} pp   [{row['ci_low']:+.2f}, {row['ci_high']:+.2f}]   p = {row['p_value']:.3f}")

    print("\nCONTROLLED SPREAD: average return by fifth of tone change, after removing what the controls explain")
    quint = []
    for col, label in names.items():
        sub = d.dropna(subset=["ar_2d", "rev_growth", "eps_change", col]).copy()
        base = smf.ols(f"ar_2d ~ {CONTROLS}", data=sub).fit()
        sub["resid"] = base.resid + sub["ar_2d"].mean()
        sub["fifth"] = pd.qcut(sub[col], 5, labels=[1, 2, 3, 4, 5])
        m = sub.groupby("fifth", observed=True)["resid"].mean()
        quint += [{"method": label, "fifth": int(k), "avg_return_pp": v} for k, v in m.items()]
        print(f"   {label:12s} " + "  ".join(f"{v:+.2f}" for v in m.values) + f"   spread {m.iloc[-1] - m.iloc[0]:+.2f} pp")
    print("   (fifths from most cautious shift to most confident shift)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "main_results.csv", index=False)
    pd.DataFrame(quint).to_csv(RESULTS / "quintiles.csv", index=False)
    print(f"\nSaved {RESULTS / 'main_results.csv'} and {RESULTS / 'quintiles.csv'}")


if __name__ == "__main__":
    main()
