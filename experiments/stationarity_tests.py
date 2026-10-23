"""
STATIONARITY TESTS (ADF + KPSS) ON ALL 73 DATASETS

A series is "stationary" if its average and spread stay roughly the same over time.
Each dataset's full daily-return series is rebuilt from its rows (row 0 gives the first 270 days,
every later row adds one new day), and two versions are tested:
  - daily returns   (what the models forecast)
  - log price       (running total of the returns, i.e. the price level)

Two standard tests, which look at it from opposite directions:
  ADF  : starts by assuming NOT stationary (a random walk). p < 0.05 -> evidence it IS stationary.
  KPSS : starts by assuming stationary.                    p < 0.05 -> evidence it is NOT stationary.
Verdict:
  stationary      ADF says stationary  and KPSS does not object
  non-stationary  ADF can't reject     and KPSS says non-stationary
  mixed           the two tests disagree

Writes outputs/stationarity/stationarity_tests.csv, a summary by asset class,
and outputs/figures/stationarity.png

Run:  python stationarity_tests.py      (needs statsmodels)
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

warnings.simplefilter("ignore", InterpolationWarning)

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs" / "stationarity"
FIG = PROJECT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
COLS = [f"X_{i}" for i in range(250)] + [f"Y_{i}" for i in range(20)]
CATEGORIES = ["Crypto", "Equities", "ETF", "MSCI", "EM", "G7", "REIT", "Rates"]
ALPHA = 0.05


def full_series(csv):
    rows = pd.read_csv(csv)[COLS].to_numpy()
    series = np.concatenate([rows[0], rows[1:, -1]])
    bad = ~np.isfinite(series)
    if bad.any():   # Tether has 2 infinite days near the end of the file (a price recorded as 0)
        print(f"  {Path(csv).stem}: dropping {bad.sum()} non-finite day(s)")
    return series[~bad]


def test(series):
    adf_stat, adf_p, *_ = adfuller(series, autolag="AIC")
    kpss_stat, kpss_p, *_ = kpss(series, regression="c", nlags="auto")
    adf_stationary, kpss_stationary = adf_p < ALPHA, kpss_p >= ALPHA
    verdict = ("stationary" if adf_stationary and kpss_stationary
               else "non-stationary" if not adf_stationary and not kpss_stationary else "mixed")
    return {"adf_stat": adf_stat, "adf_p": adf_p, "kpss_stat": kpss_stat, "kpss_p": kpss_p, "verdict": verdict}


manifest = pd.read_csv(PROJECT / "outputs" / "all_datasets" / "manifest.csv")
rows = []
for _, d in manifest.iterrows():
    returns = full_series(PROJECT / d.source_csv)
    log_price = np.cumsum(returns)
    for kind, series in (("returns", returns), ("log_price", log_price)):
        rows.append({"category": d.category, "name": d["name"], "series": kind, "days": len(series),
                     "lag1_autocorr": pd.Series(series).autocorr(1), **test(series)})

res = pd.DataFrame(rows)
res.to_csv(OUT / "stationarity_tests.csv", index=False)

summary = (res.groupby(["series", "category"]).verdict.value_counts().unstack(fill_value=0)
           .reindex(columns=["stationary", "mixed", "non-stationary"], fill_value=0))
summary.to_csv(OUT / "stationarity_summary.csv")
print(summary.to_string())
print("\nTotals:\n", res.groupby("series").verdict.value_counts().unstack(fill_value=0).to_string())

# ---------- chart: share of datasets in each verdict, per asset class, returns vs prices ----------
colors = {"stationary": "#2e9e5b", "mixed": "#f0c04b", "non-stationary": "#d1495b"}
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, kind, title in [(axes[0], "log_price", "Price level"), (axes[1], "returns", "Daily returns (what we forecast)")]:
    s = summary.loc[kind].reindex(CATEGORIES)
    pct = s.div(s.sum(axis=1), axis=0) * 100
    left = np.zeros(len(CATEGORIES))
    for v in ["stationary", "mixed", "non-stationary"]:
        ax.barh(CATEGORIES, pct[v], left=left, color=colors[v], label=v)
        for i, (l, val, n) in enumerate(zip(left, pct[v], s[v])):
            if n:
                ax.text(l + val / 2, i, str(n), ha="center", va="center", color="white", fontsize=10)
        left += pct[v].values
    ax.set_title(title, fontsize=13)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of datasets (number in each bar = count)")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(1.05, -0.32), ncol=3)
fig.suptitle("Stationarity tests (ADF + KPSS) on all 73 datasets", fontsize=14)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(FIG / "stationarity.png", dpi=200)
print("Saved:", OUT / "stationarity_tests.csv", "and", FIG / "stationarity.png")
