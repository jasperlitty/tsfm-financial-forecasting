"""
CHART: Timestral with vs without covariates (other markets as extra inputs), zero-shot.
Reads outputs/probabilistic/results.csv (run score_probabilistic.py first).
Writes outputs/figures/timestral_covariates.png and prints the table.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
res = pd.read_csv(PROJECT / "outputs" / "probabilistic" / "results.csv")
c = res[res.model == "Timestral+covariates"].copy()
GROUP = {"AUD_USD": "G7 FX", "EUR_USD": "G7 FX", "GBP_USD": "G7 FX", "NZD_USD": "G7 FX", "USD_CAD": "G7 FX",
         "USD_CHF": "G7 FX", "USD_JPY": "G7 FX", "USD_KRW": "Asian FX", "USD_SGD": "Asian FX", "USD_THB": "Asian FX",
         "USD_VND": "Asian FX", "USD_MXN": "MXN + ZAR", "USD_ZAR": "MXN + ZAR", "NASDAQ": "US equities", "S&P500": "US equities"}
c["group"] = c.name.str.replace(" Historical Data", "").map(GROUP)
c = c.dropna(subset=["group"])
VERS = [("no_cov", "Timestral alone", "#9aa5b1"), ("peers", "+ other markets in the group", "#e8590c"),
        ("factor_vol", "+ market factor & volatility gauge", "#2f6fdf")]
groups = ["G7 FX", "Asian FX", "MXN + ZAR", "US equities", "ALL"]

table = {}
for v, _, _ in VERS:
    s = c[c.job == v]
    table[v] = {g: (s if g == "ALL" else s[s.group == g])[["scaled_crps", "mase"]].mean() for g in groups}
print("Scaled CRPS (past spread = 1) / MASE (naive = 1), lower = better")
for g in groups:
    print(f"  {g:12s} " + "  ".join(f"{v}: {table[v][g].scaled_crps:.3f} / {table[v][g].mase:.3f}" for v, _, _ in VERS))

fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
for ax, col, title in [(axes[0], "scaled_crps", "Risk forecast (scaled CRPS, past spread = 1)"),
                       (axes[1], "mase", "Point forecast (MASE, naive = 1)")]:
    vals = []
    for k, (v, label, color) in enumerate(VERS):
        ys = [table[v][g][col] for g in groups]
        vals += ys
        xs = np.arange(len(groups)) + (k - 1) * 0.26
        ax.bar(xs, ys, 0.24, color=color, label=label)
        for x, y in zip(xs, ys):
            ax.text(x, y, f"{y:.3f}", ha="center", va="bottom", fontsize=8, rotation=90)
    n = c[c.job == "no_cov"].groupby("group").name.nunique()
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{g}\n({n.get(g, n.sum())})" if g != "ALL" else f"ALL\n({n.sum()})" for g in groups])
    lo, hi = min(vals), max(vals)
    ax.set_ylim(lo - (hi - lo) * 0.8 - 0.005, hi + (hi - lo) * 0.6 + 0.005)
    ax.axvline(len(groups) - 1.5, color="#bbbbbb", lw=1)
    ax.set_title(title, fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=3)
fig.suptitle("Does Timestral forecast better when it can also see related markets? (zero-shot, lower = better)", fontsize=13)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(PROJECT / "outputs" / "figures" / "timestral_covariates.png", dpi=200)
print("saved timestral_covariates.png")
