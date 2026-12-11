"""
TIMESTRAL CHART: Timestral zero-shot vs Chronos zero-shot, ARIMA and predicting 0%, by asset class
(Standard Chartered's MASE, naive = repeat last day = 1). Saves outputs/figures/timestral_by_asset_class.png
Run after score_all_datasets.py.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
res = pd.read_csv(PROJECT / "outputs" / "all_datasets" / "all_results.csv")
CATS = ["Crypto", "Equities", "ETF", "MSCI", "EM", "G7", "REIT", "Rates"]
SERIES = [("Baseline", "zero", "Predict 0%", "#4d4d4d"), ("ARIMA", "fit_newest5pct", "ARIMA (newest 5%)", "#5d8a63"),
          ("Chronos", "zero_shot", "Chronos zero-shot", "#9aa5b1"), ("Timestral", "zero_shot", "Timestral zero-shot", "#e8590c")]

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(14, 5.8))
x = np.arange(len(CATS) + 1)
w = 0.2
for k, (model, method, label, color) in enumerate(SERIES):
    r = res[(res.model == model) & (res.method == method)]
    vals = [r[r.category == c].mase.mean() for c in CATS] + [r.mase.mean()]
    bars = ax.bar(x + (k - 1.5) * w, vals, w, label=label, color=color)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", fontsize=7.5, rotation=90)
counts = res[(res.model == "Timestral") & (res.method == "zero_shot")].groupby("category").name.nunique()
ax.set_xticks(x)
ax.set_xticklabels([f"{c}\n({counts.get(c, 0)})" for c in CATS] + [f"ALL\n({counts.sum()})"])
ax.axvline(len(CATS) - 0.5, color="#bbbbbb", lw=1)
lo = res[res.model.isin(["Timestral", "Chronos", "ARIMA", "Baseline"]) & (res.method != "naive")].groupby(["model", "category"]).mase.mean().min()
ax.set_ylim(lo - 0.03, 0.76)
ax.set_ylabel("Average MASE (naive = repeat last day = 1, lower = better)")
ax.set_title("Timestral (Mistral) zero-shot vs Chronos, ARIMA and predicting 0%, by asset class", fontsize=13)
ax.legend(frameon=False, ncol=4, loc="upper left")
fig.tight_layout()
fig.savefig(PROJECT / "outputs" / "figures" / "timestral_by_asset_class.png", dpi=200)
print("saved")
