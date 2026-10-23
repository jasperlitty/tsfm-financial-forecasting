"""
OUTDATED: uses the old MASE (scaled by each window's day-to-day movement, naive ~0.6) and,
for Lag-Llama, predictions from before the prediction fix. Charts go to outputs/figures/outdated/.
Current pipeline: score_all_datasets.py + make_all_datasets_charts.py.


Make presentation charts from the saved results.

  1. mase_by_coin.png     -> MASE for every coin, model and method (black bar = naive)
  2. mase_overall.png     -> average MASE per model and method
  3. example_forecast.png -> one real test window: actual vs naive vs TimesFM forecasts

Run after score_rmse_mase.py:
    python make_charts.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs"
FIG = OUT / "figures" / "outdated"
FIG.mkdir(exist_ok=True)

COLORS = {"zero_shot": "#9aa5b1", "lora": "#2f6fdf", "full_finetune": "#e07a1f", "full_finetune_lr1e-5": "#8e44ad"}
LABELS = {"zero_shot": "Zero-shot", "lora": "LoRA fine-tune", "full_finetune": "Full fine-tune (lr 1e-3)",
          "full_finetune_lr1e-5": "Full fine-tune (lr 1e-5)"}
METHODS = ["zero_shot", "lora", "full_finetune_lr1e-5"]   # lr 1e-3 full fine-tune left out; lr 1e-5 only exists for TimesFM
COINS = ["BNB", "Bitcoin", "Solana", "Tether", "XRP"]

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
results = pd.read_csv(OUT / "rmse_mase_results.csv")


# ---------- 1. MASE by coin ----------
# Textbook MASE: lower = better. Each coin has its own naive ("no change") MASE, drawn as a black bar;
# a method beats naive on that coin if its dot is left of the black bar.
fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
for ax, model in zip(axes, ["Lag-Llama", "TimesFM"]):
    t = results[results["model"] == model].set_index("coin").loc[COINS]
    y = np.arange(len(COINS))
    for yy, v in zip(y, t["naive_mase"]):
        ax.plot([v, v], [yy - 0.38, yy + 0.38], color="black", linewidth=2.5,
                label="Naive (no change)" if yy == y[0] else None)
    for i, method in enumerate(METHODS):
        if f"{method}_mase" not in t or t[f"{method}_mase"].isna().all():
            continue
        offset = (i - 1) * 0.22
        for yy, v, n in zip(y + offset, t[f"{method}_mase"], t["naive_mase"]):
            ax.plot([n, v], [yy, yy], color=COLORS[method], linewidth=2, alpha=0.5)
            ax.plot(v, yy, "o", color=COLORS[method], markersize=8,
                    label=LABELS[method] if yy == y[0] + offset else None)
    ax.set_yticks(y)
    ax.set_yticklabels(COINS)
    ax.set_xlim(0.3, 1.1)
    ax.set_title(model, fontsize=15, fontweight="bold")
    ax.set_xlabel("MASE  (lower = better; left of black bar = beats naive)")
axes[0].invert_yaxis()   # shared axis: flip once so BNB is on top
fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
fig.suptitle("Fine-tuned on Ethereum, tested on 5 other coins — MASE per coin", fontsize=14)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(FIG / "mase_by_coin.png", dpi=200)
plt.close(fig)


# ---------- 2. Average MASE ----------
naive_avg = results["naive_mase"].groupby(results["model"]).mean().iloc[0]   # same test data for both models
fig, ax = plt.subplots(figsize=(10, 5.2))
x = np.arange(2)
width = 0.26
for i, method in enumerate(METHODS):
    values = [results[results["model"] == m][f"{method}_mase"].mean() for m in ["Lag-Llama", "TimesFM"]]
    for xx, v in zip(x + (i - 1) * width, values):
        if np.isnan(v):
            continue
        ax.plot(xx, v, "o", color=COLORS[method], markersize=13,
                label=LABELS[method] if xx == x[1] + (i - 1) * width else None)
        ax.text(xx, v + 0.004, f"{v:.3f}", ha="center", fontsize=11, color=COLORS[method], fontweight="bold")
ax.axhspan(0.55, naive_avg, color="#e6f4ea")
ax.axhline(naive_avg, color="black", linestyle="--", linewidth=1.2)
ax.text(1.45, naive_avg + 0.001, f"naive = {naive_avg:.3f}", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(["Lag-Llama", "TimesFM"], fontsize=14)
ax.set_xlim(-0.5, 1.7)
ax.set_ylim(0.58, 0.70)
ax.set_ylabel("Average MASE (lower = better)")
ax.set_title("Average MASE across 5 coins (green = beats naive)", fontsize=14)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "mase_overall.png", dpi=200)
plt.close(fig)


# ---------- 3. Example forecast (first test window of BNB) ----------
Y_COLS = [f"Y_{i}" for i in range(20)]
actual = pd.read_csv(PROJECT / "datasets" / "Crypto" / "BNB Historical Data.csv").iloc[0][Y_COLS].to_numpy(float)
zero_shot = pd.read_csv(OUT / "timesfm_ethereum" / "BNB_zero-shot.csv").iloc[0][Y_COLS].to_numpy(float)
lora = pd.read_csv(OUT / "timesfm_ethereum" / "BNB_lora.csv").iloc[0][Y_COLS].to_numpy(float)
full_low = pd.read_csv(OUT / "timesfm_ethereum" / "BNB_full-finetune-lr1e-5.csv").iloc[0][Y_COLS].to_numpy(float)

days = np.arange(0, 21)
cumulative = lambda r: np.concatenate([[0], np.cumsum(r)]) * 100   # running total return, in %

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(days, cumulative(actual), color="black", linewidth=2.5, label="Actual")
ax.plot(days, cumulative(np.zeros(20)), color="black", linestyle="--", linewidth=1.5, label="Naive (no change)")
ax.plot(days, cumulative(zero_shot), color=COLORS["zero_shot"], linewidth=2.5, label="TimesFM zero-shot")
ax.plot(days, cumulative(lora), color=COLORS["lora"], linewidth=2.5, label="TimesFM LoRA")
ax.plot(days, cumulative(full_low), color=COLORS["full_finetune_lr1e-5"], linewidth=2.5,
        label="TimesFM full fine-tune (lr 1e-5)")
ax.set_xlabel("Days into the future")
ax.set_ylabel("Cumulative return (%)")
ax.set_title("Example: one BNB test window — 20-day forecast vs. what actually happened", fontsize=13)
ax.set_xticks([0, 5, 10, 15, 20])
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
fig.tight_layout()
fig.savefig(FIG / "example_forecast.png", dpi=200)
plt.close(fig)

print(f"Charts saved to: {FIG}")
