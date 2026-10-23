"""
PER-DATASET CHART: why a method can "beat naive on 41% of datasets" while its AVERAGE is above 1.

Each dot is one dataset's MASE (green = below 1 = beat naive there, red = above 1 = lost).
The black diamond is the average over all 73 datasets, which is what all_overall_mase.png shows.
The wins are small (just under 1) and the losses are a bit bigger, so the average ends up above 1.

Saves outputs/figures/per_dataset_mase.png   (run after score_all_datasets.py)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
res = pd.read_csv(PROJECT / "outputs" / "all_datasets" / "all_results.csv")
FIG = PROJECT / "outputs" / "figures"

ROWS = [("ARIMA", "fit_10pct", "ARIMA (trained on 10%)"),
        ("Chronos", "zero_shot", "Chronos zero-shot"),
        ("Toto", "zero_shot", "Toto zero-shot"),
        ("Sundial", "zero_shot", "Sundial zero-shot"),
        ("TimesFM", "zero_shot", "TimesFM zero-shot"),
        ("Lag-Llama", "zero_shot", "Lag-Llama zero-shot")]

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(14, 6.5))
rng = np.random.default_rng(0)
for i, (model, method, label) in enumerate(ROWS):
    m = res[(res.model == model) & (res.method == method)].mase.to_numpy()
    y = i + rng.uniform(-0.18, 0.18, len(m))           # small vertical jitter so dots don't hide each other
    ax.scatter(m, y, s=28, alpha=0.8, c=np.where(m < 1, "#2e9e5b", "#d1495b"), edgecolors="none")
    ax.scatter(m.mean(), i, marker="D", s=110, color="black", zorder=3)
    ax.text(1.302, i, f"beat naive on {(m < 1).sum()} of {len(m)}\naverage = {m.mean():.3f}",
            va="center", fontsize=10)
ax.axvline(1.0, color="black", linestyle="--", linewidth=1.2)
ax.text(1.0, -0.75, "naive = 1", ha="center", fontsize=10)
ax.set_yticks(range(len(ROWS)))
ax.set_yticklabels([r[2] for r in ROWS])
ax.set_ylim(len(ROWS) - 0.5, -0.9)
ax.set_xlim(0.95, 1.30)
ax.set_xlabel("MASE on one dataset  (left of the dashed line = beat naive on that dataset)")
ax.set_title("Each dot = one dataset.  Black diamond = average over all 73 (the number in the main chart)",
             fontsize=13)
ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color="#2e9e5b", label="beat naive on this dataset"),
                   plt.Line2D([], [], marker="o", ls="", color="#d1495b", label="lost to naive on this dataset"),
                   plt.Line2D([], [], marker="D", ls="", color="black", label="average of all 73")],
          loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "per_dataset_mase.png", dpi=200)
print("Saved", FIG / "per_dataset_mase.png")
