"""
Slide diagram: how each dataset's rows are split into training (5% / 10%), gap and test.
Uses BNB (2,521 rows) as the example. Saves outputs/figures/data_split.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent.parent / "outputs" / "figures"
INK = "#1d3b1f"
N = 2521
TRAIN5, TRAIN10, GAP_END, TEST_END = 127, 253, 273, 333

fig, axes = plt.subplots(2, 1, figsize=(13, 6.4), gridspec_kw={"height_ratios": [1, 1.7]})
fig.patch.set_alpha(0)


def bar(ax, segments, xmax, y=0.35, h=0.5):
    for start, end, color, label in segments:
        ax.add_patch(Rectangle((start, y), end - start, h, color=color, ec="white", lw=1.5))
        if label:
            ax.text((start + end) / 2, y + h / 2, label, ha="center", va="center", fontsize=11,
                    color="white" if color != "#e6e6e6" else INK, fontweight="bold")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


# Whole file
ax = axes[0]
bar(ax, [(0, TRAIN10, "#2f6fdf", ""), (TRAIN10, GAP_END, "#9aa5b1", ""), (GAP_END, TEST_END, "#2e9e5b", ""),
         (TEST_END, N, "#e6e6e6", "not used")], N)
ax.set_title("Whole BNB file: 2,521 rows (oldest on the left, newest on the right)", fontsize=13, color=INK, loc="left")
ax.set_xticks([0, 500, 1000, 1500, 2000, 2521])
ax.tick_params(colors=INK)
ax.annotate("zoomed in below", xy=(170, 0.3), xytext=(420, 0.05), fontsize=10, color=INK,
            arrowprops=dict(arrowstyle="->", color=INK))

# Zoom: one bar per run, since both runs are tested on the same 60 rows
ax = axes[1]
bar(ax, [(0, TRAIN5, "#8fb4f5", "5% training (127 rows)"),
         (TRAIN5, GAP_END, "#e6e6e6", "not used (146 rows)"),
         (GAP_END, TEST_END, "#2e9e5b", "test (60)")], 360, y=0.68, h=0.42)
bar(ax, [(0, TRAIN10, "#2f6fdf", "10% training (253 rows)"),
         (TRAIN10, GAP_END, "#9aa5b1", "gap\n(20)"),
         (GAP_END, TEST_END, "#2e9e5b", "test (60)")], 360, y=0.12, h=0.42)
ax.set_ylim(0, 1.15)
ax.set_yticks([0.33, 0.89])
ax.set_yticklabels(["10% run", "5% run"], fontsize=12, color=INK)
ax.tick_params(axis="y", length=0)
ax.set_title("Zoomed in: rows 0–360 (both runs are tested on the same 60 rows)", fontsize=13, color=INK, loc="left")
ax.set_xticks([0, TRAIN5, TRAIN10, GAP_END, TEST_END])
ax.tick_params(axis="x", colors=INK)
ax.set_xlabel("row number", color=INK)

fig.tight_layout()
fig.savefig(OUT / "data_split.png", dpi=220, transparent=True)
print("Saved", OUT / "data_split.png")
