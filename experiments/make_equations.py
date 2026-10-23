"""
Make a slide-ready image of the RMSE and MASE equations with short descriptions.
Saves outputs/figures/metric_equations.png (transparent background).

Run:
    python make_equations.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK = "#1d3b1f"   # dark green, matches the slides

fig = plt.figure(figsize=(12, 8.6))
fig.patch.set_alpha(0)


def text(x, y, s, size, **kw):
    fig.text(x, y, s, fontsize=size, color=INK, va="top", **kw)


# RMSE
text(0.03, 0.97, "RMSE  (Root Mean Squared Error)", 20, fontweight="bold")
text(0.06, 0.89, r"$\mathrm{RMSE} = \sqrt{\dfrac{1}{N}\sum_{i=1}^{N}\left(y_i - \hat{y}_i\right)^2}$", 24)
text(0.06, 0.71, "Typical size of a forecast miss, in return units (0.046 ≈ 4.6% off per day).\n"
                 "Lower is better. Squaring makes big misses count more.", 15, linespacing=1.5)

# MASE (relative to the naive "no change" guess on the same test days, so naive = 1)
text(0.03, 0.57, "MASE  (Mean Absolute Scaled Error)", 20, fontweight="bold")
text(0.06, 0.49, r"$\mathrm{MASE} = \dfrac{\frac{1}{N}\sum_{i=1}^{N} |\,y_i - \hat{y}_i\,|}"
                 r"{\frac{1}{N}\sum_{i=1}^{N} |\,y_i - 0\,|}$", 24)
text(0.06, 0.22, "Model's average error ÷ the naive \"no change\" guess's average error, on the same test days.\n"
                 "Naive = 1.  Below 1 = beats naive,  above 1 = worse  (1.05 = 5% more error than naive).",
     15, linespacing=1.5)

# Symbols
text(0.03, 0.06, r"$y_i$ = actual return,   $\hat{y}_i$ = predicted return,   "
                 r"$N$ = 60 test windows × 20 days per dataset,   naive predicts 0",
     13, style="italic")

fig.savefig(OUT / "metric_equations.png", dpi=220, transparent=True)
print(f"Saved: {OUT / 'metric_equations.png'}")
