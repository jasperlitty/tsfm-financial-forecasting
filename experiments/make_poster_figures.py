"""
POSTER FIGURES (42 x 27 in poster, CS independent study session)
Large fonts and one colour scheme for every chart. All numbers are read from the results files:
  outputs/all_datasets/all_results.csv, outputs/probabilistic/results.csv,
  outputs/longer_finetune/results.csv, outputs/regime_v2/all/*.csv
Writes outputs/figures/poster/*.png (300 dpi)
Run: python make_poster_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

P = Path(__file__).resolve().parent.parent
O = P / "outputs"
FIG = O / "figures" / "poster"
FIG.mkdir(parents=True, exist_ok=True)
INK, GREEN, RED, GREY, ORANGE, BLUE, PURPLE, LIGHT = ("#133817", "#2e9e5b", "#d1495b", "#9aa5b1", "#d35400",
                                                      "#2f6fdf", "#8e44ad", "#e9ebe8")
plt.rcParams.update({"font.size": 20, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#444444", "axes.labelcolor": INK,
                     "xtick.color": "#333333", "ytick.color": "#333333", "axes.titleweight": "bold",
                     "axes.titlesize": 22, "axes.titlecolor": INK, "savefig.dpi": 300})
res = pd.read_csv(O / "all_datasets" / "all_results.csv")
prob = pd.read_csv(O / "probabilistic" / "results.csv")
Y_COLS = [f"Y_{i}" for i in range(20)]
LEVELS = np.round(np.arange(0.1, 0.91, 0.1), 2)


def mase(model, method):
    return res[(res.model == model) & (res.method == method)].set_index("name").mase


def pr(model, job, col):
    return prob[(prob.model == model) & (prob.job == job)].set_index("name")[col]


# ---------- 1. point forecasts: every model zero-shot vs predict 0% ----------
zero = mase("Baseline", "zero")
rows = [("Predict 0% (no model)", zero, INK), ("Chronos-2", mase("Chronos", "zero_shot"), GREEN),
        ("Timestral (Mistral)", mase("Timestral", "zero_shot"), ORANGE),
        ("ARIMA", mase("ARIMA", "fit_newest5pct"), GREY), ("Toto", mase("Toto", "zero_shot"), GREEN),
        ("Sundial", mase("Sundial", "zero_shot"), GREEN), ("Moirai 2.0", mase("Moirai", "zero_shot_standardized"), GREEN),
        ("TimesFM 2.5", mase("TimesFM", "zero_shot"), GREEN), ("Lag-Llama", mase("Lag-Llama", "zero_shot"), GREEN),
        ("Naive: repeat last day", mase("Baseline", "naive"), GREY)]
fig, ax = plt.subplots(figsize=(9.4, 5.7))
for i, (label, s, c) in enumerate(rows):
    s = s.reindex(zero.index)
    ax.barh(i, s.mean(), color=c, height=0.68)
    wins = "" if label.startswith(("Predict", "Naive")) else f"   beats 0% on {int((s < zero).sum())}/72"
    ax.text(s.mean() + 0.004, i, f"{s.mean():.3f}{wins}", va="center", fontsize=17, color=INK)
ax.axvline(zero.mean(), color=INK, ls="--", lw=2)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=18)
ax.invert_yaxis()
ax.set_xlim(0.6, 1.16)
ax.set_xlabel("MASE (naive = 1, lower = better)")
fig.tight_layout()
fig.savefig(FIG / "p1_point.png")
plt.close(fig)

# ---------- 2. fine-tuning: short (5-10%) and long (50%, 400-1000 steps) ----------
fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.5), gridspec_kw={"width_ratios": [1.25, 1]})
models = ["Chronos", "TimesFM", "Toto", "Sundial", "Lag-Llama"]
methods = [("lora_5pct", "LoRA 5%", "#8fb4f5"), ("full_5pct", "Full 5%", "#c39bd3"),
           ("lora_10pct", "LoRA 10%", BLUE), ("full_10pct", "Full 10%", PURPLE)]
ax = axes[0]
for k, (me, lab, c) in enumerate(methods):
    ch = [(mase(mo, me).mean() / mase(mo, "zero_shot").mean() - 1) * 100 for mo in models]
    ax.bar(np.arange(len(models)) + (k - 1.5) * 0.2, ch, 0.19, color=c, label=lab)
ax.axhline(0, color=INK, lw=1.5)
ax.set_xticks(range(len(models))); ax.set_xticklabels(["Chro-\nnos", "Times\nFM", "Toto", "Sun-\ndial", "Lag-\nLlama"], fontsize=15)
ax.set_ylabel("MASE change vs zero-shot (%)\n(above 0 = worse)", fontsize=17)
ax.set_title("Short: 5-10% of data", fontsize=18)
ax.legend(frameon=False, fontsize=14, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
lf = pd.read_csv(O / "longer_finetune" / "results.csv")
ax = axes[1]
jobs = [("lora_400", "LoRA 400", "#8fb4f5"), ("full_400", "Full 400", "#c39bd3"),
        ("lora_1000", "LoRA 1000", BLUE), ("full_1000", "Full 1000", PURPLE)]
for i, mo in enumerate(["Chronos", "TimesFM"]):
    g = lf[lf.model == mo].groupby("job").mase.mean()
    for k, (j, lab, c) in enumerate(jobs):
        ax.bar(i + (k - 1.5) * 0.2, (g[j] / g["zero_shot"] - 1) * 100, 0.19, color=c, label=lab if i == 0 else None)
ax.axhline(0, color=INK, lw=1.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Chronos", "TimesFM"], fontsize=16)
ax.set_title("Long: 50%, 400-1,000 steps", fontsize=17)
ax.legend(frameon=False, fontsize=14, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
fig.tight_layout()
fig.savefig(FIG / "p2_finetune.png")
plt.close(fig)

# ---------- 3. risk forecasts: CRPS vs coverage, arrows = full fine-tune 5% ----------
fig, ax = plt.subplots(figsize=(9.4, 7.2))
pts = {"Chronos-2": ("Chronos", "zero_shot", GREEN), "Timestral": ("Timestral", "zero_shot", ORANGE),
       "TimesFM": ("TimesFM", "zero_shot", GREEN), "Toto": ("Toto", "zero_shot", GREEN),
       "Sundial": ("Sundial", "zero_shot", GREEN), "Lag-Llama": ("Lag-Llama", "zero_shot", GREEN),
       "Moirai": ("Moirai", "zero_shot_standardized", GREEN),
       "Past-year spread": ("Baseline", "past_spread", INK), "Recent volatility": ("Baseline", "recent_vol", INK)}
label_at = {"Chronos-2": (0.69, 0.9850), "Timestral": (0.875, 0.9850), "TimesFM": (0.69, 1.0055),
            "Toto": (0.915, 1.0115), "Moirai": (0.915, 1.0070), "Past-year spread": (0.915, 1.0005),
            "Sundial": (0.590, 1.0185), "Lag-Llama": (0.69, 1.0130), "Recent volatility": (0.66, 0.9930)}
for lab, (mo, job, c) in pts.items():
    x, y = pr(mo, job, "coverage_80").mean(), pr(mo, job, "scaled_crps").mean()
    ax.scatter(x, y, s=240, color=c, marker="s" if mo == "Baseline" else "o", zorder=3, edgecolor="white", linewidth=1.5)
    tx, ty = label_at[lab]
    ax.annotate(lab, (x, y), (tx, ty), fontsize=15, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=1, shrinkB=8))
    if mo in ("Chronos", "TimesFM", "Sundial", "Lag-Llama", "Toto"):
        x2, y2 = pr(mo, "full_5pct", "coverage_80").mean(), pr(mo, "full_5pct", "scaled_crps").mean()
        if abs(x2 - x) + abs(y2 - y) > 0.002:
            ax.annotate("", (x2, y2), (x, y), arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=2.5, mutation_scale=22))
ax.axvline(0.8, color=INK, ls="--", lw=1.6)
ax.axhline(1.0, color=INK, ls=":", lw=1.6)
ax.axhspan(0.975, 1.0, color=GREEN, alpha=0.06)
ax.text(0.803, 1.0265, "ideal: 80% inside", fontsize=14, color=INK)
ax.text(0.555, 0.9815, "better than no model", fontsize=14, color=GREEN)
ax.text(0.555, 1.0265, "too narrow (overconfident)", fontsize=14, color=BLUE)
ax.text(0.995, 0.9815, "too wide", fontsize=14, color=RED, ha="right")
ax.text(0.995, 1.0225, "ARIMA: 93%, 1.109\n(off the chart)", fontsize=13, color="#666666", ha="right")
ax.set_xlim(0.55, 1.0); ax.set_ylim(0.979, 1.029)
ax.set_xlabel("Share of actual returns inside the model's 80% range")
ax.set_ylabel("CRPS (past-year spread = 1, lower = better)")
ax.legend(handles=[plt.Line2D([], [], color=PURPLE, lw=2.5, marker=">", markersize=10, label="after full fine-tuning (5%)")],
          frameon=False, fontsize=15, loc="upper left", bbox_to_anchor=(0.0, 0.93))
fig.tight_layout()
fig.savefig(FIG / "p3_risk.png")
plt.close(fig)

# ---------- 4. fan chart example (S&P 500, one test window) ----------
man = pd.read_csv(O / "all_datasets" / "manifest.csv").set_index("name")
d = man.loc["S&P500 Historical Data"]
test = pd.read_csv(P / d.test_csv)
w = 55
X, Y = test.iloc[w][[f"X_{i}" for i in range(250)]].to_numpy(float) * 100, test.iloc[w][Y_COLS].to_numpy(float) * 100


def q(folder, job):
    df = pd.read_csv(O / "probabilistic" / folder / job / d.category / f"{d.name}.csv").sort_values(["window", "quantile"])
    return df[df.window == w][Y_COLS].to_numpy(float) * 100


fig, axes = plt.subplots(1, 2, figsize=(9.4, 6.6), sharey=True)
for ax, (folder, lab, c) in zip(axes, [("timestral", "Timestral: well-sized range", ORANGE), ("sundial", "Sundial: range too narrow", BLUE)]):
    Q = q(folder, "zero_shot")
    hx, fx = np.arange(-40, 0), np.arange(0, 20)
    ax.plot(hx, X[-40:], color="#666666", lw=1.6)
    ax.fill_between(fx, Q[0], Q[-1], color=c, alpha=0.28, lw=0, label="80% range")
    ax.plot(fx, Q[4], color=c, lw=2.5, label="median")
    inside = (Y >= Q[0]) & (Y <= Q[-1])
    ax.scatter(fx[inside], Y[inside], s=55, color=INK, zorder=3, label="actual (inside)")
    ax.scatter(fx[~inside], Y[~inside], s=70, color=RED, marker="X", zorder=3, label="actual (outside)")
    ax.axvline(-0.5, color="#999999", lw=1)
    ax.set_title(f"{lab}\n{inside.sum()}/20 days inside", fontsize=17)
    ax.set_xlabel("trading day (0 = forecast start)", fontsize=15)
    ax.tick_params(labelsize=14)
axes[0].set_ylabel("S&P 500 daily return (%)", fontsize=16)
axes[1].legend(frameon=False, fontsize=12, loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "p4_fan.png")
plt.close(fig)

# ---------- 5. calibration by regime (heatmap) ----------
cov = pd.read_csv(O / "regime_v2" / "all" / "coverage_by_regime.csv").set_index("state")
show = ["Past spread", "ARIMA", "Chronos", "Timestral", "TimesFM", "Toto", "Moirai", "Lag-Llama", "Sundial"]
cov = cov[show]
win = pd.read_csv(O / "regime_v2" / "all" / "windows.csv") if (O / "regime_v2" / "all" / "windows.csv").exists() else None
fig, ax = plt.subplots(figsize=(9.4, 5.1))
im = ax.imshow(cov.to_numpy() - 80, cmap="RdBu_r", vmin=-28, vmax=28, aspect="auto")
for i in range(cov.shape[0]):
    for j in range(cov.shape[1]):
        v = cov.iat[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=16, color="white" if abs(v - 80) > 18 else INK)
ax.set_yticks(range(len(cov))); ax.set_yticklabels(cov.index, fontsize=16)
ax.set_xticks(range(len(show))); ax.set_xticklabels(["Past spread", "ARIMA", "Chronos", "Timestral", "TimesFM", "Toto",
                                                     "Moirai", "Lag-Llama", "Sundial"], fontsize=14, rotation=35, ha="right")
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("% inside minus 80\nred = too wide, blue = too narrow", fontsize=13)
cb.ax.tick_params(labelsize=12)
ax.spines[:].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "p5_regime_calibration.png")
plt.close(fig)

# ---------- 6. regime selector vs best single forecaster ----------
sr = pd.read_csv(O / "regime_v2" / "all" / "summary_range.csv").set_index(pd.read_csv(O / "regime_v2" / "all" / "summary_range.csv").columns[0])
keep = [("Regime selector (cross-validated)", "Regime selector", GREEN), ("Chronos", "Chronos-2 always", GREY),
        ("Timestral", "Timestral always", GREY), ("Recent vol", "Recent volatility", GREY),
        ("Past spread", "Past-year spread", GREY), ("Oracle (best each window, cheating)", "Oracle (hindsight)", "#cccccc")]
fig, ax = plt.subplots(figsize=(9.4, 3.5))
for i, (k, lab, c) in enumerate(keep):
    v = sr.loc[k, "scaled_crps"]
    ax.barh(i, v, color=c, height=0.66)
    ax.text(v + 0.001, i, f"{v:.3f}", va="center", fontsize=16)
ax.set_yticks(range(len(keep))); ax.set_yticklabels([k[1] for k in keep], fontsize=17)
ax.invert_yaxis(); ax.set_xlim(0.95, 1.008)
ax.set_xlabel("Risk forecast CRPS (past-year spread = 1, lower = better)", fontsize=16)
fig.tight_layout()
fig.savefig(FIG / "p6_regime_selector.png")
plt.close(fig)

# ---------- 7. Timestral covariates ----------
c = prob[prob.model == "Timestral+covariates"].copy()
grp = {"AUD_USD": "G7 FX", "EUR_USD": "G7 FX", "GBP_USD": "G7 FX", "NZD_USD": "G7 FX", "USD_CAD": "G7 FX", "USD_CHF": "G7 FX",
       "USD_JPY": "G7 FX", "USD_KRW": "Asian FX", "USD_SGD": "Asian FX", "USD_THB": "Asian FX", "USD_VND": "Asian FX",
       "USD_MXN": "MXN+ZAR", "USD_ZAR": "MXN+ZAR", "NASDAQ": "US equities", "S&P500": "US equities"}
c["group"] = c.name.str.replace(" Historical Data", "").map(grp)
groups = ["G7 FX", "Asian FX", "MXN+ZAR", "US equities", "All 15"]
fig, ax = plt.subplots(figsize=(9.4, 5.75))
for k, (col, lab, colr) in enumerate([("mase", "point forecast (MASE)", BLUE), ("scaled_crps", "risk forecast (CRPS)", ORANGE)]):
    piv = c.pivot_table(index="name", columns="job", values=col)
    piv["group"] = piv.index.str.replace(" Historical Data", "").map(grp)
    ch = [((piv[piv.group == g].peers.mean() if g != "All 15" else piv.peers.mean()) /
           (piv[piv.group == g].no_cov.mean() if g != "All 15" else piv.no_cov.mean()) - 1) * 100 for g in groups]
    xs = np.arange(len(groups)) + (k - 0.5) * 0.36
    ax.bar(xs, ch, 0.34, color=colr, label=lab)
    for x, v in zip(xs, ch):
        ax.text(x, v - 0.02 if v < 0 else v + 0.01, f"{v:+.2f}", ha="center", va="top" if v < 0 else "bottom", fontsize=12)
ax.axhline(0, color=INK, lw=1.5)
ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, fontsize=16)
ax.set_ylabel("error change with other\nmarkets as inputs (%)", fontsize=16)
ax.set_ylim(-0.75, 0.3)
ax.legend(frameon=False, fontsize=14, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "p7_covariates.png")
plt.close(fig)

# ---------- 8. which asset classes the AI models help (risk) ----------
cats = ["ETF", "MSCI", "Equities", "EM", "G7", "Rates", "Crypto", "REIT"]
labs = [("Chronos", "zero_shot", "Chronos"), ("Timestral", "zero_shot", "Timestral"), ("TimesFM", "zero_shot", "TimesFM"),
        ("Moirai", "zero_shot_standardized", "Moirai"), ("Baseline", "recent_vol", "Recent vol")]
tab = np.array([[prob[(prob.model == mo) & (prob.job == jb) & (prob.category == ct)].scaled_crps.mean() for ct in cats]
                for mo, jb, _ in labs])
fig, ax = plt.subplots(figsize=(9.4, 5.1))
im = ax.imshow((tab - 1) * 100, cmap="RdYlGn_r", vmin=-4, vmax=4, aspect="auto")
for i in range(tab.shape[0]):
    for j in range(tab.shape[1]):
        ax.text(j, i, f"{(tab[i, j] - 1) * 100:+.1f}", ha="center", va="center", fontsize=14)
ax.set_xticks(range(len(cats))); ax.set_xticklabels(["ETF", "MSCI", "Equity", "EM FX", "G7 FX", "Rates", "Crypto", "REIT"], fontsize=15)
ax.set_yticks(range(len(labs))); ax.set_yticklabels([l[2] for l in labs], fontsize=15)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cb.set_label("CRPS vs past spread (%)\ngreen = better", fontsize=12)
cb.ax.tick_params(labelsize=11)
ax.spines[:].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "p8_asset_class.png")
plt.close(fig)
print("saved", sorted(p.name for p in FIG.glob("*.png")))

# ---------- 9. covariates per series: % error change with other markets (peers) vs Timestral alone ----------
cv = prob[prob.model == "Timestral+covariates"]
order = [("G7 FX", ["EUR_USD", "GBP_USD", "USD_JPY", "USD_CHF", "USD_CAD", "AUD_USD", "NZD_USD"]),
         ("Asian FX", ["USD_KRW", "USD_SGD", "USD_THB", "USD_VND"]), ("MXN + ZAR", ["USD_MXN", "USD_ZAR"]),
         ("US equities", ["NASDAQ", "S&P500"])]
gcol = {"G7 FX": GREEN, "Asian FX": BLUE, "MXN + ZAR": ORANGE, "US equities": PURPLE}
labels, dm, dc, cols = [], [], [], []
for g, names in order:
    for n in names:
        r = cv[cv.name == f"{n} Historical Data"].set_index("job")
        dm.append((r.loc["peers", "mase"] / r.loc["no_cov", "mase"] - 1) * 100)
        dc.append((r.loc["peers", "scaled_crps"] / r.loc["no_cov", "scaled_crps"] - 1) * 100)
        labels.append(n.replace("_", "/")); cols.append(gcol[g])
fig, ax = plt.subplots(figsize=(9.4, 5.5))
yy = np.arange(len(labels))
ax.barh(yy - 0.2, dm, 0.38, color=BLUE, label="point forecast (MASE)")
ax.barh(yy + 0.2, dc, 0.38, color=ORANGE, label="risk forecast (CRPS)")
ax.axvline(0, color=INK, lw=1.5)
ax.set_yticks(yy); ax.set_yticklabels(labels, fontsize=13)
for t, c in zip(ax.get_yticklabels(), cols):
    t.set_color(c); t.set_fontweight("bold")
ax.invert_yaxis()
start = 0
for g, names in order:                                    # group brackets on the right
    end = start + len(names) - 1
    ax.axhspan(start - 0.5, end + 0.5, color=gcol[g], alpha=0.06, lw=0)
    ax.text(ax.get_xlim()[1] if False else 0.0, 0, "")   # placeholder to keep layout simple
    start = end + 1
lo = min(min(dm), min(dc)); hi = max(max(dm), max(dc))
ax.set_xlim(lo - 0.15, hi + 0.55)
start = 0
for g, names in order:
    end = start + len(names) - 1
    ax.text(hi + 0.5, (start + end) / 2, g, ha="right", va="center", fontsize=15, color=gcol[g], fontweight="bold")
    start = end + 1
ax.set_xlabel("error change with other markets as inputs (%), below 0 = better", fontsize=16)
ax.legend(frameon=False, fontsize=15, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(FIG / "p9_cov_series.png")
plt.close(fig)
print("better MASE", sum(v < 0 for v in dm), "better CRPS", sum(v < 0 for v in dc))
