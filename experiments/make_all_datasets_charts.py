"""
CHARTS FOR THE ALL-DATASETS EXPERIMENT (run after score_all_datasets.py)

  all_overall_mase.png     average MASE for every model and method, next to the non-AI baselines
  all_by_asset_class.png   heatmap: % better/worse than naive, per asset class
  all_win_rates.png        how often each method is better / about the same / worse than
                           (left) naive and (right) the same model's zero-shot.
                           Differences under TIE (1%) count as "about the same", so tiny
                           noise isn't counted as a win or a loss.
  all_training_time.png    average time per run

MASE = Standard Chartered's definition (see score_all_datasets.py): naive = repeat the last day's
return, MASE averaged over the 20 horizons, so naive = 1. Tether is excluded.
Saved to outputs/figures/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs" / "all_datasets"
FIG = PROJECT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

FOLDERS = {"Lag-Llama": "lag-llama", "TimesFM": "timesfm", "Chronos": "chronos", "Toto": "toto", "Sundial": "sundial"}
METHODS = ["zero_shot", "lora_5pct", "lora_10pct", "full_5pct", "full_10pct"]
LABELS = {"zero_shot": "Zero-shot", "lora_5pct": "LoRA (5%)", "lora_10pct": "LoRA (10%)",
          "full_5pct": "Full (5%)", "full_10pct": "Full (10%)"}
COLORS = {"zero_shot": "#9aa5b1", "lora_5pct": "#8fb4f5", "lora_10pct": "#2f6fdf",
          "full_5pct": "#c39bd3", "full_10pct": "#8e44ad"}
CATEGORIES = ["Crypto", "Equities", "ETF", "MSCI", "EM", "G7", "REIT", "Rates"]

# non-AI baselines: (model, method) -> (label, colour)
BASELINES = {("Baseline", "naive"): ("Naive (repeat last day)", "#222222"),
             ("Baseline", "zero"): ("Predict 0%", "#4d4d4d"),
             ("Baseline", "mean_20d"): ("Average of last 20 days", "#8c8c8c"),
             ("Baseline", "mean_5d"): ("Average of last 5 days", "#c8c8c8"),
             ("ARIMA", "fit_5pct"): ("ARIMA (oldest 5%)", "#f5a25d"),
             ("ARIMA", "fit_newest5pct"): ("ARIMA (newest 5%)", "#d35400")}
TIE = 0.01        # differences smaller than 1% are counted as "about the same"
NOISE_NOTE = ("Lag-Llama and Sundial forecasts are the median of random samples (20 and 100, no fixed seed), "
              "so their scores include sampling noise.")

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
res = pd.read_csv(OUT / "all_results.csv")
manifest = pd.read_csv(OUT / "manifest.csv")
res["vs_naive_pct"] = (res.mase / res.naive_mase - 1) * 100
N_DATASETS = res["name"].nunique()


def complete(model):
    """Datasets where every method has finished, so each method is averaged over the same datasets."""
    r = res[res.model == model]
    counts = r.groupby("name").method.nunique()
    return r[r.name.isin(counts[counts == len(METHODS)].index)]


def rows_for(model, method):
    if (model, method) in BASELINES:
        return res[(res.model == model) & (res.method == method)]
    r = complete(model)
    return r[r.method == method]


MODELS = [m for m in FOLDERS if not complete(m).empty]


# ---------- 1. Overall average MASE: baselines group + one group per model ----------
def value_label(x, v, i, color):
    """Number above a dot; alternates between two heights so neighbouring labels don't overlap."""
    ax.annotate(f"{v:.3f}", (x, v), xytext=(0, 10 if i % 2 == 0 else 23), textcoords="offset points",
                ha="center", va="bottom", fontsize=9, color=color, fontweight="bold")


fig, ax = plt.subplots(figsize=(16, 6.8))
vals = []
bw = 0.8 / len(BASELINES)
for i, (key, (label, color)) in enumerate(BASELINES.items()):
    v = rows_for(*key).mase.mean()
    vals.append(v)
    x = (i - (len(BASELINES) - 1) / 2) * bw
    ax.plot(x, v, "s", color=color, markersize=12, label=label)
    value_label(x, v, i, color)
width = 0.15
for xi, model in enumerate(MODELS, start=1):
    for i, m in enumerate(METHODS):
        v = rows_for(model, m).mase.mean()
        vals.append(v)
        x = xi + (i - 2) * width
        ax.plot(x, v, "o", color=COLORS[m], markersize=13, label=LABELS[m] if xi == 1 else None)
        value_label(x, v, i, COLORS[m])
# zero-shot-only models (Timestral, Moirai): same symbol and colour as every other model's zero-shot
ZS_ONLY = ["Timestral", "Moirai"]
extra = [m for m in ZS_ONLY if not res[res.model == m].empty]
for xi, model in enumerate(extra, start=len(MODELS) + 1):
    r = res[res.model == model]
    me = "zero_shot" if (r.method == "zero_shot").any() else "zero_shot_standardized"
    v = r[r.method == me].mase.mean()
    vals.append(v)
    ax.plot(xi, v, "o", color=COLORS["zero_shot"], markersize=13)
    value_label(xi, v, 0, COLORS["zero_shot"])
groups = list(MODELS) + extra
ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2)
ax.axhspan(0.0, 1.0, color="#e6f4ea")
ax.axvline(0.5, color="#bbbbbb", linewidth=1)
ax.set_xticks(range(len(groups) + 1))
ax.set_xticklabels(["Baselines\n(no AI)"] + [f"{m}\n({N_DATASETS} datasets)" for m in MODELS]
                   + [f"{m}\n(zero-shot only)" for m in extra], fontsize=13)
ax.set_xlim(-0.5, len(groups) + 0.5)
ax.set_ylim(min(vals) - 0.012, max(vals) + 0.02)
ax.set_ylabel("Average MASE  (naive = 1, lower = better)")
ax.set_title(f"Average MASE over {N_DATASETS} datasets (green area = beats naive: repeat last day)", fontsize=14)
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=6, fontsize=10)
fig.text(0.01, 0.01, NOISE_NOTE, fontsize=9, style="italic", color="#555555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "all_overall_mase.png", dpi=200)
plt.close(fig)


# ---------- 2. Heatmap by asset class (rows = baselines, then model + method) ----------
rows = [k for k in BASELINES if k != ("Baseline", "naive")] + [(mo, me) for mo in MODELS for me in METHODS]
cols = CATEGORIES + ["ALL"]
table = np.full((len(rows), len(cols)), np.nan)
for i, (mo, me) in enumerate(rows):
    r = rows_for(mo, me)
    for j, cat in enumerate(CATEGORIES):
        s = r[r.category == cat].vs_naive_pct
        if len(s):
            table[i, j] = s.mean()
    table[i, -1] = r.vs_naive_pct.mean()
fig, ax = plt.subplots(figsize=(12, 0.42 * len(rows) + 2.6))
im = ax.imshow(table, cmap="RdYlGn_r", vmin=-40, vmax=40, aspect="auto")
for i in range(table.shape[0]):
    for j in range(table.shape[1]):
        if not np.isnan(table[i, j]):
            ax.text(j, i, f"{table[i, j]:+.1f}%", ha="center", va="center", fontsize=9,
                    fontweight="bold" if j == table.shape[1] - 1 else "normal")
ax.set_xticks(range(len(cols)))
ax.set_xticklabels([f"{c}\n({(manifest.category == c).sum()})" for c in CATEGORIES] + [f"ALL\n({N_DATASETS})"])
ax.xaxis.tick_top()
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f"Baseline: {BASELINES[k][0]}" if k in BASELINES else f"{k[0]}: {LABELS[k[1]]}" for k in rows])
nb = len(BASELINES) - 1
for k in range(len(MODELS)):
    ax.axhline(nb + k * len(METHODS) - 0.5, color="black", linewidth=2)
ax.axvline(len(CATEGORIES) - 0.5, color="black", linewidth=1)
cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("Error vs naive (%)  —  green = better than naive")
ax.set_title("Error compared to naive (repeat last day), by asset class (negative = beats naive)",
             fontsize=14, pad=12)
fig.text(0.01, 0.005, NOISE_NOTE, fontsize=9, style="italic", color="#555555")
fig.tight_layout(rect=(0, 0.015, 1, 1))
fig.savefig(FIG / "all_by_asset_class.png", dpi=200)
plt.close(fig)


# ---------- 3. Better / about the same / worse ----------
OUTCOME_COLORS = {"better": "#2e9e5b", "same": "#d9d9d9", "worse": "#d1495b"}


def outcome_shares(ratio):
    """ratio = new error / reference error, one value per dataset -> % better, same, worse."""
    ratio = np.asarray(ratio)
    return {"better": (ratio < 1 - TIE).mean() * 100, "same": (np.abs(ratio - 1) <= TIE).mean() * 100,
            "worse": (ratio > 1 + TIE).mean() * 100}


def stacked(ax, entries, title):
    """entries = list of (label, shares) or None for a spacer."""
    y, ticks, ticklabels = 0, [], []
    for e in entries:
        if e is None:
            y += 0.6
            continue
        label, shares = e
        left = 0
        for k in ("better", "same", "worse"):
            ax.barh(y, shares[k], left=left, color=OUTCOME_COLORS[k], edgecolor="white")
            if shares[k] >= 6:
                ax.text(left + shares[k] / 2, y, f"{shares[k]:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if k != "same" else "#333333")
            left += shares[k]
        ticks.append(y); ticklabels.append(label); y += 1
    ax.set_yticks(ticks); ax.set_yticklabels(ticklabels, fontsize=10); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel(f"% of the {N_DATASETS} datasets")
    ax.set_title(title, fontsize=13)


left_entries = [(BASELINES[k][0], outcome_shares(rows_for(*k).mase)) for k in BASELINES if k[0] == "ARIMA"] + [None]
right_entries = []
for mo in MODELS:
    r = complete(mo)
    zs = r[r.method == "zero_shot"].set_index("name").mase
    for m in METHODS:
        s = r[r.method == m].set_index("name").mase
        left_entries.append((f"{mo}: {LABELS[m]}", outcome_shares(s)))
        if m != "zero_shot":
            right_entries.append((f"{mo}: {LABELS[m]}", outcome_shares(s / zs.reindex(s.index))))
    left_entries.append(None)
    right_entries.append(None)

fig, axes = plt.subplots(1, 2, figsize=(16, 0.36 * len(left_entries) + 2.6))
stacked(axes[0], left_entries[:-1], "Compared with naive (repeat last day)")
stacked(axes[1], right_entries[:-1], "Fine-tuned compared with the same model's zero-shot")
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in OUTCOME_COLORS.values()],
           labels=[f"better (error more than {TIE:.0%} lower)", f"about the same (within ±{TIE:.0%})",
                   f"worse (error more than {TIE:.0%} higher)"],
           loc="lower center", bbox_to_anchor=(0.5, 0.022), ncol=3, frameon=False, fontsize=11)
fig.text(0.01, 0.005, NOISE_NOTE, fontsize=9, style="italic", color="#555555")
fig.tight_layout(rect=(0, 0.055, 1, 1))
fig.savefig(FIG / "all_win_rates.png", dpi=200)
plt.close(fig)


# ---------- 4. Training time ----------
fig, ax = plt.subplots(figsize=(14, 5.5))
x = np.arange(len(METHODS))
bar_w = 0.8 / len(MODELS)
palette = ["#6c7a89", "#f0a04b", "#3aa17e", "#d1495b", "#4f6bd8"]
for k, mo in enumerate(MODELS):
    log = pd.read_csv(OUT / FOLDERS[mo] / "run_log.csv")
    log = log[log.status == "ok"]
    vals = [log[log.method == m].seconds.mean() for m in METHODS]
    bs = ax.bar(x + (k - (len(MODELS) - 1) / 2) * bar_w, vals, bar_w, label=mo, color=palette[k])
    for b, v in zip(bs, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.0f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([LABELS[m] for m in METHODS])
ax.set_ylabel("Seconds per dataset (train + predict)")
ax.set_title("Average time per run on a MacBook Air  (Lag-Llama on CPU, others on the Mac GPU)", fontsize=13)
ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
ax.legend(frameon=False, ncol=len(MODELS), loc="upper center")
fig.tight_layout()
fig.savefig(FIG / "all_training_time.png", dpi=200)
plt.close(fig)

print("Saved charts to", FIG, "| models:", MODELS)
