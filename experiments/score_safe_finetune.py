"""
OUTDATED: scores.csv uses the old MASE (scaled by each window's day-to-day movement, naive ~0.6);
predictions were not saved, so it can't be re-scored with the naive = 1 MASE without re-running. Charts go to outputs/figures/outdated/.
Current pipeline: score_all_datasets.py + make_all_datasets_charts.py.


SCORE THE SAFE FINE-TUNING EXPERIMENT (run after the safe fine-tuning runs finish)

For each model and dataset, from outputs/safe_finetune/<model>/scores.csv:
  - zero-shot          : test MASE with no training
  - best fixed setting : the single candidate with the best average TEST MASE across all datasets
                         (what you'd get if you guessed one setting for everything, in hindsight)
  - safe method        : on each dataset, the candidate with the lowest VALIDATION MASE
                         (zero-shot included), reported on the TEST set
  - naive              : "no change" guess

Writes  outputs/safe_finetune/summary.csv  and charts in outputs/figures/outdated/:
  safe_overall.png   average test MASE: naive vs zero-shot vs safe method, per model
  safe_vs_zero.png   per dataset: safe method better / same / worse than zero-shot
  safe_choices.png   what the safe method picked (zero-shot, LoRA or full)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs" / "safe_finetune"
FIG = PROJECT / "outputs" / "figures" / "outdated"
NAMES = {"lag-llama": "Lag-Llama", "chronos": "Chronos", "timesfm": "TimesFM", "toto": "Toto", "sundial": "Sundial"}
TIE = 0.001   # differences smaller than 0.1% of MASE count as "same"

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

frames = [pd.read_csv(f) for f in sorted(OUT.glob("*/scores.csv"))]
scores = pd.concat(frames, ignore_index=True)
scores["model"] = scores.model.map(NAMES)

rows, per_dataset = [], []
for model, s in scores.groupby("model"):
    n_cand = s.candidate.nunique()
    complete = s.groupby("name").candidate.nunique()
    s = s[s.name.isin(complete[complete == n_cand].index)]          # only datasets with every candidate done
    zs = s[s.candidate == "zero_shot"].set_index("name")
    picked = s.loc[s.groupby("name").val_mase.idxmin()].set_index("name")   # lowest validation MASE
    best_fixed = s.groupby("candidate").test_mase.mean().drop("zero_shot").idxmin()
    fixed = s[s.candidate == best_fixed].set_index("name")
    diff = (picked.test_mase - zs.test_mase) / zs.test_mase
    rows.append({
        "model": model, "datasets": len(zs),
        "naive": zs.test_naive_mase.mean(),
        "zero_shot": zs.test_mase.mean(),
        "safe_method": picked.test_mase.mean(),
        "best_fixed_setting": fixed.test_mase.mean(), "best_fixed_name": best_fixed,
        "safe_better_than_zero_shot_pct": (diff < -TIE).mean() * 100,
        "safe_same_as_zero_shot_pct": (diff.abs() <= TIE).mean() * 100,
        "safe_worse_than_zero_shot_pct": (diff > TIE).mean() * 100,
        "safe_beats_naive_pct": (picked.test_mase < picked.test_naive_mase).mean() * 100,
        "zero_shot_beats_naive_pct": (zs.test_mase < zs.test_naive_mase).mean() * 100,
        "picked_zero_shot_pct": (picked.method == "zero_shot").mean() * 100,
        "picked_lora_pct": (picked.method == "lora").mean() * 100,
        "picked_full_pct": (picked.method == "full").mean() * 100,
    })
    per_dataset.append(picked.reset_index()[["model", "category", "name", "candidate", "val_mase", "test_mase"]]
                       .assign(zero_shot_test_mase=zs.test_mase.values))

summary = pd.DataFrame(rows)
summary.to_csv(OUT / "summary.csv", index=False)
pd.concat(per_dataset).to_csv(OUT / "picked_per_dataset.csv", index=False)
print(summary.round(3).T.to_string())

models = list(summary.model)
x = np.arange(len(models))

# ---------- 1. Average test MASE ----------
fig, ax = plt.subplots(figsize=(4 + 2.5 * len(models), 5.5))
bars = [("naive", "Naive (no change)", "#444444"), ("zero_shot", "Zero-shot", "#9aa5b1"),
        ("best_fixed_setting", "Best single fine-tune setting*", "#c39bd3"), ("safe_method", "Safe fine-tuning", "#2e9e5b")]
w = 0.2
for k, (col, label, color) in enumerate(bars):
    vals = summary[col].values
    b = ax.bar(x + (k - 1.5) * w, vals, w, label=label, color=color)
    for bb, v in zip(b, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", fontsize=9)
lo = summary[[c for c, _, _ in bars]].values.min()
hi = summary[[c for c, _, _ in bars]].values.max()
ax.set_ylim(lo - 0.02, hi + 0.02)
ax.set_xticks(x); ax.set_xticklabels([f"{m}\n({d} datasets)" for m, d in zip(models, summary.datasets)])
ax.set_ylabel("Average test MASE (lower = better)")
ax.set_title("Safe fine-tuning vs zero-shot vs naive", fontsize=14)
ax.legend(frameon=False, ncol=2, loc="upper left")
fig.text(0.01, 0.01, "*chosen with hindsight on the test set, for reference only", fontsize=9, style="italic")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "safe_overall.png", dpi=200)
plt.close(fig)

# ---------- 2. Better / same / worse than zero-shot ----------
fig, ax = plt.subplots(figsize=(10, 1.2 + 0.8 * len(models)))
left = np.zeros(len(models))
for col, label, color in [("safe_better_than_zero_shot_pct", "Better than zero-shot", "#2e9e5b"),
                          ("safe_same_as_zero_shot_pct", "Same (within 0.1%)", "#cfd6dd"),
                          ("safe_worse_than_zero_shot_pct", "Worse than zero-shot", "#d1495b")]:
    v = summary[col].values
    ax.barh(x, v, left=left, color=color, label=label)
    for i, (l, vv) in enumerate(zip(left, v)):
        if vv >= 6:
            ax.text(l + vv / 2, i, f"{vv:.0f}%", ha="center", va="center", fontsize=10)
    left += v
ax.set_yticks(x); ax.set_yticklabels(models); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("% of datasets")
ax.set_title("Safe fine-tuning compared with zero-shot, per dataset (test set)", fontsize=13)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.45 - 0.05 * (3 - len(models))))
fig.tight_layout()
fig.savefig(FIG / "safe_vs_zero.png", dpi=200)
plt.close(fig)

# ---------- 3. What the validation set picked ----------
fig, ax = plt.subplots(figsize=(10, 1.2 + 0.8 * len(models)))
left = np.zeros(len(models))
for col, label, color in [("picked_zero_shot_pct", "Kept zero-shot", "#9aa5b1"),
                          ("picked_lora_pct", "Picked LoRA", "#2f6fdf"),
                          ("picked_full_pct", "Picked full fine-tune", "#8e44ad")]:
    v = summary[col].values
    ax.barh(x, v, left=left, color=color, label=label)
    for i, (l, vv) in enumerate(zip(left, v)):
        if vv >= 6:
            ax.text(l + vv / 2, i, f"{vv:.0f}%", ha="center", va="center", fontsize=10, color="white")
    left += v
ax.set_yticks(x); ax.set_yticklabels(models); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("% of datasets")
ax.set_title("What the validation check chose", fontsize=13)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.45 - 0.05 * (3 - len(models))))
fig.tight_layout()
fig.savefig(FIG / "safe_choices.png", dpi=200)
plt.close(fig)

print("Saved:", OUT / "summary.csv", "and charts safe_*.png")
