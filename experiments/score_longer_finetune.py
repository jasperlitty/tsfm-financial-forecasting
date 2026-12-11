"""
SCORE THE LONGER FINE-TUNING EXPERIMENT (Standard Chartered's MASE: naive = repeat last day = 1)

Reads outputs/longer_finetune/<model>/split_<s>/<job>/<category>/<name>.csv, scores each against its
walk-forward test windows, and writes:
  outputs/longer_finetune/results.csv            one row per model / split / job / dataset
  outputs/figures/longer_finetune_mase.png        average MASE per model and job (if matplotlib is available)
Prints, for each fine-tuned job, how often it is better / same (within 1%) / worse than that model's zero-shot.

Run:  python score_longer_finetune.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from longer_finetune import OUT, SPLITS, X_COLS, Y_COLS, datasets, test_slice


def calculate_mase_from_point_forecast(X, Y_true, Y_pred):
    """Standard Chartered's MASE (same as score_all_datasets.py)."""
    naive_mae = np.mean(np.abs(Y_true - X[:, -1][:, None]), axis=0)
    model_mae = np.mean(np.abs(Y_true - Y_pred), axis=0)
    valid = naive_mae > 0
    return float(np.mean(model_mae[valid] / naive_mae[valid]))

PROJECT = Path(__file__).resolve().parent.parent
MODELS = {"chronos": "Chronos", "timesfm": "TimesFM", "toto": "Toto", "sundial": "Sundial",
          "timestral": "Timestral", "arima": "ARIMA"}
TIE = 0.01

rows = []
for split in SPLITS:
    for _, d in datasets().iterrows():
        test = test_slice(d, split)
        X, Y = test[X_COLS].to_numpy(float), test[Y_COLS].to_numpy(float)
        preds = {("Baseline", "zero"): np.zeros_like(Y)}
        for folder, model in MODELS.items():
            base = OUT / folder / f"split_{split}"
            for job_dir in sorted(base.glob("*/")) if base.exists() else []:
                f = job_dir / d.category / f"{d['name']}.csv"
                if f.exists():
                    preds[(model, job_dir.name)] = pd.read_csv(f)[Y_COLS].to_numpy(float)
        for (model, job), p in preds.items():
            rows.append({"split": split, "category": d.category, "name": d["name"], "model": model, "job": job,
                         "windows": len(Y), "mase": calculate_mase_from_point_forecast(X, Y, p),
                         "mase_vs_zero": np.abs(Y - p).mean() / np.abs(Y).mean()})

res = pd.DataFrame(rows)
res.to_csv(OUT / "results.csv", index=False)
summary = res.groupby(["split", "model", "job"]).agg(datasets=("name", "nunique"), mase=("mase", "mean"),
                                                     mase_vs_zero=("mase_vs_zero", "mean"))
print("Average MASE (Standard Chartered definition; naive = repeat last day = 1):\n")
print(summary.to_string(float_format="%.4f"))

print("\nFine-tuned vs the same model's zero-shot (better / same within 1% / worse, % of datasets):")
for (split, model), g in res[~res.model.isin(["Baseline", "ARIMA"])].groupby(["split", "model"]):
    zs = g[g.job.str.startswith("zero_shot")].set_index("name").mase
    for job, h in g[~g.job.str.startswith("zero_shot")].groupby("job"):
        r = h.set_index("name").mase / zs.reindex(h["name"]).to_numpy()
        print(f"  split {split}  {model:9s} {job:24s} better {np.mean(r < 1 - TIE):4.0%}  "
              f"same {np.mean(np.abs(r - 1) <= TIE):4.0%}  worse {np.mean(r > 1 + TIE):4.0%}")

try:
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("\n(matplotlib not installed here: skipping the chart)")

order = ["zero_shot", "lora_400", "full_400", "lora_1000", "full_1000"]
labels = {"zero_shot": "Zero-shot", "lora_400": "LoRA, 400 steps", "full_400": "Full, 400 steps",
          "lora_1000": "LoRA, 1,000 steps", "full_1000": "Full, 1,000 steps"}
colors = {"zero_shot": "#9aa5b1", "lora_400": "#8fb4f5", "full_400": "#c39bd3", "lora_1000": "#2f6fdf",
          "full_1000": "#8e44ad"}
for split in SPLITS:
    s = res[res.split == split]
    models = [m for m in MODELS.values() if m in set(s.model) and m != "ARIMA"]
    fig, ax = plt.subplots(figsize=(13, 5.8))
    ticks, used = [], set()
    for xi, model in enumerate(models):
        m = s[s.model == model]
        counts = m.groupby("name").job.nunique()
        names = counts[counts == len(order)].index           # only datasets where every job has finished
        m = m[m.name.isin(names)]
        for k, job in enumerate(order):
            v = m[m.job == job].mase.mean()
            x = xi + (k - 2) * 0.16
            ax.bar(x, v, 0.15, color=colors[job], label=None if job in used else labels[job])
            used.add(job)
            ax.text(x, v + 0.003, f"{v:.3f}", ha="center", fontsize=9)
        ticks.append(f"{model}\n({len(names)} datasets finished)")
    base = s[(s.model == "Baseline")].mase.mean()
    ax.axhline(base, color="#555555", ls=":", lw=1.5, label=f"Predict 0% = {base:.3f} (ARIMA about the same)")
    ax.set_ylim(0.6, s[s.model != "Baseline"].mase.max() + 0.04)
    ax.set_xticks(range(len(models))); ax.set_xticklabels(ticks, fontsize=12)
    ax.set_ylabel("Average MASE (naive = repeat last day = 1, lower = better)")
    ax.set_title(f"Longer fine-tuning: train on oldest {split:.0%} of each dataset, "
                 f"test walk-forward over the rest", fontsize=13)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PROJECT / "outputs" / "figures" / f"longer_finetune_mase_split{split}.png", dpi=200)
    plt.close(fig)
print("\nSaved:", OUT / "results.csv")
