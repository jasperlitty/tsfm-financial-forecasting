"""
SCORE THE PROBABILISTIC FORECASTS: CRPS, 80% range coverage and range width

CRPS (continuous ranked probability score) checks the WHOLE forecast range, not just one number:
it rewards ranges that are narrow AND contain what actually happened. Lower = better.
Computed from the 9 quantiles (10%-90%) as 2 x the average quantile (pinball) loss, the usual approximation.

Reference = "past spread": for each window, the 9 quantiles of its own last 250 daily returns,
used for all 20 days. This is the probabilistic version of "predict 0%": no model, just "the future
will look like the past year". Scaled CRPS = model CRPS / past-spread CRPS (below 1 = better than it).
Also a second simple baseline, "recent volatility": normal distribution, mean 0, std of the last 20 days.

Following BForTProb (Chattoraj et al., AISTATS 2027 submission): quantile grid 0.1-0.9, CRPS per horizon then
averaged over the 20 horizons, and QSS = 1 - QL(0.1) / QL_ref(0.1), where the reference 0.1-quantile is the
empirical 10% quantile of the window's own 250 days (QSS > 0 = better than that reference at the downside tail).

Also per model:
  coverage_80  share of actual returns inside the model's 10%-90% range (should be about 80%)
  width_ratio  width of that range / width of the past-spread range (1 = same width)
  mase         point forecast (the 50% quantile) with Standard Chartered's MASE

Reads   outputs/probabilistic/<model>/<job>/<category>/<name>.csv
Writes  outputs/probabilistic/results.csv, outputs/figures/crps_*.png
Run:    python score_probabilistic.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from probabilistic import LEVELS, OUT, X_COLS, Y_COLS, datasets

PROJECT = Path(__file__).resolve().parent.parent
FIG = PROJECT / "outputs" / "figures"
MODELS = {"chronos": "Chronos", "timesfm": "TimesFM", "toto": "Toto", "sundial": "Sundial",
          "lag-llama": "Lag-Llama", "timestral": "Timestral", "moirai": "Moirai", "arima": "ARIMA",
          "timestral_cov": "Timestral+covariates"}
JOB_LABELS = {"zero_shot": "Zero-shot", "zero_shot_standardized": "Zero-shot", "full_5pct": "Full fine-tune (5%)",
              "fit_newest5pct": "Fitted on newest 5%"}


def load_quantiles(path, n):
    df = pd.read_csv(path).sort_values(["window", "quantile"])
    return df[Y_COLS].to_numpy(float).reshape(n, len(LEVELS), 20)


def crps(q, y):
    """q (N, 9, H), y (N, H) -> CRPS averaged over windows and days."""
    diff = y[:, None, :] - q
    tau = LEVELS[None, :, None]
    pinball = np.maximum(tau * diff, (tau - 1) * diff)
    return float(2 * pinball.mean())


def mase(X, Y, p):
    naive = np.mean(np.abs(Y - X[:, -1][:, None]), axis=0)
    model = np.mean(np.abs(Y - p), axis=0)
    ok = naive > 0
    return float(np.mean(model[ok] / naive[ok]))


def ql10(q10, y):
    """Quantile loss at tau = 0.1, averaged over windows and days."""
    u = y - q10
    return float(np.maximum(0.1 * u, -0.9 * u).mean())


def summary_stats(q, X, Y, ref_crps, ref_width):
    lo, hi = q[:, 0], q[:, -1]
    ref10 = np.quantile(X, 0.1, axis=1)[:, None] * np.ones((1, 20))       # paper's QSS reference
    return {"crps": crps(q, Y), "scaled_crps": crps(q, Y) / ref_crps,
            "qss": 1 - ql10(lo, Y) / ql10(ref10, Y),
            "coverage_80": float(np.mean((Y >= lo) & (Y <= hi))),
            "width_ratio": float(np.mean(hi - lo) / ref_width), "mase": mase(X, Y, q[:, 4])}


rows = []
for _, d in datasets().iterrows():
    test = pd.read_csv(PROJECT / d.test_csv)
    X, Y = test[X_COLS].to_numpy(float), test[Y_COLS].to_numpy(float)
    n = len(Y)
    past = np.repeat(np.quantile(X, LEVELS, axis=1).T[:, :, None], 20, axis=2)          # (N, 9, 20)
    ref_crps, ref_width = crps(past, Y), float(np.mean(past[:, -1] - past[:, 0]))
    info = {"category": d.category, "name": d["name"], "windows": n}
    rows.append({**info, "model": "Baseline", "job": "past_spread", **summary_stats(past, X, Y, ref_crps, ref_width)})
    sd = X[:, -20:].std(axis=1)
    recent = norm.ppf(LEVELS)[None, :, None] * sd[:, None, None] * np.ones((1, 1, 20))
    rows.append({**info, "model": "Baseline", "job": "recent_vol", **summary_stats(recent, X, Y, ref_crps, ref_width)})
    for folder, model in MODELS.items():
        base = OUT / folder
        for job_dir in sorted(base.glob("*/")) if base.exists() else []:
            f = job_dir / d.category / f"{d['name']}.csv"
            if f.exists():
                q = load_quantiles(f, n)
                rows.append({**info, "model": model, "job": job_dir.name,
                             **summary_stats(q, X, Y, ref_crps, ref_width)})

res = pd.DataFrame(rows)
res.to_csv(OUT / "results.csv", index=False)
summary = res.groupby(["model", "job"]).agg(datasets=("name", "nunique"), scaled_crps=("scaled_crps", "mean"),
                                            qss=("qss", "mean"), coverage_80=("coverage_80", "mean"), width_ratio=("width_ratio", "mean"),
                                            mase=("mase", "mean"))
print("Averages over datasets (scaled CRPS: past spread = 1, lower = better; coverage target 80%):\n")
print(summary.to_string(float_format="%.3f"))

print("\nFull fine-tune 5% vs zero-shot, same datasets (better / same within 1% / worse on scaled CRPS):")
for model, g in res[res.job.isin(["zero_shot", "full_5pct"])].groupby("model"):
    p = g.pivot_table(index="name", columns="job", values="scaled_crps").dropna()
    if "full_5pct" in p and len(p):
        r = p.full_5pct / p.zero_shot
        print(f"  {model:10s} {len(p):2d} datasets: better {np.mean(r < 0.99):4.0%}  same {np.mean(abs(r - 1) <= 0.01):4.0%}"
              f"  worse {np.mean(r > 1.01):4.0%}   (zero-shot {p.zero_shot.mean():.3f} -> full {p.full_5pct.mean():.3f})")

# ---------------- charts ----------------
try:
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("\n(matplotlib not installed here: skipping the charts)")

plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
ZS, FT = "#9aa5b1", "#c39bd3"            # same colours as the MASE charts (zero-shot grey, full 5% purple)
order = [m for m in ["Chronos", "TimesFM", "Toto", "Sundial", "Lag-Llama", "Timestral", "Moirai"] if m in set(res.model)]


def model_values(model, col):
    g = res[res.model == model]
    zs = g[g.job.str.startswith("zero_shot")].set_index("name")[col]
    ft = g[g.job == "full_5pct"].set_index("name")[col]
    return zs, ft


for col, fname, ylabel, title, ref, ref_label in [
    ("scaled_crps", "crps_by_model.png", "Scaled CRPS (past spread = 1, lower = better)",
     "Risk forecast quality (CRPS): zero-shot vs full fine-tune 5%", 1.0, "Past spread (no model) = 1"),
    ("coverage_80", "crps_coverage.png", "Share of actual returns inside the 80% range",
     "Are the forecast ranges the right size? (target: 80% of actual returns inside)", 0.8, "Target = 80%")]:
    fig, ax = plt.subplots(figsize=(14, 6))
    vals = []
    for i, model in enumerate(order):
        zs, ft = model_values(model, col)
        for k, (s, color, label) in enumerate([(zs, ZS, "Zero-shot"), (ft, FT, "Full fine-tune (5%)")]):
            if s.empty:
                continue
            v = s.mean()
            vals.append(v)
            x = i + (k - 0.5) * 0.36
            ax.bar(x, v, 0.34, color=color, label=label if i == 0 else None)
            ax.text(x, v, f"{v:.3f}" if col == "scaled_crps" else f"{v:.0%}", ha="center", va="bottom", fontsize=10)
    xa = len(order)
    for k, (job, color, label) in enumerate([("fit_newest5pct", "#d35400", "ARIMA (newest 5%)")]):
        s = res[(res.model == "ARIMA") & (res.job == job)][col]
        if len(s):
            vals.append(s.mean())
            ax.bar(xa, s.mean(), 0.34, color=color, label=label)
            ax.text(xa, s.mean(), f"{s.mean():.3f}" if col == "scaled_crps" else f"{s.mean():.0%}",
                    ha="center", va="bottom", fontsize=10)
    rv = res[(res.model == "Baseline") & (res.job == "recent_vol")][col].mean()
    ax.axhline(ref, color="black", ls="--", lw=1.2, label=ref_label)
    ax.axhline(rv, color="#2e9e5b", ls=":", lw=1.5, label=f"Recent volatility (normal, last 20 days) = "
                                                         + (f"{rv:.3f}" if col == "scaled_crps" else f"{rv:.0%}"))
    n_ds = res[res.model.isin(order)].groupby("model").name.nunique()
    ax.set_xticks(range(len(order) + 1))
    ax.set_xticklabels([f"{m}\n({n_ds.get(m, 0)} datasets)" for m in order] + ["ARIMA"], fontsize=11)
    lo, hi = min(vals + [ref, rv]), max(vals + [ref, rv])
    ax.set_ylim(lo - (hi - lo) * 0.6 - 0.01, hi + (hi - lo) * 0.25 + 0.01)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=13)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=200)
    plt.close(fig)
print("\nSaved:", OUT / "results.csv", "and", FIG / "crps_by_model.png", FIG / "crps_coverage.png")
