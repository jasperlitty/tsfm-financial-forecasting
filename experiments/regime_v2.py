"""
REGIME DETECTION + MODEL SELECTOR, VERSION 2 (replaces regime_rl.py)

Idea: markets switch between modes ("regimes"). A forecaster that works in one mode may not work in
another. The selector looks at the current regime and picks which forecaster to trust, learning from
past rewards which choice works best in each regime.

What changed from version 1:
  - Standard Chartered's MASE (naive = repeat last day, per-horizon) for point forecasts
  - NEW: risk forecasts. The selector also picks the best RANGE forecaster per regime, scored with
    CRPS (as in the BForTProb paper), and we check calibration (does the 80% range hold 80%?) per regime
  - candidates now include Timestral, Moirai and ARIMA trained on the newest 5%; Tether excluded
  - fixed: v1's reward divided by each window's naive error, which blows up when that error is
    close to 0 (e.g. USD-pegged currencies), so a few windows dominated. Rewards are now scaled by the
    window's own past volatility (mean |return| of its 250-day history), which is known in advance
  - option to run on the 8 representative datasets first (REGIME_DATASETS=8), then all 72

1. REGIME of each test window, from its own 250-day history only (no peeking at the future):
     volatility ratio = std of last 20 days / std of all 250 days -> calm < 0.6, normal 0.6-1.0, volatile > 1.0
     trend t-stat of the last 20 days > 1.5 -> trending, otherwise flat         -> 6 states
2. LOSS per window: point = mean |error| over the 20 days; range = CRPS over the 20 days.
   REWARD = -loss / (window's past volatility).
3. SELECTORS (contextual bandit = the simplest reinforcement learning):
   a) cross-validated: datasets split into 5 folds; learn the best forecaster per state on 4 folds,
      apply it to the held-out fold (every dataset is scored only when held out)
   b) online epsilon-greedy: walks through each dataset window by window and only receives a window's
      reward 20 windows later, when those 20 days have actually happened (no look-ahead)
   Note: folds are by dataset, so other markets from the same dates can be in training (mild leakage).

Outputs: outputs/regime_v2/<subset>/*.csv, outputs/figures/regime_v2_*.png
Run:     python regime_v2.py          (REGIME_DATASETS=8 python regime_v2.py for the 8-dataset test)
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from probabilistic import LEVELS, OUT as PROB, Y_COLS, X_COLS, datasets

PROJECT = Path(__file__).resolve().parent.parent
PRED = PROJECT / "outputs" / "all_datasets"
SUBSET = "8" if os.environ.get("REGIME_DATASETS", "all") == "8" else "all"
OUT = PROJECT / "outputs" / "regime_v2" / SUBSET
FIG = PROJECT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
HORIZON, SEED = 20, 0
VOL_CUTS, TREND_CUT = (0.6, 1.0), 1.5
STATES = [f"{v}/{t}" for v in ("calm", "normal", "volatile") for t in ("flat", "trending")]

POINT = {"Predict 0%": None, "ARIMA": ("arima", "fit_newest5pct"), "Chronos": ("chronos", "zero_shot"),
         "TimesFM": ("timesfm", "zero_shot"), "Toto": ("toto", "zero_shot"), "Sundial": ("sundial", "zero_shot"),
         "Lag-Llama": ("lag-llama", "zero_shot"), "Timestral": ("timestral", "zero_shot"),
         "Moirai": ("moirai", "zero_shot_standardized")}
RANGE = {"Past spread": "past", "Recent vol": "recent", "ARIMA": ("arima", "fit_newest5pct"),
         "Chronos": ("chronos", "zero_shot"), "TimesFM": ("timesfm", "zero_shot"), "Toto": ("toto", "zero_shot"),
         "Sundial": ("sundial", "zero_shot"), "Lag-Llama": ("lag-llama", "zero_shot"),
         "Timestral": ("timestral", "zero_shot"), "Moirai": ("moirai", "zero_shot_standardized")}
FT_MODELS = ["Chronos", "TimesFM", "Toto", "Sundial", "Lag-Llama"]      # zero-shot vs full fine-tune 5%


def regime(h):
    last = h[:, -20:]
    ratio = last.std(1) / h.std(1)
    trend = np.abs(last.mean(1)) / (last.std(1) / np.sqrt(20) + 1e-12)
    vol = np.where(ratio < VOL_CUTS[0], "calm", np.where(ratio <= VOL_CUTS[1], "normal", "volatile"))
    return ratio, np.char.add(np.char.add(vol, "/"), np.where(trend > TREND_CUT, "trending", "flat"))


def read_q(folder, job, d, n):
    df = pd.read_csv(PROB / folder / job / d.category / f"{d['name']}.csv").sort_values(["window", "quantile"])
    return df[Y_COLS].to_numpy(float).reshape(n, len(LEVELS), HORIZON)


def crps_w(q, y):
    """CRPS per window: q (N, 9, H), y (N, H) -> (N,)"""
    u = y[:, None, :] - q
    tau = LEVELS[None, :, None]
    return 2 * np.maximum(tau * u, (tau - 1) * u).mean(axis=(1, 2))


def load():
    """One row per test window, plus per-dataset arrays for exact scoring."""
    rows, arrays = [], {}
    for _, d in (datasets().head(8) if SUBSET == "8" else datasets()).iterrows():
        test = pd.read_csv(PROJECT / d.test_csv)
        X, Y = test[X_COLS].to_numpy(float), test[Y_COLS].to_numpy(float)
        n = len(Y)
        ratio, state = regime(X)
        base = pd.DataFrame({"category": d.category, "name": d["name"], "window": np.arange(n),
                             "vol_ratio": ratio, "state": state, "scale": np.abs(X).mean(1)})
        pts, qs = {}, {}
        for f, src in POINT.items():
            pts[f] = np.zeros_like(Y) if src is None else \
                pd.read_csv(PRED / src[0] / src[1] / d.category / f"{d['name']}.csv")[Y_COLS].to_numpy(float)
            base[f"mae_{f}"] = np.abs(Y - pts[f]).mean(1)
        for f, src in RANGE.items():
            if src == "past":
                q = np.repeat(np.quantile(X, LEVELS, axis=1).T[:, :, None], HORIZON, axis=2)
            elif src == "recent":
                from scipy.stats import norm
                q = norm.ppf(LEVELS)[None, :, None] * X[:, -20:].std(1)[:, None, None] * np.ones((1, 1, HORIZON))
            else:
                q = read_q(*src, d, n)
            qs[f] = q
            base[f"crps_{f}"] = crps_w(q, Y)
            base[f"cover_{f}"] = ((Y >= q[:, 0]) & (Y <= q[:, -1])).mean(1)
        for m in FT_MODELS:
            folder = RANGE[m][0]
            qs[f"{m} (full 5%)"] = read_q(folder, "full_5pct", d, n)
            base[f"crps_{m} (full 5%)"] = crps_w(qs[f"{m} (full 5%)"], Y)
        arrays[d["name"]] = (X, Y, pts, qs)
        rows.append(base)
    return pd.concat(rows, ignore_index=True), arrays


# ---------- selectors ----------
def cv_selector(df, cols, folds=5):
    rng = np.random.default_rng(SEED)
    names = df["name"].unique()
    fold = df["name"].map(dict(zip(rng.permutation(names), np.arange(len(names)) % folds)))
    reward = -df[cols].div(df.scale, axis=0)
    choice = pd.Series(index=df.index, dtype=object)
    for k in range(folds):
        tr, te = fold != k, fold == k
        q = reward[tr].groupby(df.state[tr]).mean()
        overall = reward[tr].mean().idxmax()
        choice[te] = df.state[te].map(q.idxmax(axis=1)).fillna(overall)
    return choice


def online_agent(df, cols, eps=0.1):
    rng = np.random.default_rng(SEED)
    total = {s: np.zeros(len(cols)) for s in STATES}
    count = {s: np.zeros(len(cols)) for s in STATES}
    reward = (-df[cols].div(df.scale, axis=0)).to_numpy()
    choice = pd.Series(index=df.index, dtype=object)
    for name in rng.permutation(df["name"].unique()):
        idx = df.index[df["name"] == name]
        pending = []
        for t, i in enumerate(idx):
            while pending and pending[0][0] <= t:
                _, s, a, r = pending.pop(0)
                total[s][a] += r; count[s][a] += 1
            s = df.at[i, "state"]
            means = np.where(count[s] > 0, total[s] / np.maximum(count[s], 1), 0.0)
            a = rng.integers(len(cols)) if rng.random() < eps else int(np.argmax(means))
            choice[i] = cols[a]
            pending.append((t + HORIZON, s, a, reward[df.index.get_loc(i), a]))
        for _, s, a, r in pending:
            total[s][a] += r; count[s][a] += 1
    return choice


# ---------- exact per-dataset scoring of a per-window choice ----------
def sc_mase(X, Y, P):
    naive = np.abs(Y - X[:, -1][:, None]).mean(0)
    ok = naive > 0
    return float(np.mean(np.abs(Y - P).mean(0)[ok] / naive[ok]))


def score(df, arrays, choice, kind):
    """kind = 'point' -> SC MASE; 'range' -> scaled CRPS (past spread = 1) and 80% coverage."""
    out = []
    for name, (X, Y, pts, qs) in arrays.items():
        c = choice[df["name"] == name].to_numpy()
        if kind == "point":
            P = np.stack([pts[c[i].replace("mae_", "")][i] for i in range(len(Y))])
            out.append({"name": name, "mase": sc_mase(X, Y, P)})
        else:
            Q = np.stack([qs[c[i].replace("crps_", "")][i] for i in range(len(Y))])
            out.append({"name": name, "scaled_crps": crps_w(Q, Y).mean() / crps_w(qs["Past spread"], Y).mean(),
                        "coverage_80": float(((Y >= Q[:, 0]) & (Y <= Q[:, -1])).mean())})
    return pd.DataFrame(out).set_index("name")


def compare(df, arrays, cols, kind, label):
    metric = "mase" if kind == "point" else "scaled_crps"
    res = {}
    for col in cols:
        res[col.split("_", 1)[1]] = score(df, arrays, pd.Series(col, index=df.index), kind)
    res["Oracle (best each window, cheating)"] = score(df, arrays, df[cols].idxmin(axis=1), kind)
    cv = cv_selector(df, cols)
    res["Regime selector (cross-validated)"] = score(df, arrays, cv, kind)
    res["Regime agent (online, delayed reward)"] = score(df, arrays, online_agent(df, cols), kind)
    summary = pd.DataFrame({k: v.mean() for k, v in res.items()}).T
    best_single = summary.loc[[c.split("_", 1)[1] for c in cols], metric].idxmin()
    per = pd.DataFrame({k: v[metric] for k, v in res.items()})
    summary["better_than_best_single_on"] = [(per[k] < per[best_single]).sum() for k in summary.index]
    summary.sort_values(metric).to_csv(OUT / f"summary_{label}.csv")
    per.to_csv(OUT / f"per_dataset_{label}.csv")
    picks = pd.crosstab(df.state, cv.str.split("_", n=1).str[1]).reindex(STATES).fillna(0).astype(int)
    picks.to_csv(OUT / f"picks_{label}.csv")
    return summary.sort_values(metric), picks, best_single


if __name__ == "__main__":
    df, arrays = load()
    n_ds = df["name"].nunique()
    print(f"{n_ds} datasets, {len(df)} test windows")
    print("Windows per regime:\n" + df.state.value_counts().reindex(STATES).fillna(0).astype(int).to_string() + "\n")

    pcols = [f"mae_{f}" for f in POINT]
    rcols = [f"crps_{f}" for f in RANGE]
    s_point, picks_point, best_p = compare(df, arrays, pcols, "point", "point")
    print(f"POINT FORECASTS (SC MASE, lower = better; best single model = {best_p}):\n"
          + s_point.round(4).to_string() + "\n\nSelector's picks per regime:\n" + picks_point.to_string() + "\n")
    s_range, picks_range, best_r = compare(df, arrays, rcols, "range", "range")
    print(f"RANGE FORECASTS (scaled CRPS, past spread = 1, lower = better; best single = {best_r}):\n"
          + s_range.round(4).to_string() + "\n\nSelector's picks per regime:\n" + picks_range.to_string() + "\n")

    # calibration by regime: share of actual returns inside each model's 80% range
    cover = df.groupby("state")[[f"cover_{f}" for f in RANGE]].mean().reindex(STATES) * 100
    cover.columns = list(RANGE)
    cover.to_csv(OUT / "coverage_by_regime.csv")
    print("80% range coverage by regime (target 80%):\n" + cover.round(0).to_string() + "\n")

    # fine-tune or not, per regime (range forecasts)
    ft_rows = []
    for m in FT_MODELS:
        cols = [f"crps_{m}", f"crps_{m} (full 5%)"]
        s, _, _ = compare(df, arrays, cols, "range", f"finetune_{m}")
        ft_rows.append({"model": m, "zero-shot": s.loc[m, "scaled_crps"],
                        "full fine-tune 5%": s.loc[f"{m} (full 5%)", "scaled_crps"],
                        "selector: per regime": s.loc["Regime selector (cross-validated)", "scaled_crps"]})
    ft = pd.DataFrame(ft_rows).set_index("model")
    ft.to_csv(OUT / "finetune_or_not.csv")
    print("FINE-TUNE OR NOT, chosen per regime (scaled CRPS):\n" + ft.round(4).to_string())

    # ---------- charts ----------
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    tag = "" if SUBSET == "all" else "_8datasets"

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, s, metric, title, ref in [(axes[0], s_point, "mase", "Point forecasts (MASE, naive = 1)", None),
                                      (axes[1], s_range, "scaled_crps", "Risk forecasts (scaled CRPS, past spread = 1)", 1.0)]:
        s = s[~s.index.str.startswith("Oracle")]
        colors = ["#2e9e5b" if i.startswith("Regime") else "#6c7a89" for i in s.index]
        ax.barh(s.index, s[metric], color=colors)
        for y, v in enumerate(s[metric]):
            ax.text(v, y, f" {v:.4f}", va="center", fontsize=9)
        lo, hi = s[metric].min(), s[metric].max()
        ax.set_xlim(lo - (hi - lo) * 0.15, hi + (hi - lo) * 0.25)
        if ref:
            ax.axvline(ref, color="black", ls="--", lw=1)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=12)
    fig.suptitle(f"Regime-aware selector (green) vs always using one forecaster ({n_ds} datasets, lower = better)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / f"regime_v2_selector{tag}.png", dpi=200)
    plt.close(fig)

    show = ["Past spread", "ARIMA", "Chronos", "TimesFM", "Toto", "Sundial", "Lag-Llama", "Timestral", "Moirai"]
    c = cover[show]
    fig, ax = plt.subplots(figsize=(13, 5))
    im = ax.imshow(c.to_numpy() - 80, cmap="RdBu_r", vmin=-30, vmax=30, aspect="auto")
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            ax.text(j, i, f"{c.iat[i, j]:.0f}%", ha="center", va="center", fontsize=10)
    counts = df.state.value_counts()
    ax.set_yticks(range(len(STATES))); ax.set_yticklabels([f"{s} ({counts.get(s, 0)} windows)" for s in STATES])
    ax.set_xticks(range(len(show))); ax.set_xticklabels(show)
    fig.colorbar(im, ax=ax, fraction=0.03).set_label("coverage - 80% (red = range too wide, blue = too narrow)")
    ax.set_title("Calibration by regime: share of actual returns inside each model's 80% range (target 80%)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / f"regime_v2_calibration{tag}.png", dpi=200)
    plt.close(fig)
    print("\nSaved:", OUT, "and", FIG / f"regime_v2_*{tag}.png")
