"""
OUTDATED: replaced by regime_v2.py (old MASE, no risk forecasts). Kept for reference; outputs moved to outputs/figures/outdated/.

REGIME DETECTION + REINFORCEMENT LEARNING (contextual bandit) MODEL SELECTOR

Idea: markets switch between modes ("regimes"), and a forecaster that works in one mode may not work
in another. An RL agent looks at the current regime and picks which forecaster to trust, and learns
from the reward (how much that forecaster beat naive) which choice works best in each regime.

Uses the predictions already saved for the 73 datasets (no new model runs).

1. REGIME of each test window, from its own 250-day history only (no peeking at the future):
     volatility ratio = std of last 20 days / std of all 250 days
         calm      < 0.6     (last month quieter than usual)
         normal    0.6 - 1.0
         volatile  > 1.0     (last month wilder than usual)
     trend = |mean of last 20 days| / (std of last 20 days / sqrt(20))   (a t-statistic)
         trending if > 1.5, otherwise flat
   -> 6 states (calm/normal/volatile x flat/trending)

2. REWARD of a forecaster on a window = 1 - its MAE / naive's MAE on that window's 20 days
   (positive = beat naive on that window).

3. AGENT = contextual bandit (the simplest kind of reinforcement learning: one decision per step,
   reward observed afterwards). Two versions:
   a) Cross-validated selector: datasets split into 5 folds; on 4 folds the agent learns the average
      reward of each forecaster in each state; on the held-out fold it picks the best-known forecaster
      for each window's state. Every dataset is scored only when it was held out.
   b) Online epsilon-greedy agent: walks through the datasets one window at a time, picks a forecaster
      (10% of the time a random one, to keep exploring), and only receives the reward 20 windows later,
      when those 20 days have actually happened (no look-ahead). Shows how it learns over time.

Two decision problems:
   "pick a forecaster"  : naive, ARIMA, and the 5 AI models (zero-shot)
   "fine-tune or not"   : for each AI model, zero-shot vs full fine-tune (5%)  -> the bank's
                          "never worse than zero-shot" question

Outputs: outputs/regime_rl/*.csv, outputs/figures/regime_*.png

Run:  python regime_rl.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
PRED = PROJECT / "outputs" / "all_datasets"
OUT = PROJECT / "outputs" / "regime_rl"
FIG = PROJECT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
X_COLS = [f"X_{i}" for i in range(250)]
Y_COLS = [f"Y_{i}" for i in range(20)]
HORIZON = 20                     # a window's reward is only known 20 days after it starts
SEED = 0

FORECASTERS = {                  # name -> (folder, method); None = naive (predict 0%)
    "Naive": None,
    "ARIMA": ("arima", "fit_10pct"),
    "Chronos": ("chronos", "zero_shot"),
    "Toto": ("toto", "zero_shot"),
    "Sundial": ("sundial", "zero_shot"),
    "TimesFM": ("timesfm", "zero_shot"),
    "Lag-Llama": ("lag-llama", "zero_shot"),
}
FINETUNE_PAIRS = {m: {"zero-shot": (f, "zero_shot"), "fine-tuned": (f, "full_5pct")}
                  for m, f in [("Chronos", "chronos"), ("Toto", "toto"), ("Sundial", "sundial"),
                               ("TimesFM", "timesfm"), ("Lag-Llama", "lag-llama")]}
VOL_CUTS, TREND_CUT = (0.6, 1.0), 1.5
STATES = [f"{v}/{t}" for v in ("calm", "normal", "volatile") for t in ("flat", "trending")]


# ---------- load every test window: regime features + each forecaster's error ----------
def regime(history):
    last = history[:, -20:]
    ratio = last.std(1) / history.std(1)
    trend = np.abs(last.mean(1)) / (last.std(1) / np.sqrt(20) + 1e-12)
    vol = np.where(ratio < VOL_CUTS[0], "calm", np.where(ratio <= VOL_CUTS[1], "normal", "volatile"))
    return ratio, trend, np.char.add(np.char.add(vol, "/"), np.where(trend > TREND_CUT, "trending", "flat"))


def load(forecasters):
    manifest = pd.read_csv(PRED / "manifest.csv")
    rows = []
    for _, d in manifest.iterrows():
        test = pd.read_csv(PROJECT / d.test_csv)
        hist, actual = test[X_COLS].to_numpy(), test[Y_COLS].to_numpy()
        ratio, trend, state = regime(hist)
        naive_mae = np.abs(actual).mean(1)
        base = pd.DataFrame({"category": d.category, "name": d["name"], "window": np.arange(len(test)),
                             "vol_ratio": ratio, "trend": trend, "state": state, "naive_mae": naive_mae})
        for f, src in forecasters.items():
            pred = 0 if src is None else pd.read_csv(PRED / src[0] / src[1] / d.category / f"{d['name']}.csv")[Y_COLS].to_numpy()
            base[f"mae_{f}"] = np.abs(actual - pred).mean(1)
        rows.append(base)
    df = pd.concat(rows, ignore_index=True)
    for f in forecasters:
        df[f"reward_{f}"] = 1 - df[f"mae_{f}"] / df.naive_mae
    return df


def dataset_mase(df, choice):
    """MASE per dataset (naive = 1) when each window uses the forecaster in `choice` (a Series)."""
    mae = np.empty(len(df))
    for f in choice.unique():
        rows = (choice == f).to_numpy()
        mae[rows] = df.loc[rows, f"mae_{f}"].to_numpy()
    t = pd.DataFrame({"name": df["name"], "mae": mae, "naive": df.naive_mae})
    g = t.groupby("name")[["mae", "naive"]].sum()
    return (g.mae / g.naive)


# ---------- agent (a): cross-validated regime selector ----------
def cv_selector(df, names, folds=5):
    rng = np.random.default_rng(SEED)
    datasets = df["name"].unique()
    fold_of = dict(zip(rng.permutation(datasets), np.arange(len(datasets)) % folds))
    fold = df["name"].map(fold_of)
    choice = pd.Series(index=df.index, dtype=object)
    for k in range(folds):
        train, test = df[fold != k], df[fold == k]
        q = train.groupby("state")[[f"reward_{n}" for n in names]].mean()
        overall = train[[f"reward_{n}" for n in names]].mean().idxmax()[7:]
        best = q.idxmax(axis=1).str[7:]
        choice[test.index] = test["state"].map(best).fillna(overall)
    return choice


# ---------- agent (b): online epsilon-greedy with delayed rewards ----------
def online_agent(df, names, eps=0.1):
    rng = np.random.default_rng(SEED)
    order = rng.permutation(df["name"].unique())
    total = {s: np.zeros(len(names)) for s in STATES}
    count = {s: np.zeros(len(names)) for s in STATES}
    choice = pd.Series(index=df.index, dtype=object)
    for name in order:
        part = df[df["name"] == name].sort_values("window")
        pending = []                                   # (time reward becomes known, state, action, reward)
        for t, (idx, row) in enumerate(part.iterrows()):
            while pending and pending[0][0] <= t:      # rewards whose 20 days are now over
                _, s, a, r = pending.pop(0)
                total[s][a] += r; count[s][a] += 1
            s = row.state
            means = np.where(count[s] > 0, total[s] / np.maximum(count[s], 1), 0.0)
            a = rng.integers(len(names)) if rng.random() < eps else int(np.argmax(means))
            choice[idx] = names[a]
            pending.append((t + HORIZON, s, a, row[f"reward_{names[a]}"]))
        for _, s, a, r in pending:                     # dataset finished: its last rewards arrive
            total[s][a] += r; count[s][a] += 1
    return choice, order


def evaluate(df, names, label):
    res = {n: dataset_mase(df, pd.Series(n, index=df.index)) for n in names}
    best_window = pd.Series(df[[f"mae_{n}" for n in names]].idxmin(axis=1).str[4:], index=df.index)
    res["Oracle (best per window, cheating)"] = dataset_mase(df, best_window)
    cv = cv_selector(df, names)
    res["RL selector (cross-validated)"] = dataset_mase(df, cv)
    online, order = online_agent(df, names)
    res["RL agent (online, delayed reward)"] = dataset_mase(df, online)
    table = pd.DataFrame({k: v for k, v in res.items()})
    summary = pd.DataFrame({"avg_MASE": table.mean(), "beats_naive": (table < 1).sum()})
    summary.to_csv(OUT / f"summary_{label}.csv")
    table.to_csv(OUT / f"per_dataset_{label}.csv")
    picks = pd.crosstab(df["state"], cv).reindex(STATES)
    picks.to_csv(OUT / f"picks_{label}.csv")
    return summary, picks, online, order


if __name__ == "__main__":
    df = load(FORECASTERS)
    names = list(FORECASTERS)
    df.to_csv(OUT / "windows.csv", index=False)

    print("Windows per regime:\n", df.state.value_counts().reindex(STATES).to_string(), "\n")
    by_state = df.groupby("state")[[f"reward_{n}" for n in names]].mean().reindex(STATES) * 100
    by_state.columns = names
    by_state.to_csv(OUT / "reward_by_regime.csv")
    print("Average % better than naive, by regime:\n", by_state.round(2).to_string(), "\n")

    s1, picks1, online1, order = evaluate(df, names, "forecaster")
    print("PICK A FORECASTER:\n", s1.round(4).to_string(), "\n", picks1.to_string(), "\n")

    ft_results = {}
    for model, pair in FINETUNE_PAIRS.items():
        d2 = load(pair)
        s2, _, _, _ = evaluate(d2, list(pair), f"finetune_{model}")
        ft_results[model] = s2
        print(f"FINE-TUNE OR NOT ({model}):\n", s2.round(4).to_string(), "\n")

    # ---------- charts ----------
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(11, 5))
    im = ax.imshow(by_state.to_numpy(), cmap="RdYlGn", vmin=-6, vmax=6, aspect="auto")
    for i in range(by_state.shape[0]):
        for j in range(by_state.shape[1]):
            ax.text(j, i, f"{by_state.iat[i, j]:+.1f}%", ha="center", va="center", fontsize=10)
    counts = df.state.value_counts()
    ax.set_yticks(range(len(STATES))); ax.set_yticklabels([f"{s}  ({counts.get(s, 0)} windows)" for s in STATES])
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
    fig.colorbar(im, ax=ax, fraction=0.03).set_label("% better than naive (green = better)")
    ax.set_title("How much each forecaster beats naive, by market regime", fontsize=13)
    fig.tight_layout(); fig.savefig(FIG / "regime_reward_by_regime.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    s = s1.sort_values("avg_MASE")
    colors = ["#2e9e5b" if "RL" in i else "#bbbbbb" if "Oracle" in i else "#6c7a89" for i in s.index]
    ax.barh(s.index, s.avg_MASE, color=colors)
    for y, (v, b) in enumerate(zip(s.avg_MASE, s.beats_naive)):
        ax.text(v + 0.001, y, f"{v:.4f}  (beats naive on {b}/73)", va="center", fontsize=10)
    ax.axvline(1, color="black", ls="--", lw=1)
    ax.set_xlim(min(s.avg_MASE) - 0.01, max(s.avg_MASE) + 0.045); ax.invert_yaxis()
    ax.set_xlabel("Average MASE over 73 datasets (naive = 1, lower = better)")
    ax.set_title("Regime-aware RL selector vs. always using one forecaster", fontsize=13)
    fig.tight_layout(); fig.savefig(FIG / "regime_selector_results.png", dpi=200); plt.close(fig)

    rows = []
    for model, s2 in ft_results.items():
        rows.append([model, s2.loc["zero-shot", "avg_MASE"], s2.loc["fine-tuned", "avg_MASE"],
                     s2.loc["RL selector (cross-validated)", "avg_MASE"]])
    ft = pd.DataFrame(rows, columns=["model", "zero-shot", "fine-tuned", "RL: choose per regime"]).set_index("model")
    ft.to_csv(OUT / "finetune_or_not_summary.csv")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(ft)); w = 0.26
    for k, (col, c) in enumerate(zip(ft.columns, ["#9aa5b1", "#8e44ad", "#2e9e5b"])):
        b = ax.bar(x + (k - 1) * w, ft[col], w, label=col, color=c)
        for r in b:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.001, f"{r.get_height():.3f}", ha="center", fontsize=8)
    ax.axhline(1, color="black", ls="--", lw=1)
    ax.set_ylim(0.98, ft.to_numpy().max() + 0.02)
    ax.set_xticks(x); ax.set_xticklabels(ft.index); ax.set_ylabel("Average MASE (naive = 1)")
    ax.set_title("Fine-tune or not? Letting the agent decide per regime", fontsize=13)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "regime_finetune_or_not.png", dpi=200); plt.close(fig)
    print("Saved:", OUT, "and", FIG / "regime_*.png")
