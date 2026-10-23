"""
SCORE THE ALL-DATASETS EXPERIMENT

Reads every prediction in outputs/all_datasets/<model>/<method>/<category>/<name>.csv,
compares it to the real next 20 days in the matching test slice, and computes:

  RMSE  - typical size of a miss, in return units (lower = better)
  MASE  - model's average absolute error  ÷  the naive "no change" guess's average absolute
          error, on the same 60 test windows x 20 days of that dataset.
          The naive guess scores exactly 1.0. Below 1 = beats naive, above 1 = worse.
  MASE_BFORTFIN_STYLE - for comparing with the BForTFin / TailDART paper: per test window, the MAE over
          the 20 forecast days ÷ the mean |x_t - x_(t-1)| over that window's 250 days of history
          ("repeat yesterday" error), averaged over the 60 windows. Here naive does NOT score 1
          (about 0.5-0.7), so only compare models against each other or against naive's value.

Simple baselines (no model, just maths on each window's 250 days of history) are scored too:
  naive       - "no change": predict a 0% return every day (random walk on prices)
  mean_5d     - predict the average daily return of the last 5 days, for all 20 days
  mean_20d    - predict the average daily return of the last 20 days, for all 20 days

Writes outputs/all_datasets/all_results.csv  (one row per model or baseline / dataset / method)

Run:
    python score_all_datasets.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs" / "all_datasets"
X_COLS = [f"X_{i}" for i in range(250)]
Y_COLS = [f"Y_{i}" for i in range(20)]
MODELS = {"lag-llama": "Lag-Llama", "timesfm": "TimesFM", "chronos": "Chronos",
          "toto": "Toto", "sundial": "Sundial", "arima": "ARIMA"}   # ARIMA from arima_baseline.py
BASELINE_DAYS = {"mean_5d": 5, "mean_20d": 20}


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mae(actual, predicted):
    return float(np.mean(np.abs(actual - predicted)))


manifest = pd.read_csv(OUT / "manifest.csv")
rows = []
for _, d in manifest.iterrows():
    test = pd.read_csv(PROJECT / d.test_csv)
    actual, history = test[Y_COLS].to_numpy(), test[X_COLS].to_numpy()
    naive_mae = mae(actual, 0)
    persistence_scale = np.abs(np.diff(history, axis=1)).mean(axis=1)    # one value per test window

    def bfortfin_mase(predicted):
        return float((np.abs(actual - predicted).mean(axis=1) / persistence_scale).mean())

    base = {"category": d.category, "name": d["name"], "naive_rmse": rmse(actual, 0), "naive_mase": 1.0,
            "naive_mase_bfortfin_style": bfortfin_mase(np.zeros_like(actual))}

    def add(model, method, predicted):
        rows.append({"model": model, "method": method, **base,
                     "rmse": rmse(actual, predicted), "mase": mae(actual, predicted) / naive_mae,
                     "mase_bfortfin_style": bfortfin_mase(predicted)})

    # simple baselines
    add("Baseline", "naive", np.zeros_like(actual))
    for method, days in BASELINE_DAYS.items():
        add("Baseline", method, np.repeat(history[:, -days:].mean(axis=1, keepdims=True), 20, axis=1))

    # models
    for folder, model in MODELS.items():
        for method_dir in sorted((OUT / folder).glob("*/")):
            pred_file = method_dir / d.category / f"{d['name']}.csv"
            if method_dir.name.startswith("_") or not pred_file.exists():
                continue
            add(model, method_dir.name, pd.read_csv(pred_file)[Y_COLS].to_numpy())

results = pd.DataFrame(rows)
results.to_csv(OUT / "all_results.csv", index=False)

summary = (results.assign(beats_naive=results.mase < 1)
           .groupby(["model", "method"])
           .agg(datasets=("name", "count"), avg_mase=("mase", "mean"), beats_naive=("beats_naive", "mean"),
                avg_mase_bfortfin_style=("mase_bfortfin_style", "mean")))
print(summary.to_string(float_format="%.3f"))
print(f"\nSaved: {OUT / 'all_results.csv'}")
