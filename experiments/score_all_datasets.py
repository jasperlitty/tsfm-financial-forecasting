"""
SCORE THE ALL-DATASETS EXPERIMENT  (MASE now matches Standard Chartered's moirai_MASE.ipynb)

Reads every prediction in outputs/all_datasets/<model>/<method>/<category>/<name>.csv,
compares it to the real next 20 days in the matching test slice, and computes:

  RMSE  - typical size of a miss, in return units (lower = better)
  MASE  - Standard Chartered's definition (calculate_mase_from_point_forecast):
            naive = the LAST value of the 250-day context, repeated for all 20 days ("persistence")
            for each horizon h = 1..20: MASE_h = mean |y - y_hat| / mean |y - x_last|  (over windows)
            dataset MASE = average of the 20 MASE_h
          The naive guess scores exactly 1.0. Below 1 = beats naive.
  MASE_VS_ZERO - our earlier definition, kept for reference: MAE ÷ MAE of predicting 0%,
          pooled over all windows x 20 days (predicting 0% scores 1.0).
  MASE_BFORTFIN_STYLE - for comparing with the BForTFin / TailDART paper.

Tether is skipped, as in Standard Chartered's run script.

Simple baselines (no model, just maths on each window's 250 days of history):
  naive       - "persistence": repeat the last day's return for all 20 days (MASE = 1 by definition)
  zero        - predict a 0% return every day (random walk on prices)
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
          "toto": "Toto", "sundial": "Sundial", "moirai": "Moirai", "timestral": "Timestral",
          "arima": "ARIMA"}                                   # ARIMA from arima_baseline.py
BASELINE_DAYS = {"mean_5d": 5, "mean_20d": 20}
SKIP = ("Tether",)                                          # skipped in Standard Chartered's run script


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mae(actual, predicted):
    return float(np.mean(np.abs(actual - predicted)))


def calculate_mase_from_point_forecast(X, Y_true, Y_pred):
    """Standard Chartered's MASE (moirai_MASE.ipynb), logic unchanged."""
    naive_forecast = X[:, -1][:, None]
    model_mae_by_horizon = np.mean(np.abs(Y_true - Y_pred), axis=0)
    naive_mae_by_horizon = np.mean(np.abs(Y_true - naive_forecast), axis=0)
    mase_by_horizon = np.full(Y_true.shape[1], np.nan, dtype=float)
    valid = naive_mae_by_horizon > 0
    mase_by_horizon[valid] = model_mae_by_horizon[valid] / naive_mae_by_horizon[valid]
    return float(np.nanmean(mase_by_horizon))


manifest = pd.read_csv(OUT / "manifest.csv")
manifest = manifest[~manifest["name"].str.contains("|".join(SKIP))]
rows = []
for _, d in manifest.iterrows():
    test = pd.read_csv(PROJECT / d.test_csv)
    actual, history = test[Y_COLS].to_numpy(float), test[X_COLS].to_numpy(float)
    persistence = np.repeat(history[:, -1:], 20, axis=1)
    zero_mae = mae(actual, 0)
    persistence_scale = np.abs(np.diff(history, axis=1)).mean(axis=1)    # one value per test window

    def bfortfin_mase(predicted):
        return float((np.abs(actual - predicted).mean(axis=1) / persistence_scale).mean())

    base = {"category": d.category, "name": d["name"], "naive_rmse": rmse(actual, persistence),
            "naive_mase": 1.0}

    def add(model, method, predicted):
        rows.append({"model": model, "method": method, **base,
                     "rmse": rmse(actual, predicted),
                     "mase": calculate_mase_from_point_forecast(history, actual, predicted),
                     "mase_vs_zero": mae(actual, predicted) / zero_mae,
                     "mase_bfortfin_style": bfortfin_mase(predicted)})

    # simple baselines
    add("Baseline", "naive", persistence)
    add("Baseline", "zero", np.zeros_like(actual))
    for method, days in BASELINE_DAYS.items():
        add("Baseline", method, np.repeat(history[:, -days:].mean(axis=1, keepdims=True), 20, axis=1))

    # models
    for folder, model in MODELS.items():
        for method_dir in sorted((OUT / folder).glob("*/")):
            pred_file = method_dir / d.category / f"{d['name']}.csv"
            if method_dir.name.startswith("_") or not pred_file.exists():
                continue
            add(model, method_dir.name, pd.read_csv(pred_file)[Y_COLS].to_numpy(float))

results = pd.DataFrame(rows)
results.to_csv(OUT / "all_results.csv", index=False)

summary = (results.assign(beats_naive=results.mase < 1 - 1e-9)
           .groupby(["model", "method"])
           .agg(datasets=("name", "count"), avg_mase=("mase", "mean"), beats_naive=("beats_naive", "mean"),
                avg_mase_vs_zero=("mase_vs_zero", "mean")))
print(summary.sort_values("avg_mase").to_string(float_format="%.4f"))
print(f"\nSaved: {OUT / 'all_results.csv'}")
