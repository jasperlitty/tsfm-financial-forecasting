"""
OUTDATED: uses the old MASE (scaled by each window's day-to-day movement, naive ~0.6) and,
for Lag-Llama, predictions from before the prediction fix. Charts go to outputs/figures/outdated/.
Current pipeline: score_all_datasets.py + make_all_datasets_charts.py.


SCORE WITH RMSE AND MASE

Reads the prediction files already saved by the Ethereum experiments
(Lag-Llama and TimesFM) and scores them with:

  RMSE = sqrt( mean( (actual - predicted)^2 ) )
         -> typical size of a miss, in the same units as the returns. Lower = better.

  MASE (textbook version)
         For each test window:
           scale = average of |x_t - x_(t-1)| over the window's 250 days of history
                   (how far off a "last value" / random-walk forecast is, on the history)
           MASE  = average |actual - predicted| over the 20 forecast days  /  scale
         Then averaged over all test windows. Lower = better.
         The naive "0% return" guess is scored the same way (naive_mase) as a reference:
         a model beats the no-change guess if its MASE is below naive_mase.

Test data: first 60 rows of each coin, next 20 days (Y_0 ... Y_19).

Run (any Python with pandas):
    python score_rmse_mase.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "datasets" / "Crypto"
OUT = PROJECT / "outputs"
COINS = ["BNB", "Bitcoin", "Solana", "Tether", "XRP"]
TEST_ROWS = 60
X_COLS = [f"X_{i}" for i in range(250)]
Y_COLS = [f"Y_{i}" for i in range(20)]

# Where each model's prediction files are
PREDICTION_FILES = {
    "Lag-Llama": {
        "zero_shot": OUT / "ethereum_swap_experiment" / "{coin} Historical Data_zero-shot.csv",
        "lora": OUT / "ethereum_swap_experiment" / "{coin} Historical Data_lag-llama_few-shot.csv",
        "full_finetune": OUT / "ethereum_swap_experiment" / "{coin} Historical Data_lag-llama_full-finetune.csv",
    },
    "TimesFM": {
        "zero_shot": OUT / "timesfm_ethereum" / "{coin}_zero-shot.csv",
        "lora": OUT / "timesfm_ethereum" / "{coin}_lora.csv",
        "full_finetune": OUT / "timesfm_ethereum" / "{coin}_full-finetune.csv",
        # re-run of full fine-tune with learning rate 1e-5 instead of 1e-3 (on the Mac GPU)
        "full_finetune_lr1e-5": OUT / "timesfm_ethereum" / "{coin}_full-finetune-lr1e-5.csv",
    },
}


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mase(actual, predicted, history):
    """Textbook MASE: each window's forecast error divided by its own in-sample
    random-walk error, then averaged over windows."""
    scale = np.mean(np.abs(np.diff(history, axis=1)), axis=1)          # one number per window
    window_mae = np.mean(np.abs(actual - predicted), axis=1)           # one number per window
    return float(np.mean(window_mae / scale))


rows = []
for model, files in PREDICTION_FILES.items():
    for coin in COINS:
        test = pd.read_csv(DATA / f"{coin} Historical Data.csv").head(TEST_ROWS)
        actual = test[Y_COLS].to_numpy()
        history = test[X_COLS].to_numpy()

        row = {"model": model, "coin": coin,
               "naive_rmse": rmse(actual, 0),
               "naive_mase": mase(actual, 0, history)}
        for method, path in files.items():
            predicted = pd.read_csv(str(path).format(coin=coin))[Y_COLS].to_numpy()
            row[f"{method}_rmse"] = rmse(actual, predicted)
            row[f"{method}_mase"] = mase(actual, predicted, history)
        rows.append(row)

table = pd.DataFrame(rows)
table.to_csv(OUT / "rmse_mase_results.csv", index=False)

for model in PREDICTION_FILES:
    t = table[table["model"] == model].set_index("coin").drop(columns="model").dropna(axis=1, how="all")
    t.loc["AVERAGE"] = t.mean()
    print(f"\n=== {model} ===")
    print("RMSE (lower = better):")
    print(t[[c for c in t.columns if c.endswith("_rmse")]].to_string(float_format="%.5f"))
    print("MASE (lower = better; below naive_mase = beats the no-change guess):")
    print(t[[c for c in t.columns if c.endswith("_mase")]].to_string(float_format="%.3f"))

print(f"\nSaved to: {OUT / 'rmse_mase_results.csv'}")
