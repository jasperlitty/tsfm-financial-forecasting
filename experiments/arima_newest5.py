"""
ARIMA FITTED ON THE NEWEST 5% OF THE TRAINING DATA (from the last meeting)

The original ARIMA baseline (arima_baseline.py) was fitted on the OLDEST 5% / 10% of rows.
This version fits on the 5% of rows right before the test period instead: rows
[10% cut - 5%, 10% cut), so ARIMA learns from the most recent data it is allowed to see.
Same everything else: order (p, 0, q) with p, q in {0, 1, 2} chosen by AIC, coefficients fixed,
same 60 test windows, each forecast reads that window's 250 days of history.

ARIMA also gives a forecast range (normal distribution around the forecast), so it is
saved as 9 quantiles too, for the CRPS comparison.

Output:
  point     : outputs/all_datasets/arima/fit_newest5pct/<category>/<name>.csv
  quantiles : outputs/probabilistic/arima/fit_newest5pct/<category>/<name>.csv
  orders    : outputs/all_datasets/arima/chosen_orders_newest5pct.csv

Run:  python arima_newest5.py      (needs statsmodels and scipy; ~5-10 minutes)
"""

import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from arima_baseline import X_COLS, Y_COLS, fit_best
from probabilistic import LEVELS, OUT as PROB_OUT, save

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs" / "all_datasets" / "arima"
TAG = "fit_newest5pct"
Z = norm.ppf(LEVELS)


def run_dataset(d):
    warnings.filterwarnings("ignore")
    rows = pd.read_csv(PROJECT / d["source_csv"])
    full = np.concatenate([rows[X_COLS + Y_COLS].to_numpy()[0], rows["Y_19"].to_numpy()[1:]])
    end, n5 = int(d["train_rows_10pct"]), int(d["train_rows_5pct"])
    train = full[end - n5:end - 1 + 270]                  # every day covered by rows [end - n5, end)
    train = train[np.isfinite(train)]
    res = fit_best(train)
    histories = pd.read_csv(PROJECT / d["test_csv"])[X_COLS].to_numpy()
    means, quants = [], []
    for h in histories:
        f = res.apply(h, refit=False).get_forecast(20)
        m, se = np.asarray(f.predicted_mean), np.asarray(f.se_mean)
        means.append(m)
        quants.append(m[None, :] + Z[:, None] * se[None, :])
    point = OUT / TAG / d["category"] / f"{d['name']}.csv"
    point.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(np.stack(means), columns=Y_COLS).to_csv(point, index=False)
    save(np.stack(quants).astype(np.float32), PROB_OUT / "arima" / TAG / d["category"] / f"{d['name']}.csv")
    print(f"{d['category']}/{d['name']}: order {res.model.order}", flush=True)
    return {"category": d["category"], "name": d["name"], "order_newest5pct": str(res.model.order)}


if __name__ == "__main__":
    manifest = pd.read_csv(PROJECT / "outputs" / "all_datasets" / "manifest.csv")
    manifest = manifest[~manifest["name"].str.contains("Tether")]
    with Pool(4) as pool:
        info = list(pool.imap_unordered(run_dataset, manifest.to_dict("records")))
    pd.DataFrame(info).to_csv(OUT / "chosen_orders_newest5pct.csv", index=False)
    print("ARIMA NEWEST 5% DONE")
