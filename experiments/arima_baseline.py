"""
ARIMA BASELINE ON ALL 73 DATASETS

ARIMA(p, d, q) is the classic statistical forecasting model:
  p = how many past days' returns it looks at directly
  d = how many times the series is differenced first (0 here: daily returns are already
      stationary, see stationarity_tests.py)
  q = how many past forecast errors it corrects for

Same data as the AI models (see outputs/all_datasets/manifest.csv):
  - Train: the daily-return series covered by the oldest 5% or 10% of rows.
    The order (p, q) is picked from p, q in {0, 1, 2} by AIC (a standard "best fit vs.
    simplicity" score), with a constant term, then the coefficients are fitted.
  - Test: the same 60 test windows. For each window, the trained ARIMA reads that window's
    250 days of history and forecasts the next 20 days (coefficients stay fixed).

Also a third version, "refit_window": keeps the 10% order but re-fits the coefficients
on each test window's own 250 days (the ARIMA equivalent of zero-shot: no separate training data).

Predictions go to outputs/all_datasets/arima/<fit_5pct | fit_10pct | refit_window>/<category>/<name>.csv
(same format as the AI models, so score_all_datasets.py picks them up).

Run:  python arima_baseline.py     (needs statsmodels; ~10 minutes on 4 cores)
"""

import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")   # 1 thread per worker; otherwise 4 workers fight over the CPU

import itertools
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs" / "all_datasets" / "arima"
X_COLS = [f"X_{i}" for i in range(250)]
Y_COLS = [f"Y_{i}" for i in range(20)]
ORDERS = [(p, 0, q) for p, q in itertools.product(range(3), range(3))]


def fit_best(series):
    """Try every (p, 0, q) and keep the one with the lowest AIC."""
    from statsmodels.tsa.arima.model import ARIMA
    best = None
    for order in ORDERS:
        try:
            res = ARIMA(series, order=order, trend="c").fit()
        except Exception:
            continue
        if best is None or res.aic < best.aic:
            best = res
    return best


def run_dataset(d):
    from statsmodels.tsa.arima.model import ARIMA
    warnings.filterwarnings("ignore")
    rows = pd.read_csv(PROJECT / d["source_csv"])
    full = np.concatenate([rows[X_COLS + Y_COLS].to_numpy()[0], rows["Y_19"].to_numpy()[1:]])
    test = pd.read_csv(PROJECT / d["test_csv"])
    histories = test[X_COLS].to_numpy()
    info = {"category": d["category"], "name": d["name"]}

    preds = {}
    for frac in ("5pct", "10pct"):
        n_rows = int(d[f"train_rows_{frac}"])
        train = full[:n_rows - 1 + 270]                 # every day covered by the training rows
        train = train[np.isfinite(train)]
        res = fit_best(train)
        info[f"order_{frac}"] = str(res.model.order)
        preds[f"fit_{frac}"] = np.stack([res.apply(h, refit=False).forecast(20) for h in histories])
        if frac == "10pct":
            order = res.model.order

    refit = []
    for h in histories:
        try:
            refit.append(ARIMA(h, order=order, trend="c").fit().forecast(20))
        except Exception:
            refit.append(np.zeros(20))
    preds["refit_window"] = np.stack(refit)

    for method, p in preds.items():
        path = OUT / method / d["category"] / f"{d['name']}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(p, columns=Y_COLS).to_csv(path, index=False)
    print(f"{d['category']}/{d['name']}: order (10%) {order}", flush=True)
    return info


if __name__ == "__main__":
    manifest = pd.read_csv(PROJECT / "outputs" / "all_datasets" / "manifest.csv")
    orders_file = OUT / "chosen_orders.csv"
    done = pd.read_csv(orders_file) if orders_file.exists() else pd.DataFrame(columns=["name"])
    todo = [d for d in manifest.to_dict("records") if d["name"] not in set(done["name"])]   # resume if stopped
    with Pool(4) as pool:
        for info in pool.imap_unordered(run_dataset, todo):
            done = pd.concat([done, pd.DataFrame([info])], ignore_index=True)
            done.to_csv(orders_file, index=False)
    print("ARIMA DONE ->", OUT)
