"""
ARIMA BASELINE FOR THE LONGER FINE-TUNING EXPERIMENT (same splits and test windows)
Order (p, 0, q), p, q in 0-2, picked by AIC on all training days; fixed coefficients applied to
each test window. Runs anywhere statsmodels is installed (no GPU, no Hugging Face).

Predictions: outputs/longer_finetune/arima/split_<s>/fit/<category>/<name>.csv
Run:  python arima_longer.py
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import warnings

import numpy as np
import pandas as pd

from arima_baseline import fit_best
from longer_finetune import OUT, PROJECT, SPLITS, X_COLS, Y_COLS, datasets, split_rows, test_slice

warnings.filterwarnings("ignore")
for split in SPLITS:
    for _, d in datasets().iterrows():
        path = OUT / "arima" / f"split_{split}" / "fit" / d.category / f"{d['name']}.csv"
        if path.exists():
            continue
        rows = pd.read_csv(PROJECT / d.source_csv)
        cut, _ = split_rows(d, split)
        full = np.concatenate([rows[X_COLS + Y_COLS].to_numpy()[0], rows["Y_19"].to_numpy()[1:]])
        train = full[:cut - 1 + 270]
        res = fit_best(train[np.isfinite(train)])
        hist = test_slice(d, split)[X_COLS].to_numpy(float)
        preds = np.stack([res.apply(h, refit=False).forecast(20) for h in hist])
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(preds, columns=Y_COLS).to_csv(path, index=False)
        print(f"split {split} {d.category}/{d['name']}: ARIMA{res.model.order}", flush=True)
