"""
PROBABILISTIC FORECASTS (for CRPS): every model outputs a range, not just one number

For each dataset and job, the model forecasts 9 quantiles (10%, 20%, ..., 90%) for each of the
20 future days of every test window. The 50% quantile is the usual point forecast; the spread
between 10% and 90% is the model's "risk" forecast (an 80% range).

Jobs (short training only, to keep it fast):
  zero_shot   the model as-is
  full_5pct   full fine-tuning on the oldest 5% of rows (3 epochs, batch 64, lr 1e-5; same as before)
Same 60 test windows as the main experiment (outputs/all_datasets/manifest.csv).

Sampling models (Sundial, Lag-Llama) draw 100 sample paths per 20-day forecast; the quantiles
are read off those samples. Chronos, TimesFM, Toto, Timestral and Moirai output quantiles directly.

Output: outputs/probabilistic/<model>/<job>/<category>/<name>.csv
        columns: window, quantile, Y_0 ... Y_19   (60 windows x 9 quantiles = 540 rows)
        If outputs/all_datasets/<model>/<job>/... has no point forecast yet (e.g. Moirai),
        the median is also saved there so the MASE charts pick it up.
Log:    outputs/probabilistic/<model>/run_log.csv
Finished jobs are skipped, so it is safe to stop and restart.

Options (environment variables):
  PROB_JOBS      default "zero_shot,full_5pct"
  PROB_DATASETS  "8" = only the 8 representative datasets (one per asset class); default = all 72.
                 Either way, those 8 run first, so a partial run is still balanced.
  STANDARDIZE    "1" = z-score each window first (Moirai uses this, like Standard Chartered's code)
"""

import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import standardize
from all_datasets_runner import LEARNING_RATE

PROJECT = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT / "outputs" / "all_datasets" / "manifest.csv"
OUT = PROJECT / "outputs" / "probabilistic"
POINT_OUT = PROJECT / "outputs" / "all_datasets"
X_COLS = [f"X_{i}" for i in range(250)]
Y_COLS = [f"Y_{i}" for i in range(20)]
LEVELS = np.round(np.arange(0.1, 0.91, 0.1), 2)        # 0.1 ... 0.9
NUM_SAMPLES = 100
HORIZON = 20
JOBS = os.environ.get("PROB_JOBS", "zero_shot,full_5pct").split(",")
PEGGED = ("USD_SAR", "USD_QAR", "USD_AED")


def datasets():
    """All datasets except Tether; the 8 representative ones (longest per asset class) first."""
    m = pd.read_csv(MANIFEST)
    m = m[~m["name"].str.contains("Tether")]
    rep = (m[~m["name"].str.contains("|".join(PEGGED))].sort_values("total_rows", ascending=False)
           .groupby("category").head(1).sort_values("category"))
    if os.environ.get("PROB_DATASETS", "all") == "8":
        return rep
    return pd.concat([rep, m.drop(rep.index)])


def interpolate_levels(q, levels):
    """(N, Q, H) quantiles at `levels` -> (N, 9, H) at LEVELS (linear interpolation)."""
    q = np.sort(np.asarray(q, dtype=np.float64), axis=1)
    levels = np.asarray(levels, dtype=np.float64)
    if len(levels) == len(LEVELS) and np.allclose(levels, LEVELS):
        return q.astype(np.float32)
    out = np.empty((q.shape[0], len(LEVELS), q.shape[2]))
    for k, lv in enumerate(LEVELS):
        j = int(np.clip(np.searchsorted(levels, lv), 1, len(levels) - 1))
        w = (lv - levels[j - 1]) / (levels[j] - levels[j - 1])
        out[:, k] = (1 - w) * q[:, j - 1] + w * q[:, j]
    return out.astype(np.float32)


def samples_to_quantiles(samples):
    """(N, S, H) sample paths -> (N, 9, H) quantiles."""
    return np.quantile(np.asarray(samples, dtype=np.float64), LEVELS, axis=1).transpose(1, 0, 2).astype(np.float32)


def save(q, path):
    n, k, h = q.shape
    df = pd.DataFrame(q.reshape(n * k, h), columns=Y_COLS)
    df.insert(0, "quantile", np.tile(LEVELS, n))
    df.insert(0, "window", np.repeat(np.arange(n), k))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.7g")


def run_prob(name, load_model, finetune, predict_quantiles, device, jobs=None):
    """
    load_model()                        -> fresh pretrained model
    finetune(model, method, x, y, lr)   -> fine-tuned model   (method = "full")
    predict_quantiles(model, contexts)  -> array (n_windows, 9, 20) at LEVELS
    """
    import torch
    jobs = jobs or JOBS
    out = OUT / name
    log_file = out / "run_log.csv"
    out.mkdir(parents=True, exist_ok=True)
    todo = datasets()
    total, done = len(todo) * len(jobs), 0
    print(f"{name}: device={device}, {len(todo)} datasets, jobs {jobs}", flush=True)
    for _, d in todo.iterrows():
        test_x = pd.read_csv(PROJECT / d.test_csv)[X_COLS].to_numpy("float32")
        if standardize.ENABLED:
            test_x, t_mean, t_scale = standardize.fit(test_x)
        for job in jobs:
            done += 1
            tag = job + standardize.SUFFIX
            final = out / tag / d.category / f"{d['name']}.csv"
            if final.exists():
                continue
            start, train_seconds, model = time.time(), 0.0, None
            try:
                model = load_model()
                if job != "zero_shot":
                    method, frac = job.split("_")
                    src = pd.read_csv(PROJECT / d.source_csv).head(int(d[f"train_rows_{frac}"]))
                    x, y = src[X_COLS].to_numpy("float32"), src[Y_COLS].to_numpy("float32")
                    if standardize.ENABLED:
                        x, m, sc = standardize.fit(x)
                        y = standardize.apply(y, m, sc)
                    t0 = time.time()
                    model = finetune(model, method, x, y, LEARNING_RATE[method])
                    train_seconds = time.time() - t0
                q = np.sort(np.asarray(predict_quantiles(model, test_x), dtype=np.float32), axis=1)
                if q.shape != (len(test_x), len(LEVELS), HORIZON):
                    raise ValueError(f"unexpected quantile shape {q.shape}")
                if standardize.ENABLED:
                    q = q * np.reshape(t_scale, (-1, 1, 1)) + np.reshape(t_mean, (-1, 1, 1))
                save(q, final)
                point = POINT_OUT / name / tag / d.category / f"{d['name']}.csv"
                if not point.exists():                      # e.g. Moirai: no point forecast saved yet
                    point.parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(q[:, 4, :], columns=Y_COLS).to_csv(point, index=False)
                status = "ok"
            except Exception as e:                           # keep going; logged and retried next time
                status = f"failed: {type(e).__name__}: {str(e)[:200]}"
            del model
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
            seconds = round(time.time() - start, 1)
            row = {"category": d.category, "name": d["name"], "job": tag, "seconds": seconds,
                   "train_seconds": round(train_seconds, 1), "status": status}
            pd.DataFrame([row]).to_csv(log_file, mode="a", header=not log_file.exists(), index=False)
            print(f"[{done}/{total}] {d.category}/{d['name']} {tag}: {status} ({seconds}s)", flush=True)
    print(f"{name.upper()} PROBABILISTIC DONE", flush=True)
