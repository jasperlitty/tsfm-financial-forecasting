"""
LONGER FINE-TUNING EXPERIMENT (Prof. Mani's requests)

  - "Go higher in percent of training data"  -> train on the oldest 50% of each dataset (not 5-10%)
  - "400 or 1000 updates"                     -> 400 and 1,000 training steps (not 6-18)
  - "Walk this over thousands of days"        -> test on every 20th window of the remaining data,
                                                 so the 20-day targets don't overlap and cover
                                                 ~1,000+ days per dataset (not 79 days)
  - "Start a little before or later"          -> optional extra split points (e.g. 40% and 60%)
  - "Fine-tuning is a minor perturbation"     -> learning rates sized so the model actually moves:
                                                 LoRA 1e-4, full 1e-5, over hundreds of steps

Settings (environment variables, all optional):
  LF_SPLITS        split points, default "0.5"           (e.g. "0.4,0.5,0.6" to check robustness)
  LF_STEPS         training steps, default "400,1000"
  LF_METHODS       default "lora,full"
  LF_ALL_DATASETS  "1" = all 72 datasets; default = 8 datasets (the longest one in each asset class,
                   skipping USD-pegged currencies)
  STANDARDIZE      "1" = z-score each window first, like Standard Chartered's code

Layout:
  test windows : outputs/longer_finetune/test_slices/split_0.5/<category>/<name>.csv
  predictions  : outputs/longer_finetune/<model>/split_0.5/<job>/<category>/<name>.csv
                 job = zero_shot, lora_400, full_400, lora_1000, full_1000 (+ "_standardized")
  log          : outputs/longer_finetune/<model>/run_log.csv
Finished jobs are skipped, so it is safe to stop and restart.
"""

import gc
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import standardize

PROJECT = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT / "outputs" / "all_datasets" / "manifest.csv"
OUT = PROJECT / "outputs" / "longer_finetune"
X_COLS = [f"X_{i}" for i in range(250)]
Y_COLS = [f"Y_{i}" for i in range(20)]
GAP, STRIDE, BATCH_SIZE, SEED = 20, 20, 64, 42
LEARNING_RATE = {"lora": 1e-4, "full": 1e-5}
PEGGED = ("USD_SAR", "USD_QAR", "USD_AED")

SPLITS = [float(s) for s in os.environ.get("LF_SPLITS", "0.5").split(",")]
STEPS = [int(s) for s in os.environ.get("LF_STEPS", "400,1000").split(",")]
METHODS = os.environ.get("LF_METHODS", "lora,full").split(",")
JOBS = [("zero_shot", None)] + [(m, s) for s in STEPS for m in METHODS]


def datasets():
    m = pd.read_csv(MANIFEST)
    m = m[~m["name"].str.contains("Tether")]
    if os.environ.get("LF_ALL_DATASETS", "0") == "1":
        return m
    m = m[~m["name"].str.contains("|".join(PEGGED))]       # currencies pegged to the USD barely move
    return m.sort_values("total_rows", ascending=False).groupby("category").head(1).sort_values("category")


def split_rows(d, split):
    """Train rows [0, cut), then a 20-row gap, then every 20th row to the end as test windows."""
    n = int(d.total_rows)
    cut = int(math.floor(split * n))
    test_rows = np.arange(cut + GAP, n, STRIDE)
    return cut, test_rows


def test_slice(d, split):
    path = OUT / "test_slices" / f"split_{split}" / d.category / f"{d['name']}.csv"
    if not path.exists():
        _, rows = split_rows(d, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(PROJECT / d.source_csv).iloc[rows].to_csv(path, index=False)
    return pd.read_csv(path)


def train_steps(model, x, y, lr, loss_fn, device, steps):
    """`steps` updates on random batches of 64 training windows (AdamW, gradient clipping)."""
    import torch
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    x, y = torch.tensor(x), torch.tensor(y)
    model.train()
    for _ in range(steps):
        batch = torch.as_tensor(rng.integers(0, len(x), size=min(BATCH_SIZE, len(x))))
        loss = loss_fn(model, x[batch].to(device), y[batch].to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad()
    model.eval()
    return model


def run_longer(name, load_model, finetune, predict, device):
    """
    load_model()                              -> fresh pretrained model
    finetune(model, method, x, y, lr, steps)  -> fine-tuned model   (method = "lora" or "full")
    predict(model, contexts)                  -> array (n_windows, 20)
    """
    import torch
    out = OUT / name
    log_file = out / "run_log.csv"
    out.mkdir(parents=True, exist_ok=True)
    todo = datasets()
    total = len(todo) * len(SPLITS) * len(JOBS)
    print(f"{name}: device={device}, {len(todo)} datasets, splits {SPLITS}, steps {STEPS}", flush=True)
    done = 0
    for split in SPLITS:
        for _, d in todo.iterrows():
            test = test_slice(d, split)
            test_x = test[X_COLS].to_numpy("float32")
            if standardize.ENABLED:
                test_x, t_mean, t_scale = standardize.fit(test_x)
            cut, _ = split_rows(d, split)
            for method, steps in JOBS:
                done += 1
                tag = (method if steps is None else f"{method}_{steps}") + standardize.SUFFIX
                final = out / f"split_{split}" / tag / d.category / f"{d['name']}.csv"
                if final.exists():
                    continue
                final.parent.mkdir(parents=True, exist_ok=True)
                start, train_seconds, model = time.time(), 0.0, None
                try:
                    model = load_model()
                    if method != "zero_shot":
                        src = pd.read_csv(PROJECT / d.source_csv).head(cut)
                        x, y = src[X_COLS].to_numpy("float32"), src[Y_COLS].to_numpy("float32")
                        if standardize.ENABLED:
                            x, m, sc = standardize.fit(x)
                            y = standardize.apply(y, m, sc)
                        t0 = time.time()
                        model = finetune(model, method, x, y, LEARNING_RATE[method], steps)
                        train_seconds = time.time() - t0
                    preds = predict(model, test_x)
                    if standardize.ENABLED:
                        preds = standardize.invert(preds, t_mean, t_scale)
                    pd.DataFrame(preds, columns=Y_COLS).to_csv(final, index=False)
                    status = "ok"
                except Exception as e:
                    status = f"failed: {type(e).__name__}: {str(e)[:200]}"
                del model
                gc.collect()
                if device == "mps":
                    torch.mps.empty_cache()
                seconds = round(time.time() - start, 1)
                row = {"split": split, "category": d.category, "name": d["name"], "job": tag,
                       "train_rows": cut, "test_windows": len(test), "seconds": seconds,
                       "train_seconds": round(train_seconds, 1), "status": status}
                pd.DataFrame([row]).to_csv(log_file, mode="a", header=not log_file.exists(), index=False)
                print(f"[{done}/{total}] split {split} {d.category}/{d['name']} {tag}: {status} ({seconds}s)",
                      flush=True)
    print(f"{name.upper()} LONGER FINE-TUNING DONE", flush=True)


if __name__ == "__main__":                       # prepare the test windows only (no model needed)
    for split in SPLITS:
        for _, d in datasets().iterrows():
            t = test_slice(d, split)
            cut, _ = split_rows(d, split)
            print(f"split {split}  {d.category:9s} {d['name'][:38]:38s} train rows {cut:5d}  "
                  f"test windows {len(t):3d}  (~{len(t) * 20} days)")
