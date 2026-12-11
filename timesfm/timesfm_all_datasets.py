"""
TIMESFM ON ALL 73 DATASETS

For each dataset in outputs/all_datasets/manifest.csv (made by experiments/prepare_all_datasets.py):
  - zero-shot : TimesFM as-is
  - LoRA      : trained on the first 5% and the first 10% of rows (learning rate 1e-3)
  - full      : every weight trained on the first 5% and first 10% of rows (learning rate 1e-5)
All are tested on the same 60 test windows. Same settings as timesfm_ethereum.py:
3 epochs, batch 64, seed 42, all 250 days of history. Uses the Mac GPU ("mps") if available.

Predictions:  outputs/all_datasets/timesfm/<method>/<category>/<name>.csv
Timings:      outputs/all_datasets/timesfm/run_log.csv
Already-finished runs are skipped, so it is safe to stop and restart.

Options (environment variables), to match Standard Chartered's pipeline:
  STANDARDIZE=1     z-score each 250-day window before the model (see experiments/standardize.py);
                    results go to "<method>_standardized" folders
  ZERO_SHOT_ONLY=1  run only the zero-shot job

Run from inside the timesfm folder:
    uv run python timesfm_all_datasets.py
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))
import standardize  # noqa: E402

from finetune import DEFAULT_MODEL_ID, attach_lora, load_transformers_model, predict_with_model

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs" / "all_datasets" / "timesfm"
LOG = OUT / "run_log.csv"
MANIFEST = PROJECT / "outputs" / "all_datasets" / "manifest.csv"
MODEL_ID = os.environ.get("TIMESFM_MODEL_ID", DEFAULT_MODEL_ID)

EPOCHS, BATCH_SIZE = 3, 64
LEARNING_RATE = {"lora": 1e-3, "full": 1e-5}
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
X_COLS = [f"X_{i}" for i in range(250)]
Y_COLS = [f"Y_{i}" for i in range(20)]
CONTEXT_LEN = 256


def train(model, x, y, lr):
    torch.manual_seed(42)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    model.train()
    for _ in range(EPOCHS):
        order = torch.randperm(len(x))
        for start in range(0, len(x), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            output = model(past_values=[row.to(DEVICE) for row in x[batch]],
                           future_values=y[batch].to(DEVICE), forecast_context_len=CONTEXT_LEN)
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad()
    model.eval()
    return model


def free(model):
    del model
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()


def log(row):
    pd.DataFrame([row]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)


manifest = pd.read_csv(MANIFEST)
OUT.mkdir(parents=True, exist_ok=True)
jobs = [("zero_shot", None)] + [(m, f) for f in ("5pct", "10pct") for m in ("lora", "full")]
if os.environ.get("ZERO_SHOT_ONLY", "0") == "1":
    jobs = jobs[:1]
total = len(manifest) * len(jobs)
print(f"Device: {DEVICE}", flush=True)
done = 0

for _, d in manifest.iterrows():
    test = pd.read_csv(PROJECT / d.test_csv)
    test_x = test[X_COLS].to_numpy("float32")
    if standardize.ENABLED:
        test_x, test_mean, test_scale = standardize.fit(test_x)
    for method, frac in jobs:
        done += 1
        tag = (method if frac is None else f"{method}_{frac}") + standardize.SUFFIX
        final = OUT / tag / d.category / f"{d['name']}.csv"
        if final.exists():
            continue
        final.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        train_seconds = 0.0
        try:
            model = load_transformers_model(MODEL_ID, DEVICE, "float32")
            if method != "zero_shot":
                src = pd.read_csv(PROJECT / d.source_csv).head(int(d[f"train_rows_{frac}"]))
                train_x, train_y = src[X_COLS].to_numpy("float32"), src[Y_COLS].to_numpy("float32")
                if standardize.ENABLED:
                    train_x, m, sc = standardize.fit(train_x)
                    train_y = standardize.apply(train_y, m, sc)
                x, y = torch.tensor(train_x), torch.tensor(train_y)
                if method == "lora":
                    model = attach_lora(model, lora_r=8, lora_alpha=16, lora_dropout=0.05)
                t0 = time.time()
                model = train(model, x, y, LEARNING_RATE[method])
                train_seconds = time.time() - t0
            with torch.no_grad():
                preds = predict_with_model(model, test_x, 20, 250, CONTEXT_LEN, DEVICE)
            if standardize.ENABLED:
                preds = standardize.invert(preds, test_mean, test_scale)
            pd.DataFrame(preds, columns=Y_COLS).to_csv(final, index=False)
            free(model)
            status = "ok"
        except Exception as e:                         # keep going; the failure is logged
            status = f"failed: {e}"
        seconds = round(time.time() - start, 1)
        log({"category": d.category, "name": d["name"], "method": tag, "seconds": seconds,
             "train_seconds": round(train_seconds, 1), "status": status})
        print(f"[{done}/{total}] {d.category}/{d['name']}  {tag}: {status} ({seconds}s)", flush=True)

print("TIMESFM ALL DONE", flush=True)
