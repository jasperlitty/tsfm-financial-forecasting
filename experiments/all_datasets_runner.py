"""
SHARED LOOP FOR THE ALL-DATASETS EXPERIMENT (used by the Chronos, Toto and Sundial runners)

For every dataset in outputs/all_datasets/manifest.csv it runs 5 jobs:
  zero_shot, lora_5pct, full_5pct, lora_10pct, full_10pct
and saves predictions to outputs/all_datasets/<model>/<job>/<category>/<name>.csv.
Same settings as the TimesFM run: 3 epochs, batch 64, seed 42,
LoRA learning rate 1e-3, full fine-tune learning rate 1e-5.
Finished jobs are skipped, failed jobs are logged and retried on the next run.

Options (environment variables), used to match Standard Chartered's pipeline:
  STANDARDIZE=1     z-score each 250-day window before the model, undo it after (see standardize.py);
                    results go to "<job>_standardized" folders
  ZERO_SHOT_ONLY=1  run only the zero-shot job
"""

import gc
import math
import time
from pathlib import Path

import os

import pandas as pd

import standardize

PROJECT = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT / "outputs" / "all_datasets" / "manifest.csv"
X_COLS = [f"X_{i}" for i in range(250)]
Y_COLS = [f"Y_{i}" for i in range(20)]
EPOCHS, BATCH_SIZE, SEED = 3, 64, 42
LEARNING_RATE = {"lora": 1e-3, "full": 1e-5}
JOBS = [("zero_shot", None)] + [(m, f) for f in ("5pct", "10pct") for m in ("lora", "full")]
if os.environ.get("ZERO_SHOT_ONLY", "0") == "1":
    JOBS = JOBS[:1]


def train_loop(model, x, y, lr, loss_fn, device, epochs=EPOCHS):
    """Train whatever weights are unlocked: 3 epochs (default), batch 64, AdamW, gradient clipping."""
    import torch

    torch.manual_seed(SEED)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    x, y = torch.tensor(x), torch.tensor(y)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x))
        for start in range(0, len(x), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            loss = loss_fn(model, x[batch].to(device), y[batch].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad()
    model.eval()
    return model


def steps_for(rows, epochs=EPOCHS):
    """Number of training steps that `epochs` epochs at batch 64 would take."""
    return epochs * math.ceil(rows / BATCH_SIZE)


def run_all(name, load_model, finetune, predict, device):
    """
    load_model()                         -> fresh pretrained model
    finetune(model, method, x, y, lr)    -> fine-tuned model  (method = "lora" or "full")
    predict(model, contexts)             -> array (n_rows, 20)
    """
    import torch

    out = PROJECT / "outputs" / "all_datasets" / name
    log_file = out / "run_log.csv"
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST)
    total = len(manifest) * len(JOBS)
    print(f"{name}: device={device}", flush=True)
    done = 0

    for _, d in manifest.iterrows():
        test = pd.read_csv(PROJECT / d.test_csv)
        test_x = test[X_COLS].to_numpy("float32")
        if standardize.ENABLED:
            test_x, test_mean, test_scale = standardize.fit(test_x)
        for method, frac in JOBS:
            done += 1
            tag = (method if frac is None else f"{method}_{frac}") + standardize.SUFFIX
            final = out / tag / d.category / f"{d['name']}.csv"
            if final.exists():
                continue
            final.parent.mkdir(parents=True, exist_ok=True)
            start, train_seconds = time.time(), 0.0
            model = None
            try:
                model = load_model()
                if method != "zero_shot":
                    src = pd.read_csv(PROJECT / d.source_csv).head(int(d[f"train_rows_{frac}"]))
                    train_x, train_y = src[X_COLS].to_numpy("float32"), src[Y_COLS].to_numpy("float32")
                    if standardize.ENABLED:                 # targets scaled with their own window's stats
                        train_x, m, sc = standardize.fit(train_x)
                        train_y = standardize.apply(train_y, m, sc)
                    t0 = time.time()
                    model = finetune(model, method, train_x, train_y, LEARNING_RATE[method])
                    train_seconds = time.time() - t0
                preds = predict(model, test_x)
                if standardize.ENABLED:
                    preds = standardize.invert(preds, test_mean, test_scale)
                pd.DataFrame(preds, columns=Y_COLS).to_csv(final, index=False)
                status = "ok"
            except Exception as e:                       # keep going; logged and retried next time
                status = f"failed: {type(e).__name__}: {str(e)[:200]}"
            del model
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
            seconds = round(time.time() - start, 1)
            row = {"category": d.category, "name": d["name"], "method": tag, "seconds": seconds,
                   "train_seconds": round(train_seconds, 1), "status": status}
            pd.DataFrame([row]).to_csv(log_file, mode="a", header=not log_file.exists(), index=False)
            print(f"[{done}/{total}] {d.category}/{d['name']}  {tag}: {status} ({seconds}s)", flush=True)

    print(f"{name.upper()} ALL DONE", flush=True)
