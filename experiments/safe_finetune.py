"""
SAFE FINE-TUNING: pick the fine-tuning settings on a validation set, and fall back to
zero-shot if fine-tuning doesn't help.

For each of the 73 datasets, inside the same 10% data budget as before:

    rows 0 .............. n_train | 20-row gap | 40 validation rows | (n10) ... 20-row gap ... 60 test rows
    |-------- train ------------|            |---- validation ----|                         |--- same test as before ---|

  (the 20-row gaps make sure no training target overlaps a validation or test target)

Candidates tried on every dataset:
  - zero-shot (no training)
  - every combination of  method (LoRA, full)  x  3 learning rates  x  epochs (3, 10)

For every candidate we record the validation MASE and the test MASE.
The safe method = whichever candidate has the lowest VALIDATION MASE (zero-shot included),
then report its TEST MASE. If no fine-tuned version beats zero-shot on validation,
the safe method simply uses zero-shot. Choosing is done later in score_safe_finetune.py.

Scores are appended to outputs/safe_finetune/<model>/scores.csv.
Finished candidates are skipped, so it's safe to stop and restart.
"""

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT / "outputs" / "all_datasets" / "manifest.csv"
OUT = PROJECT / "outputs" / "safe_finetune"
X_COLS = [f"X_{i}" for i in range(250)]
Y_COLS = [f"Y_{i}" for i in range(20)]
VAL_ROWS, GAP = 40, 20
EPOCH_OPTIONS = (3, 10)


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mase(actual, predicted, history):
    scale = np.mean(np.abs(np.diff(history, axis=1)), axis=1)
    return float(np.mean(np.mean(np.abs(actual - predicted), axis=1) / scale))


def splits(d):
    """Train / validation rows from the dataset's first 10%, and the usual 60 test windows."""
    src = pd.read_csv(PROJECT / d.source_csv)
    n10 = int(d.train_rows_10pct)
    train = src.iloc[:n10 - VAL_ROWS - GAP]
    val = src.iloc[n10 - VAL_ROWS:n10]
    test = pd.read_csv(PROJECT / d.test_csv)
    return train, val, test


def run_safe(name, load_model, finetune, predict, grid, device="cpu"):
    """
    load_model()                                  -> fresh pretrained model
    finetune(model, method, x, y, lr, epochs)     -> fine-tuned model
    predict(model, contexts)                      -> array (n_rows, 20)
    grid = {"lora": [lr, ...], "full": [lr, ...]}
    """
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    scores_file = out / "scores.csv"
    done = set()
    if scores_file.exists():
        prev = pd.read_csv(scores_file)
        done = set(zip(prev.name, prev.candidate))

    candidates = [("zero_shot", None, None, 0)] + [
        (f"{m}_lr{lr:g}_ep{ep}", m, lr, ep) for m in ("lora", "full") for lr in grid[m] for ep in EPOCH_OPTIONS]
    manifest = pd.read_csv(MANIFEST)
    total = len(manifest) * len(candidates)
    print(f"{name}: {len(candidates)} candidates per dataset, device={device}", flush=True)
    count = 0

    for _, d in manifest.iterrows():
        todo = [c for c in candidates if (d["name"], c[0]) not in done]
        count += len(candidates) - len(todo)
        if not todo:
            continue
        train, val, test = splits(d)
        tx, ty = train[X_COLS].to_numpy("float32"), train[Y_COLS].to_numpy("float32")
        for cand, method, lr, epochs in todo:
            count += 1
            start, train_seconds = time.time(), 0.0
            row = {"model": name, "category": d.category, "name": d["name"], "candidate": cand,
                   "method": method or "zero_shot", "lr": lr, "epochs": epochs, "train_rows": len(train)}
            model = None
            try:
                model = load_model()
                if method is not None:
                    t0 = time.time()
                    model = finetune(model, method, tx, ty, lr, epochs)
                    train_seconds = time.time() - t0
                for part, df in (("val", val), ("test", test)):
                    pred = predict(model, df[X_COLS].to_numpy("float32"))
                    actual, history = df[Y_COLS].to_numpy(), df[X_COLS].to_numpy()
                    row[f"{part}_mase"] = mase(actual, pred, history)
                    row[f"{part}_rmse"] = rmse(actual, pred)
                    row[f"{part}_naive_mase"] = mase(actual, 0, history)
                row["status"] = "ok"
            except Exception as e:
                row["status"] = f"failed: {type(e).__name__}: {str(e)[:200]}"
            del model
            gc.collect()
            if device == "mps":
                import torch
                torch.mps.empty_cache()
            row["seconds"] = round(time.time() - start, 1)
            row["train_seconds"] = round(train_seconds, 1)
            if row["status"] == "ok":       # failed candidates are not saved, so they get retried
                pd.DataFrame([row]).to_csv(scores_file, mode="a", header=not scores_file.exists(), index=False)
            print(f"[{count}/{total}] {d.category}/{d['name']}  {cand}: {row['status']} ({row['seconds']}s)"
                  + (f"  val={row['val_mase']:.3f} test={row['test_mase']:.3f}" if row["status"] == "ok" else ""),
                  flush=True)

    print(f"{name.upper()} SAFE FINE-TUNE DONE", flush=True)
