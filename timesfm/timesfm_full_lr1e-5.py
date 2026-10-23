"""
TIMESFM FULL FINE-TUNE, LOWER LEARNING RATE, ON THE MAC GPU

Re-runs only the full fine-tune from timesfm_ethereum.py with:
  - learning rate 1e-5 (was 1e-3, which broke the model)
  - the Mac's built-in GPU ("mps") instead of the CPU, if available
Everything else is identical: 500 Ethereum training rows, 60 test rows per coin,
3 epochs, batch 64, seed 42.

Run from inside the timesfm folder:
    uv run python timesfm_full_lr1e-5.py
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # use CPU for any op the Mac GPU can't do

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from finetune import DEFAULT_MODEL_ID, load_transformers_model, predict_with_model

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "datasets" / "Crypto"
OUT = PROJECT / "outputs" / "timesfm_ethereum"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA / "Ethereum Historical Data.csv"
TEST_COINS = ["BNB", "Bitcoin", "Solana", "Tether", "XRP"]
TRAIN_ROWS, TEST_ROWS, EPOCHS, BATCH_SIZE = 500, 60, 3, 64
LEARNING_RATE = 1e-5   # <-- was 1e-3
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
X_COLS = [f"X_{i}" for i in range(250)]
Y_COLS = [f"Y_{i}" for i in range(20)]
CONTEXT_LEN = 256

torch.manual_seed(42)
start_time = time.time()
print(f"Device: {DEVICE}   Learning rate: {LEARNING_RATE}")

# Load training data
df = pd.read_csv(TRAIN_FILE).head(TRAIN_ROWS)
x = torch.tensor(df[X_COLS].to_numpy("float32"))
y = torch.tensor(df[Y_COLS].to_numpy("float32"))

# Full fine-tune: no LoRA, every weight trains
model = load_transformers_model(DEFAULT_MODEL_ID, DEVICE, "float32")
trainable = [p for p in model.parameters() if p.requires_grad]
print(f"Trainable parameters: {sum(p.numel() for p in trainable):,}")
optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=0.01)

model.train()
for epoch in range(1, EPOCHS + 1):
    order = torch.randperm(len(x))
    losses = []
    for start in range(0, len(x), BATCH_SIZE):
        batch = order[start:start + BATCH_SIZE]
        output = model(past_values=[row.to(DEVICE) for row in x[batch]],
                       future_values=y[batch].to(DEVICE),
                       forecast_context_len=CONTEXT_LEN)
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad()
        losses.append(output.loss.item())
    print(f"Epoch {epoch}/{EPOCHS}  train_loss={np.mean(losses):.6f}  ({time.time() - start_time:.0f}s)")
model.eval()

# Predict each test coin and save
for coin in TEST_COINS:
    test_df = pd.read_csv(DATA / f"{coin} Historical Data.csv").head(TEST_ROWS)
    preds = predict_with_model(model, test_df[X_COLS].to_numpy("float32"), 20,
                               250, CONTEXT_LEN, DEVICE)
    pd.DataFrame(preds, columns=Y_COLS).to_csv(OUT / f"{coin}_full-finetune-lr1e-5.csv", index=False)
    print(f"  {coin}: predictions saved")

print(f"DONE in {time.time() - start_time:.0f}s on {DEVICE}")
