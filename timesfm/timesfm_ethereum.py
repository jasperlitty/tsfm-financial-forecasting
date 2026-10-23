"""
TIMESFM ETHEREUM EXPERIMENT

Train on Ethereum, test on the other 5 crypto coins.
Compares 4 things (MSE, lower = better):
  naive      -> guess 0% return every day
  zero-shot  -> TimesFM as-is, no training
  LoRA       -> TimesFM + small LoRA add-on trained on Ethereum
  full       -> every TimesFM weight trained on Ethereum

Same settings as the Lag-Llama run: 500 Ethereum training rows,
60 test rows per coin, 3 epochs, predict 20 days ahead.

Run from inside the timesfm folder:
    uv run python timesfm_ethereum.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Reuse Liu Yang's TimesFM helpers from finetune.py
from finetune import DEFAULT_MODEL_ID, attach_lora, load_transformers_model, predict_with_model

# ---------------- settings ----------------
PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "datasets" / "Crypto"
OUT = PROJECT / "outputs" / "timesfm_ethereum"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA / "Ethereum Historical Data.csv"
TEST_COINS = ["BNB", "Bitcoin", "Solana", "Tether", "XRP"]

TRAIN_ROWS = 500
TEST_ROWS = 60
EPOCHS = 3
LEARNING_RATE = 1e-3   # same as finetune.py
BATCH_SIZE = 64        # same as finetune.py
DEVICE = "cpu"         # "mps" is faster on a Mac if it works

X_COLS = [f"X_{i}" for i in range(250)]   # 250 days of history
Y_COLS = [f"Y_{i}" for i in range(20)]    # the real next 20 days
CONTEXT_LEN = 256   # TimesFM reads in chunks of 32 days, so 250 gets rounded up to 256

torch.manual_seed(42)


# ---------------- helpers ----------------
def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def train(model):
    """Train whatever weights are trainable (LoRA add-on only, or the whole model)."""
    df = pd.read_csv(TRAIN_FILE).head(TRAIN_ROWS)
    x = torch.tensor(df[X_COLS].to_numpy("float32"))
    y = torch.tensor(df[Y_COLS].to_numpy("float32"))

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable):,}")
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=0.01)

    model.train()
    for epoch in range(1, EPOCHS + 1):
        order = torch.randperm(len(x))
        losses = []
        for start in range(0, len(x), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            output = model(past_values=list(x[batch]), future_values=y[batch],
                           forecast_context_len=CONTEXT_LEN)
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad()
            losses.append(output.loss.item())
        print(f"Epoch {epoch}/{EPOCHS}  train_loss={np.mean(losses):.6f}")
    model.eval()
    return model


def test_on_all_coins(model, name):
    """Predict the next 20 days for every test coin and score with MSE."""
    scores = {}
    for coin, df in test_sets.items():
        preds = predict_with_model(model, df[X_COLS].to_numpy("float32"), 20,
                                   250, CONTEXT_LEN, DEVICE)
        pd.DataFrame(preds, columns=Y_COLS).to_csv(OUT / f"{coin}_{name}.csv", index=False)
        scores[coin] = mse(df[Y_COLS].to_numpy(), preds)
        print(f"  {coin}: {scores[coin]:.6f}")
    return scores


# ---------------- experiment ----------------
test_sets = {coin: pd.read_csv(DATA / f"{coin} Historical Data.csv").head(TEST_ROWS)
             for coin in TEST_COINS}
results = {}

print("\n=== Naive (guess 0) ===")
results["naive"] = {coin: mse(df[Y_COLS].to_numpy(), 0) for coin, df in test_sets.items()}

print("\n=== 1. Zero-shot ===")
model = load_transformers_model(DEFAULT_MODEL_ID, DEVICE, "float32")
results["zero_shot"] = test_on_all_coins(model, "zero-shot")

print("\n=== 2. LoRA fine-tune (trained on Ethereum) ===")
model = load_transformers_model(DEFAULT_MODEL_ID, DEVICE, "float32")
model = attach_lora(model, lora_r=8, lora_alpha=16, lora_dropout=0.05)   # same LoRA settings as finetune.py
model = train(model)
results["lora"] = test_on_all_coins(model, "lora")

print("\n=== 3. Full fine-tune (trained on Ethereum) ===")
model = load_transformers_model(DEFAULT_MODEL_ID, DEVICE, "float32")
model = train(model)   # no LoRA attached, so every weight trains
results["full_finetune"] = test_on_all_coins(model, "full-finetune")

# ---------------- summary ----------------
table = pd.DataFrame(results)
table.index.name = "coin"
table.loc["AVERAGE"] = table.mean()
table.to_csv(OUT / "results.csv")
print("\n=== TIMESFM RESULTS (MSE, lower is better) ===")
print(table.to_string(float_format="%.6f"))
print(f"\nSaved to: {OUT / 'results.csv'}")
