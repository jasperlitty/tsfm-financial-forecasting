"""
TIMESFM 2.5: LONGER FINE-TUNING (more data, 400 / 1,000 updates, walk-forward test)
Settings and layout: see experiments/longer_finetune.py.

Run from inside the timesfm folder:
    uv run python timesfm_longer.py
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import torch

from finetune import DEFAULT_MODEL_ID, attach_lora, load_transformers_model, predict_with_model
from longer_finetune import run_longer, train_steps

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL_ID = os.environ.get("TIMESFM_MODEL_ID", DEFAULT_MODEL_ID)
CONTEXT_LEN = 256


def load_model():
    return load_transformers_model(MODEL_ID, DEVICE, "float32")


def loss_fn(model, x, y):
    return model(past_values=list(x), future_values=y, forecast_context_len=CONTEXT_LEN).loss


def finetune(model, method, x, y, lr, steps):
    if method == "lora":
        model = attach_lora(model, lora_r=8, lora_alpha=16, lora_dropout=0.05)
    return train_steps(model, x, y, lr, loss_fn, DEVICE, steps)


def predict(model, contexts):
    with torch.no_grad():
        return predict_with_model(model, contexts, 20, 250, CONTEXT_LEN, DEVICE)


if __name__ == "__main__":
    run_longer("timesfm", load_model, finetune, predict, DEVICE)
