"""
TOTO: LONGER FINE-TUNING (more data, 400 / 1,000 updates, walk-forward test)
Settings and layout: see experiments/longer_finetune.py.

Run from inside the toto folder:
    uv run python toto_longer.py
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import torch

from finetune import attach_lora, compute_toto_loss
from longer_finetune import run_longer, train_steps
from predict import (DEFAULT_BATCH_SIZE, DEFAULT_DECODE_BLOCK_SIZE, DEFAULT_MODEL_ID,
                     DEFAULT_PATCH_SIZE, forecast_contexts, load_toto_model)
from toto2 import Toto2Model

Toto2Model.forecast = Toto2Model.forecast.__wrapped__     # so training gets gradients (see toto_all_datasets.py)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_model():
    return load_toto_model(DEFAULT_MODEL_ID, DEVICE, "float32")


def loss_fn(model, x, y):
    return compute_toto_loss(model, x, y, horizon=20, decode_block_size=DEFAULT_DECODE_BLOCK_SIZE,
                             patch_size=DEFAULT_PATCH_SIZE)


def finetune(model, method, x, y, lr, steps):
    if method == "lora":
        model, _ = attach_lora(model, lora_r=8, lora_alpha=16, lora_dropout=0.05)
    return train_steps(model, x, y, lr, loss_fn, DEVICE, steps)


def predict(model, contexts):
    return forecast_contexts(model, contexts, 20, DEFAULT_BATCH_SIZE, DEFAULT_DECODE_BLOCK_SIZE,
                             DEFAULT_PATCH_SIZE, DEVICE)


if __name__ == "__main__":
    run_longer("toto", load_model, finetune, predict, DEVICE)
