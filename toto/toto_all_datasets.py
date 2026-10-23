"""
TOTO ON ALL 73 DATASETS  (zero-shot, LoRA 5%/10%, full fine-tune 5%/10%)

Uses Liu Yang's Toto helpers (load_toto_model, attach_lora, compute_toto_loss, forecast_contexts)
and the shared loop in experiments/all_datasets_runner.py (3 epochs, batch 64,
LoRA lr 1e-3, full lr 1e-5). Predictions go to outputs/all_datasets/toto/.

Run from inside the toto folder:
    uv run python toto_all_datasets.py
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import torch

from all_datasets_runner import run_all, train_loop
from finetune import attach_lora, compute_toto_loss
from predict import (DEFAULT_BATCH_SIZE, DEFAULT_DECODE_BLOCK_SIZE, DEFAULT_MODEL_ID,
                     DEFAULT_PATCH_SIZE, forecast_contexts, load_toto_model)
from toto2 import Toto2Model

# Toto's forecast() is wrapped in torch.no_grad(), so Liu Yang's LoRA training through it
# gets no gradients ("returned a loss without gradients"). Use the unwrapped version so
# training works; predictions still run without gradients inside forecast_contexts().
Toto2Model.forecast = Toto2Model.forecast.__wrapped__

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_model():
    return load_toto_model(DEFAULT_MODEL_ID, DEVICE, "float32")


def loss_fn(model, x, y):
    return compute_toto_loss(model, x, y, horizon=20,
                             decode_block_size=DEFAULT_DECODE_BLOCK_SIZE, patch_size=DEFAULT_PATCH_SIZE)


def finetune(model, method, x, y, lr):
    if method == "lora":
        model, _ = attach_lora(model, lora_r=8, lora_alpha=16, lora_dropout=0.05)
    return train_loop(model, x, y, lr, loss_fn, DEVICE)


def predict(model, contexts):
    return forecast_contexts(model, contexts, 20, DEFAULT_BATCH_SIZE,
                             DEFAULT_DECODE_BLOCK_SIZE, DEFAULT_PATCH_SIZE, DEVICE)


run_all("toto", load_model, finetune, predict, DEVICE)
