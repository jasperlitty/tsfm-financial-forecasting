"""
SUNDIAL: LONGER FINE-TUNING (more data, 400 / 1,000 updates, walk-forward test)
Settings and layout: see experiments/longer_finetune.py.

Run from inside the sundial folder:
    uv run python sundial_longer.py
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import torch

from finetune import attach_lora, compute_sundial_loss
from longer_finetune import run_longer, train_steps
from predict import (DEFAULT_BATCH_SIZE, DEFAULT_MODEL_ID, DEFAULT_NUM_SAMPLES,
                     forecast_contexts, load_sundial_model)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_model():
    return load_sundial_model(DEFAULT_MODEL_ID, DEVICE, "float32")


def finetune(model, method, x, y, lr, steps):
    if method == "lora":
        model = attach_lora(model, lora_r=8, lora_alpha=16, lora_dropout=0.05)
    return train_steps(model, x, y, lr, compute_sundial_loss, DEVICE, steps)


def predict(model, contexts):
    return forecast_contexts(model, contexts, 20, DEFAULT_NUM_SAMPLES, DEFAULT_BATCH_SIZE, DEVICE)


if __name__ == "__main__":
    run_longer("sundial", load_model, finetune, predict, DEVICE)
