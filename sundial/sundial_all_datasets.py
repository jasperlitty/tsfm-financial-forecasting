"""
SUNDIAL ON ALL 73 DATASETS  (zero-shot, LoRA 5%/10%, full fine-tune 5%/10%)

Uses Liu Yang's Sundial helpers (load_sundial_model, attach_lora, compute_sundial_loss,
forecast_contexts with 100 samples) and the shared loop in experiments/all_datasets_runner.py
(3 epochs, batch 64, LoRA lr 1e-3, full lr 1e-5). Predictions go to outputs/all_datasets/sundial/.

Run from inside the sundial folder:
    uv run python sundial_all_datasets.py
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import torch

from all_datasets_runner import run_all, train_loop
from finetune import attach_lora, compute_sundial_loss
from predict import (DEFAULT_BATCH_SIZE, DEFAULT_MODEL_ID, DEFAULT_NUM_SAMPLES,
                     forecast_contexts, load_sundial_model)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_model():
    return load_sundial_model(DEFAULT_MODEL_ID, DEVICE, "float32")


def finetune(model, method, x, y, lr):
    if method == "lora":
        model = attach_lora(model, lora_r=8, lora_alpha=16, lora_dropout=0.05)
    return train_loop(model, x, y, lr, compute_sundial_loss, DEVICE)


def predict(model, contexts):
    return forecast_contexts(model, contexts, 20, DEFAULT_NUM_SAMPLES, DEFAULT_BATCH_SIZE, DEVICE)


run_all("sundial", load_model, finetune, predict, DEVICE)
