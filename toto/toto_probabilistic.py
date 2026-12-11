"""
TOTO: PROBABILISTIC FORECASTS (its 9 quantiles, 0.1-0.9) for zero-shot and full fine-tune 5%.
Settings and layout: see experiments/probabilistic.py.
Run from inside the toto folder:   uv run python toto_probabilistic.py
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import numpy as np
import torch

from all_datasets_runner import train_loop
from finetune import compute_toto_loss
from predict import (DEFAULT_BATCH_SIZE, DEFAULT_DECODE_BLOCK_SIZE, DEFAULT_MODEL_ID, DEFAULT_PATCH_SIZE,
                     load_toto_model, make_toto_batch)
from probabilistic import HORIZON, run_prob
from toto2 import Toto2Model

Toto2Model.forecast = Toto2Model.forecast.__wrapped__     # same fix as toto_all_datasets.py (training needs gradients)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_model():
    return load_toto_model(DEFAULT_MODEL_ID, DEVICE, "float32")


def loss_fn(model, x, y):
    return compute_toto_loss(model, x, y, horizon=HORIZON, decode_block_size=DEFAULT_DECODE_BLOCK_SIZE,
                             patch_size=DEFAULT_PATCH_SIZE)


def finetune(model, method, x, y, lr):
    return train_loop(model, x, y, lr, loss_fn, DEVICE)


def predict_quantiles(model, contexts):
    model.eval()
    dtype = next(model.parameters()).dtype
    out = []
    with torch.no_grad():
        for start in range(0, len(contexts), DEFAULT_BATCH_SIZE):
            batch = contexts[start:start + DEFAULT_BATCH_SIZE]
            tb, missing = make_toto_batch(batch, device=DEVICE, dtype=dtype, patch_size=DEFAULT_PATCH_SIZE)
            q = model.forecast(tb, horizon=HORIZON, decode_block_size=DEFAULT_DECODE_BLOCK_SIZE,
                               has_missing_values=missing)                     # (9, B, 1, H)
            out.append(q[:, :, 0, :HORIZON].detach().float().cpu().numpy().transpose(1, 0, 2))
    return np.concatenate(out)


if __name__ == "__main__":
    run_prob("toto", load_model, finetune, predict_quantiles, DEVICE)
