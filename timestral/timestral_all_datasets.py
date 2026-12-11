"""
TIMESTRAL (MISTRAL) ZERO-SHOT ON OUR DATASETS

First step of the Mistral collaboration plan: run Timestral-209M as-is on the same test windows
as the other models, and score it with Standard Chartered's MASE.

  - model: mistralai/Timestral-209M (default settings: median of 21 quantiles, symmetric averaging)
  - context: the 250-day window, horizon: 20 days
  - STANDARDIZE=1 z-scores each window first, like Standard Chartered's predict_standardized.py
    (the launcher runs both: plain and standardized)
  - CPU by default (Timestral is built to run on CPU; set TIMESTRAL_DEVICE=cuda on a GPU machine)

Predictions: outputs/all_datasets/timestral/zero_shot[_standardized]/<category>/<name>.csv

Run from inside the timestral folder:
    uv run python timestral_all_datasets.py
"""

import os
os.environ.setdefault("ZERO_SHOT_ONLY", "1")   # Timestral's public code is forecasting only

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import numpy as np
from timestral import TimestralForecaster

from all_datasets_runner import run_all

MODEL_ID = os.environ.get("TIMESTRAL_MODEL_ID", "mistralai/Timestral-209M")
DEVICE = os.environ.get("TIMESTRAL_DEVICE", "cpu")
HORIZON, BATCH_SIZE = 20, 64


def load_model():
    return TimestralForecaster.from_pretrained(MODEL_ID, device=DEVICE)


def finetune(model, method, x, y, lr):
    raise NotImplementedError("Timestral fine-tuning is through Mistral Forge; this runner is zero-shot.")


def predict(model, contexts):
    out = []
    for start in range(0, len(contexts), BATCH_SIZE):
        batch = np.asarray(contexts[start:start + BATCH_SIZE], dtype=np.float32)   # (B, 250)
        median = model.forecast(batch, prediction_length=HORIZON).median           # (B, 1, 20)
        out.append(median.detach().cpu().numpy().reshape(len(batch), HORIZON))
    return np.concatenate(out).astype(np.float32)


if __name__ == "__main__":
    run_all("timestral", load_model, finetune, predict, DEVICE)
