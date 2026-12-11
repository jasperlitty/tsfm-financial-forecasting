"""
MOIRAI 2.0 ZERO-SHOT ON OUR 73 DATASETS (matches Standard Chartered's predict_standardized.py)

Same model and settings as their sample code:
  - Salesforce/moirai-2.0-R-small, context 250, horizon 20, target_dim 1, no covariates
  - each 250-day window is z-scored before the model and the forecast is turned back after
    (StandardScaler per window, see experiments/standardize.py)
  - point forecast = the 0.5 quantile (median)
  - CPU (Moirai 2.0 does not support the Mac GPU / MPS)
Runs through the shared loop, so it uses the same 60 test windows as the other models.

Predictions: outputs/all_datasets/moirai/zero_shot_standardized/<category>/<name>.csv

Run from inside the moirai folder:
    uv run python moirai_all_datasets.py
"""

import os
os.environ.setdefault("STANDARDIZE", "1")      # their pipeline always standardizes
os.environ.setdefault("ZERO_SHOT_ONLY", "1")   # their sample code is zero-shot only

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import numpy as np
from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

from all_datasets_runner import run_all

MODEL_ID = "Salesforce/moirai-2.0-R-small"
LOOKBACK, HORIZON, BATCH_SIZE = 250, 20, 32
DEVICE = "cpu"


def load_model():
    model = Moirai2Forecast(module=Moirai2Module.from_pretrained(MODEL_ID), prediction_length=HORIZON,
                            context_length=LOOKBACK, target_dim=1, feat_dynamic_real_dim=0,
                            past_feat_dynamic_real_dim=0)
    return model.to(DEVICE).eval()


def finetune(model, method, x, y, lr):
    raise NotImplementedError("Moirai is run zero-shot only, as in Standard Chartered's sample code.")


def predict(model, contexts):
    levels = np.asarray(model.module.quantile_levels, dtype=np.float32)
    median = int(np.flatnonzero(np.isclose(levels, 0.5))[0])
    out = []
    for start in range(0, len(contexts), BATCH_SIZE):
        batch = contexts[start:start + BATCH_SIZE]
        raw = np.asarray(model.predict(list(batch)), dtype=np.float32)
        if raw.ndim == 4:                       # (batch, Q, horizon, 1) -> (batch, Q, horizon)
            raw = raw[..., 0]
        if raw.shape != (len(batch), len(levels), HORIZON):
            raise ValueError(f"Unexpected Moirai prediction shape: {raw.shape}")
        out.append(raw[:, median, :])
    return np.concatenate(out).astype(np.float32)


if __name__ == "__main__":
    run_all("moirai", load_model, finetune, predict, DEVICE)
