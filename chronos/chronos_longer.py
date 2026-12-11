"""
CHRONOS-2: LONGER FINE-TUNING (more data, 400 / 1,000 updates, walk-forward test)
Settings and layout: see experiments/longer_finetune.py.

Run from inside the chronos folder:
    uv run --with peft==0.19.1 python chronos_longer.py
"""

import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import numpy as np
import torch

from common import DEFAULT_MODEL_ID
from longer_finetune import BATCH_SIZE, SEED, run_longer
from predict import forecast_chronos2_contexts, load_chronos2_model, resolve_model_id

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL_ID = resolve_model_id(DEFAULT_MODEL_ID)


def load_model():
    pipeline, _ = load_chronos2_model(MODEL_ID, DEVICE)
    return pipeline


def finetune(pipeline, method, x, y, lr, steps):
    series = [np.concatenate([a, b]) for a, b in zip(x, y)]
    pipeline.model.to("cpu")      # Chronos-2 training needs attention dropout, which the Mac GPU lacks
    tmp = tempfile.mkdtemp()
    try:
        return pipeline.fit(series, prediction_length=20, context_length=250, finetune_mode=method,
                            learning_rate=lr, num_steps=steps, batch_size=BATCH_SIZE,
                            output_dir=tmp, optim="adamw_torch", seed=SEED)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def predict(pipeline, contexts):
    return forecast_chronos2_contexts(pipeline, contexts, 20, 128)


if __name__ == "__main__":
    run_longer("chronos", load_model, finetune, predict, DEVICE)
