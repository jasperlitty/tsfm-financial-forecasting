"""
CHRONOS-2 ON ALL 73 DATASETS  (zero-shot, LoRA 5%/10%, full fine-tune 5%/10%)

Zero-shot and prediction use Liu Yang's Chronos helpers (load_chronos2_model,
forecast_chronos2_contexts). Fine-tuning uses Chronos-2's own built-in fit()
(finetune_mode="lora" or "full"), with the same budget as the other models:
as many steps as 3 epochs at batch 64, LoRA lr 1e-3, full lr 1e-5.
Predictions go to outputs/all_datasets/chronos/.

Run from inside the chronos folder (peft is needed for LoRA):
    uv run --with peft==0.19.1 python chronos_all_datasets.py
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

from all_datasets_runner import BATCH_SIZE, EPOCHS, SEED, run_all, steps_for
from common import DEFAULT_MODEL_ID
from predict import forecast_chronos2_contexts, load_chronos2_model, resolve_model_id

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL_ID = resolve_model_id(DEFAULT_MODEL_ID)      # autogluon/chronos-2-small


def load_model():
    pipeline, _ = load_chronos2_model(MODEL_ID, DEVICE)
    return pipeline


def finetune(pipeline, method, x, y, lr, epochs=EPOCHS):
    series = [np.concatenate([a, b]) for a, b in zip(x, y)]   # each window: 250 days history + 20 days target
    # Chronos-2 training uses attention dropout, which the Mac GPU doesn't support,
    # so fine-tuning (and the prediction after it) runs on the CPU. Chronos-2-small is small enough.
    pipeline.model.to("cpu")
    tmp = tempfile.mkdtemp()
    try:
        return pipeline.fit(series, prediction_length=20, context_length=250,
                            finetune_mode=method, learning_rate=lr,
                            num_steps=steps_for(len(x), epochs), batch_size=BATCH_SIZE,
                            output_dir=tmp, optim="adamw_torch", seed=SEED)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def predict(pipeline, contexts):
    return forecast_chronos2_contexts(pipeline, contexts, 20, 128)


if __name__ == "__main__":
    run_all("chronos", load_model, finetune, predict, DEVICE)
