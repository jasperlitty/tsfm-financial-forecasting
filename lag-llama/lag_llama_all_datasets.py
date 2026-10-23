"""
LAG-LLAMA ON ALL 73 DATASETS - FIXED VERSION  (zero-shot, LoRA 5%/10%, full fine-tune 5%/10%)

Why this file exists:
  Liu Yang's predict.py / finetune.py (and my finetune_full.py, copied from it) predict with
  GluonTS make_evaluation_predictions(). That function cuts the last 20 values off each input
  series and forecasts THOSE. Because only the 32-day context was passed in, Lag-Llama was
  "forecasting" days 13-32 of the history it was given (using just 12 days of input),
  not the next 20 days. Every earlier Lag-Llama result has this problem.

What this file does instead:
  - passes all 250 days of history (context length is still 32; the extra history feeds
    Lag-Llama's lag features), and
  - calls the predictor directly, so the 20-day forecast starts right after the history.
Training is unchanged: Liu Yang's estimator + LoRA setup (create_lag_llama_estimator,
attach_lora), 3 epochs, batch 64, seed 42. Uses the shared loop in
experiments/all_datasets_runner.py (LoRA lr 1e-3, full lr 1e-5, same as the other models).
Predictions go to outputs/all_datasets/lag-llama/.

Run from inside the lag-llama folder:
    uv run python lag_llama_all_datasets.py
"""

import os
import sys
import warnings
from math import ceil
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))
warnings.filterwarnings("ignore")

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from gluonts.dataset.common import ListDataset
from gluonts.dataset.field_names import FieldName

from predict import CKPT_PATH, DATA_FREQ           # importing predict also applies the GluonTS compatibility patches
from finetune import attach_lora, create_lag_llama_estimator
from all_datasets_runner import BATCH_SIZE, EPOCHS, SEED, run_all

DEVICE = "cpu"
CONTEXT_LENGTH = 32        # Lag-Llama's native context length
NUM_SAMPLES = 20           # forecast = median of 20 samples
START = pd.Period("2026-01-01", freq=DATA_FREQ)


def to_dataset(rows):
    return ListDataset([{FieldName.START: START, FieldName.TARGET: row, FieldName.ITEM_ID: f"s{i}"}
                        for i, row in enumerate(rows)], freq=DATA_FREQ)


def new_model(lr=1e-3, train_rows=BATCH_SIZE):
    estimator = create_lag_llama_estimator(CKPT_PATH, 20, CONTEXT_LENGTH, BATCH_SIZE, NUM_SAMPLES, lr,
                                           max(1, ceil(train_rows / BATCH_SIZE)), DEVICE)
    return estimator, estimator.create_lightning_module()


def load_model():
    return new_model()


def finetune(model, method, x, y, lr, epochs=EPOCHS):
    pl.seed_everything(SEED, verbose=False)
    estimator, module = new_model(lr, len(x))          # fresh estimator so the learning rate is right
    if method == "lora":
        module = attach_lora(module, lora_r=8, lora_alpha=16, lora_dropout=0.05)
    train_ds = to_dataset(np.concatenate([x, y], axis=1))   # 250 days history + 20 days target
    transformed = estimator.create_transformation().apply(train_ds, is_train=True)
    loader = estimator.create_training_data_loader(transformed, module, shuffle_buffer_length=None)
    trainer = pl.Trainer(max_epochs=epochs, accelerator="cpu", devices=1, logger=False,
                         enable_checkpointing=False, enable_model_summary=False, enable_progress_bar=False)
    trainer.fit(module, train_dataloaders=loader)
    return estimator, module


def predict(model, contexts):
    pl.seed_everything(SEED, verbose=False)
    estimator, module = model
    predictor = estimator.create_predictor(estimator.create_transformation(), module)
    forecasts = list(predictor.predict(to_dataset(contexts), num_samples=NUM_SAMPLES))
    return np.stack([f.median[:20] for f in forecasts]).astype(np.float32)


if __name__ == "__main__":
    run_all("lag-llama", load_model, finetune, predict, DEVICE)
