"""
SUNDIAL: PROBABILISTIC FORECASTS for zero-shot and full fine-tune 5%.
100 sample paths per 20-day forecast -> 9 quantiles. Settings and layout: see experiments/probabilistic.py.
Run from inside the sundial folder:   uv run python sundial_probabilistic.py
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import numpy as np
import torch

from all_datasets_runner import train_loop
from finetune import compute_sundial_loss
from predict import DEFAULT_BATCH_SIZE, DEFAULT_MODEL_ID, load_sundial_model
from probabilistic import HORIZON, NUM_SAMPLES, run_prob, samples_to_quantiles

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_model():
    return load_sundial_model(DEFAULT_MODEL_ID, DEVICE, "float32")


def finetune(model, method, x, y, lr):
    return train_loop(model, x, y, lr, compute_sundial_loss, DEVICE)


def to_samples(values, b):
    """Sundial output -> (B, S, H)."""
    v = values.detach().float().cpu().numpy()
    if v.ndim == 2:                                   # (B*S, T)
        v = v.reshape(b, -1, v.shape[-1])
    if v.shape[0] != b:
        raise ValueError(f"Unexpected Sundial output shape: {v.shape}")
    if v.shape[1] != NUM_SAMPLES and v.shape[2] == NUM_SAMPLES:
        v = v.transpose(0, 2, 1)
    return v[:, :, -HORIZON:]


def predict_quantiles(model, contexts):
    torch.manual_seed(42)
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(contexts), DEFAULT_BATCH_SIZE):
            batch = contexts[start:start + DEFAULT_BATCH_SIZE]
            g = model.generate(torch.tensor(batch, dtype=torch.float32, device=DEVICE),
                               max_new_tokens=HORIZON, num_samples=NUM_SAMPLES)
            out.append(samples_to_quantiles(to_samples(g, len(batch))))
    return np.concatenate(out)


if __name__ == "__main__":
    run_prob("sundial", load_model, finetune, predict_quantiles, DEVICE)
