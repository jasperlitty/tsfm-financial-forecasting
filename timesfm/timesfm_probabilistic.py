"""
TIMESFM 2.5: PROBABILISTIC FORECASTS (9 quantiles) for zero-shot and full fine-tune 5%.
Settings and layout: see experiments/probabilistic.py. Training is the same as the main run
(3 epochs, batch 64, lr 1e-5).
Run from inside the timesfm folder:   uv run python timesfm_probabilistic.py
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import numpy as np
import torch

from all_datasets_runner import train_loop
from probabilistic import HORIZON, interpolate_levels, run_prob
from timesfm_longer import CONTEXT_LEN, DEVICE, load_model, loss_fn


def finetune(model, method, x, y, lr):
    return train_loop(model, x, y, lr, loss_fn, DEVICE)


def predict_quantiles(model, contexts):
    model.eval()
    levels = list(model.config.quantiles)
    out = []
    with torch.no_grad():
        for row in contexts:
            o = model(past_values=[torch.tensor(row, dtype=torch.float32, device=DEVICE)],
                      forecast_context_len=CONTEXT_LEN)
            full = o.full_predictions[0, :HORIZON].float().cpu().numpy()       # (H, 1 + n_quantiles)
            out.append(full[:, -len(levels):].T)                                # (n_quantiles, H)
    return interpolate_levels(np.stack(out), levels)


if __name__ == "__main__":
    run_prob("timesfm", load_model, finetune, predict_quantiles, DEVICE)
