"""
TIMESTRAL (Mistral): PROBABILISTIC FORECASTS, zero-shot only (public code can't fine-tune).
Settings and layout: see experiments/probabilistic.py.
Run from inside the timestral folder:   uv run python timestral_probabilistic.py
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import numpy as np

from probabilistic import HORIZON, interpolate_levels, run_prob
from timestral_all_datasets import BATCH_SIZE, DEVICE, finetune, load_model


def predict_quantiles(model, contexts):
    out = []
    for start in range(0, len(contexts), BATCH_SIZE):
        batch = np.asarray(contexts[start:start + BATCH_SIZE], dtype=np.float32)
        f = model.forecast(batch, prediction_length=HORIZON)                    # quantiles (B, 1, H, Q)
        q = f.quantiles.detach().cpu().numpy()[:, 0].transpose(0, 2, 1)          # (B, Q, H)
        out.append(interpolate_levels(q, f.quantile_levels))
    return np.concatenate(out)


if __name__ == "__main__":
    run_prob("timestral", load_model, finetune, predict_quantiles, DEVICE, jobs=["zero_shot"])
