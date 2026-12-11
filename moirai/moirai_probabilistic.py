"""
MOIRAI 2.0: PROBABILISTIC FORECASTS, zero-shot with per-window standardization
(as in Standard Chartered's sample code). Also saves the median as Moirai's point forecast
(outputs/all_datasets/moirai/zero_shot_standardized/), so Moirai appears in the MASE charts.
Settings and layout: see experiments/probabilistic.py.
Run from inside the moirai folder:   uv run python moirai_probabilistic.py
"""
import os
os.environ.setdefault("STANDARDIZE", "1")
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import numpy as np

from moirai_all_datasets import BATCH_SIZE, DEVICE, HORIZON, finetune, load_model
from probabilistic import interpolate_levels, run_prob


def predict_quantiles(model, contexts):
    levels = np.asarray(model.module.quantile_levels, dtype=np.float32)
    out = []
    for start in range(0, len(contexts), BATCH_SIZE):
        batch = contexts[start:start + BATCH_SIZE]
        raw = np.asarray(model.predict(list(batch)), dtype=np.float32)
        if raw.ndim == 4:
            raw = raw[..., 0]
        if raw.shape != (len(batch), len(levels), HORIZON):
            raise ValueError(f"Unexpected Moirai prediction shape: {raw.shape}")
        out.append(interpolate_levels(raw, levels))
    return np.concatenate(out)


if __name__ == "__main__":
    run_prob("moirai", load_model, finetune, predict_quantiles, DEVICE, jobs=["zero_shot"])
