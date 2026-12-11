"""
CHRONOS-2: PROBABILISTIC FORECASTS (9 quantiles) for zero-shot and full fine-tune 5%.
Settings and layout: see experiments/probabilistic.py.
Run from inside the chronos folder:   uv run --with peft==0.19.1 python chronos_probabilistic.py
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import numpy as np

from chronos_all_datasets import DEVICE, finetune, load_model
from predict import contexts_to_chronos_df
from probabilistic import HORIZON, LEVELS, run_prob


def predict_quantiles(pipeline, contexts, batch_size=128):
    out = []
    for start in range(0, len(contexts), batch_size):
        batch = contexts[start:start + batch_size]
        df = pipeline.predict_df(contexts_to_chronos_df(batch), prediction_length=HORIZON,
                                 quantile_levels=[float(l) for l in LEVELS], id_column="id",
                                 timestamp_column="timestamp", target="target").sort_values(["id", "timestamp"])
        cols = [str(float(l)) for l in LEVELS]
        q = np.stack([df[c].to_numpy(np.float32).reshape(len(batch), HORIZON) for c in cols], axis=1)
        out.append(q)
    return np.concatenate(out)


if __name__ == "__main__":
    run_prob("chronos", load_model, finetune, predict_quantiles, DEVICE)
