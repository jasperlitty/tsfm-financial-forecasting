"""
LAG-LLAMA: PROBABILISTIC FORECASTS for zero-shot and full fine-tune 5%.
100 sample paths per 20-day forecast (was 20) -> 9 quantiles. Uses the fixed predictor from
lag_llama_all_datasets.py (all 250 days of history, forecast starts right after it).
Settings and layout: see experiments/probabilistic.py.
Run from inside the lag-llama folder:   uv run python lag_llama_probabilistic.py
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import lightning.pytorch as pl
import numpy as np

import lag_llama_all_datasets as ll
from probabilistic import HORIZON, NUM_SAMPLES, run_prob, samples_to_quantiles

ll.NUM_SAMPLES = NUM_SAMPLES                     # 100 samples per forecast


def predict_quantiles(model, contexts):
    pl.seed_everything(ll.SEED, verbose=False)
    estimator, module = model
    predictor = estimator.create_predictor(estimator.create_transformation(), module)
    forecasts = list(predictor.predict(ll.to_dataset(contexts), num_samples=NUM_SAMPLES))
    return samples_to_quantiles(np.stack([f.samples[:, :HORIZON] for f in forecasts]))


if __name__ == "__main__":
    run_prob("lag-llama", ll.load_model, ll.finetune, predict_quantiles, ll.DEVICE)
