"""
SAFE FINE-TUNING FOR LAG-LLAMA (see experiments/safe_finetune.py for the method)

Uses the fixed Lag-Llama code in lag_llama_all_datasets.py (forecasts start after the history).
Learning rates: LoRA 1e-4 / 1e-3 / 1e-2, full 1e-5 / 1e-4 / 1e-3
(Lag-Llama's README suggests trying learning rates between 1e-2 and 1e-4).

Run from inside the lag-llama folder:
    uv run python lag_llama_safe_finetune.py
"""

from lag_llama_all_datasets import DEVICE, finetune, load_model, predict
from safe_finetune import run_safe

GRID = {"lora": [1e-4, 1e-3, 1e-2], "full": [1e-5, 1e-4, 1e-3]}

if __name__ == "__main__":
    run_safe("lag-llama", load_model, finetune, predict, GRID, DEVICE)
