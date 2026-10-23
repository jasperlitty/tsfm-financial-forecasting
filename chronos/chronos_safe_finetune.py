"""
SAFE FINE-TUNING FOR CHRONOS-2 (see experiments/safe_finetune.py for the method)

Uses the Chronos code in chronos_all_datasets.py.
Learning rates: LoRA 1e-5 / 1e-4 / 1e-3, full 1e-6 / 1e-5 / 1e-4
(Chronos-2's own defaults are 1e-6 for full fine-tuning and about 1e-5 for LoRA).

Run from inside the chronos folder (peft is needed for LoRA):
    uv run --with peft==0.19.1 python chronos_safe_finetune.py
"""

from chronos_all_datasets import DEVICE, finetune, load_model, predict
from safe_finetune import run_safe

GRID = {"lora": [1e-5, 1e-4, 1e-3], "full": [1e-6, 1e-5, 1e-4]}

if __name__ == "__main__":
    run_safe("chronos", load_model, finetune, predict, GRID, DEVICE)
