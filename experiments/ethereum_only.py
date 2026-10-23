"""
ETHEREUM ONLY — zero-shot vs. LoRA vs. full fine-tune, all on Lag-Llama.

Simple version: split Ethereum's own data into a training chunk and a
separate, later testing chunk (so the model isn't tested on the exact
rows it trained on). Run all 3 approaches, compare against a naive
"assume nothing changes" baseline.

Run it with:
    python ethereum_only.py
"""

import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

LAG_LLAMA_DIR = Path("/Users/jasperlin/Downloads/model_experiment/lag-llama")
DATA_FILE = Path("/Users/jasperlin/Downloads/model_experiment/datasets/Crypto/Ethereum Historical Data.csv")
OUTPUT_DIR = Path("/Users/jasperlin/Downloads/model_experiment/outputs/ethereum_only")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PYTHON = LAG_LLAMA_DIR / ".venv" / "bin" / "python"

TRAIN_ROWS = 500     # train on the first 500 rows
TEST_START = 600     # leave a gap, then test on rows 600-700
TEST_ROWS = 100
FORECAST_DAYS = 20

# Build a small test-only CSV so the test set is clearly separate from training
full_df = pd.read_csv(DATA_FILE)
test_df = full_df.iloc[TEST_START:TEST_START + TEST_ROWS].reset_index(drop=True)
TEST_FILE = OUTPUT_DIR / "ethereum_test_slice.csv"
test_df.to_csv(TEST_FILE, index=False)


def run(cmd):
    print("\n>>>", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True, cwd=LAG_LLAMA_DIR)


def score(pred_csv):
    y_cols = [f"Y_{i}" for i in range(FORECAST_DAYS)]
    y_true = test_df[y_cols].to_numpy()
    y_pred = pd.read_csv(pred_csv)[y_cols].to_numpy()
    return float(np.mean((y_true - y_pred) ** 2))


# --- Naive baseline: just guess "nothing changes" ---
y_cols = [f"Y_{i}" for i in range(FORECAST_DAYS)]
naive_mse = float(np.mean(test_df[y_cols].to_numpy() ** 2))

# --- 1. Zero-shot: pretrained model, no training at all ---
zeroshot_out = OUTPUT_DIR / "zero_shot.csv"
run([str(PYTHON), "-u", "predict.py",
     "--input-csv", str(TEST_FILE),
     "--num-samples", "10",
     "--output-dir", str(OUTPUT_DIR),
     "--output-path", str(zeroshot_out)])
zeroshot_mse = score(zeroshot_out)

# --- 2. LoRA fine-tune: cheap, trains ~2% of the model ---
run([str(PYTHON), "-u", "finetune.py",
     "--train-csv", str(DATA_FILE),
     "--test-csv", str(TEST_FILE),
     "--limit-train", str(TRAIN_ROWS),
     "--max-epochs", "3",
     "--num-samples", "10",
     "--output-dir", str(OUTPUT_DIR),
     "--run-name", "ethereum_only_lora"])
lora_out = OUTPUT_DIR / "ethereum_test_slice_lag-llama_few-shot.csv"
lora_mse = score(lora_out)

# --- 3. Full fine-tune: expensive, trains 100% of the model ---
run([str(PYTHON), "-u", "finetune_full.py",
     "--train-csv", str(DATA_FILE),
     "--test-csv", str(TEST_FILE),
     "--limit-train", str(TRAIN_ROWS),
     "--max-epochs", "3",
     "--num-samples", "10",
     "--output-dir", str(OUTPUT_DIR),
     "--run-name", "ethereum_only_full"])
full_out = OUTPUT_DIR / "ethereum_test_slice_lag-llama_full-finetune.csv"
full_mse = score(full_out)

# --- Print the final comparison ---
print("\n" + "=" * 50)
print("ETHEREUM RESULTS — Lag-Llama, 3 approaches")
print("=" * 50)
print(f"Naive (predict zero return):  MSE = {naive_mse:.6f}")
print(f"Zero-shot:                    MSE = {zeroshot_mse:.6f}")
print(f"LoRA fine-tune:                MSE = {lora_mse:.6f}")
print(f"Full fine-tune:                MSE = {full_mse:.6f}")

pd.DataFrame([{
    "naive": naive_mse,
    "zero_shot": zeroshot_mse,
    "lora": lora_mse,
    "full_finetune": full_mse,
}]).to_csv(OUTPUT_DIR / "results.csv", index=False)
print(f"\nSaved to: {OUTPUT_DIR / 'results.csv'}")
