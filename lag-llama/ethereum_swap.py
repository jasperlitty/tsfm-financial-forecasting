"""
ETHEREUM SWAP EXPERIMENT — this is the CURRENT / ACTIVE experiment.

Per the scientists' instruction: fine-tune on Ethereum, test on the rest
of the Crypto coins (Bitcoin, BNB, Solana, Tether, XRP).

All previous work (Bitcoin-based flagship run, the 8-category sweep,
the context-length test) has been moved into outputs/previous_experiments/
so it doesn't get mixed up with this new run.

Results from THIS script go into: outputs/ethereum_swap_experiment/
"""

import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

LAG_LLAMA_DIR = Path(__file__).resolve().parent
PROJECT_DIR = LAG_LLAMA_DIR.parent
DATASETS_DIR = PROJECT_DIR / "datasets" / "Crypto"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "ethereum_swap_experiment"   # <-- new, dedicated folder
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PYTHON = LAG_LLAMA_DIR / ".venv" / "bin" / "python"

TRAIN_FILE = DATASETS_DIR / "Ethereum Historical Data.csv"
TEST_FILES = [f for f in sorted(DATASETS_DIR.glob("*.csv")) if f.name != TRAIN_FILE.name]

ROWS_TO_TRAIN_ON = 500
ROWS_TO_TEST_ON = 60
FORECAST_DAYS = 20
EPOCHS = 3


def run(cmd):
    print("\n>>>", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True, cwd=LAG_LLAMA_DIR)


def score(true_csv, pred_csv, n_rows):
    y_cols = [f"Y_{i}" for i in range(FORECAST_DAYS)]
    y_true = pd.read_csv(true_csv).head(n_rows)[y_cols].to_numpy()
    y_pred = pd.read_csv(pred_csv)[y_cols].to_numpy()
    return float(np.mean((y_true - y_pred) ** 2))


def naive_score(true_csv, n_rows):
    y_cols = [f"Y_{i}" for i in range(FORECAST_DAYS)]
    y_true = pd.read_csv(true_csv).head(n_rows)[y_cols].to_numpy()
    return float(np.mean(y_true ** 2))


results = []
print(f"Training file: {TRAIN_FILE.name}")
print(f"Test files: {[f.name for f in TEST_FILES]}")

import sys
ONLY_COIN = sys.argv[1] if len(sys.argv) > 1 else None
SELECTED = [f for f in TEST_FILES if ONLY_COIN is None or ONLY_COIN.lower() in f.stem.lower()]
for test_file in SELECTED:
    coin = test_file.stem
    print(f"\n{'='*60}\nTEST COIN: {coin}\n{'='*60}")

    zs_out = OUTPUT_DIR / f"{coin}_zero-shot.csv"
    run([str(PYTHON), "-u", "predict.py",
         "--input-csv", str(test_file), "--limit", str(ROWS_TO_TEST_ON),
         "--output-dir", str(OUTPUT_DIR), "--output-path", str(zs_out), "--num-samples", "10"])

    run_name = f"eth_to_{coin}_lora"
    run([str(PYTHON), "-u", "finetune.py",
         "--train-csv", str(TRAIN_FILE), "--test-csv", str(test_file),
         "--limit-train", str(ROWS_TO_TRAIN_ON), "--limit-test", str(ROWS_TO_TEST_ON),
         "--max-epochs", str(EPOCHS), "--output-dir", str(OUTPUT_DIR), "--run-name", run_name])
    lora_out = OUTPUT_DIR / f"{coin}_lag-llama_few-shot.csv"

    run_name_full = f"eth_to_{coin}_full"
    run([str(PYTHON), "-u", "finetune_full.py",
         "--train-csv", str(TRAIN_FILE), "--test-csv", str(test_file),
         "--limit-train", str(ROWS_TO_TRAIN_ON), "--limit-test", str(ROWS_TO_TEST_ON),
         "--max-epochs", str(EPOCHS), "--output-dir", str(OUTPUT_DIR), "--run-name", run_name_full])
    full_out = OUTPUT_DIR / f"{coin}_lag-llama_full-finetune.csv"

    naive_mse = naive_score(test_file, ROWS_TO_TEST_ON)
    zs_mse = score(test_file, zs_out, ROWS_TO_TEST_ON)
    lora_mse = score(test_file, lora_out, ROWS_TO_TEST_ON)
    full_mse = score(test_file, full_out, ROWS_TO_TEST_ON)

    print(f"\n{coin}: naive={naive_mse:.6f} zeroshot={zs_mse:.6f} lora={lora_mse:.6f} full={full_mse:.6f}")
    results.append({"coin": coin, "naive": naive_mse, "zero_shot": zs_mse, "lora": lora_mse, "full_finetune": full_mse})

summary_path = OUTPUT_DIR / "ethereum_swap_summary.csv"
new_df = pd.DataFrame(results)
if summary_path.exists():
    existing_df = pd.read_csv(summary_path)
    existing_df = existing_df[~existing_df["coin"].isin(new_df["coin"])]  # replace if rerun
    combined_df = pd.concat([existing_df, new_df], ignore_index=True)
else:
    combined_df = new_df
combined_df.to_csv(summary_path, index=False)

print("\n\n=== SUMMARY SO FAR ===")
print(combined_df.to_string(index=False))
if len(combined_df) > 0:
    print(f"\nNaive avg:  {combined_df['naive'].mean():.6f}")
    print(f"Zero-shot avg: {combined_df['zero_shot'].mean():.6f}")
    print(f"LoRA avg: {combined_df['lora'].mean():.6f}")
    print(f"Full fine-tune avg: {combined_df['full_finetune'].mean():.6f}")
