"""
ONE-CLICK LAUNCHER: TIMESTRAL (MISTRAL) ZERO-SHOT  (press Run in VS Code on this file)

  1. Installs Timestral with uv (first time only; downloads the 837 MB model from Hugging Face once)
  2. Runs Timestral-209M zero-shot on all datasets, twice, on the CPU:
       plain                    -> outputs/all_datasets/timestral/zero_shot/
       standardized per window  -> outputs/all_datasets/timestral/zero_shot_standardized/
         (the standardized run matches Standard Chartered's predict_standardized.py)
  3. Scores everything with Standard Chartered's MASE and prints the comparison

Keeps the Mac awake while running (closing the lid still pauses it). Safe to stop and press Run
again: finished datasets are skipped. Full output: outputs/all_datasets/timestral/console.log
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
FOLDER = PROJECT / "timestral"
OUT = PROJECT / "outputs" / "all_datasets" / "timestral"
N_DATASETS = 73

uv = [shutil.which("uv")] if shutil.which("uv") else [sys.executable, "-m", "uv"]
if not shutil.which("uv"):
    subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=False)

print("Installing Timestral...", flush=True)
subprocess.run(uv + ["sync"], cwd=FOLDER, check=True)
OUT.mkdir(parents=True, exist_ok=True)


def done(method):
    folder = OUT / method
    return len(list(folder.glob("*/*.csv"))) if folder.exists() else 0


for standardize, method in [("0", "zero_shot"), ("1", "zero_shot_standardized")]:
    print(f"\nRunning Timestral {method}...", flush=True)
    env = {**os.environ, "STANDARDIZE": standardize, "ZERO_SHOT_ONLY": "1"}
    with open(OUT / "console.log", "a") as console:
        proc = subprocess.Popen(["caffeinate", "-i"] + uv + ["run", "python", "-u", "timestral_all_datasets.py"],
                                cwd=FOLDER, stdout=console, stderr=subprocess.STDOUT, env=env)
        while proc.poll() is None:
            print(time.strftime("%H:%M"), f"{method}: {done(method)}/{N_DATASETS}", flush=True)
            time.sleep(30)
    print(f"{method}: {done(method)}/{N_DATASETS} (exit {proc.returncode})", flush=True)

print("\nScoring with Standard Chartered's MASE...", flush=True)
subprocess.run(uv + ["run", "python", "-u", str(PROJECT / "experiments" / "score_all_datasets.py")], cwd=FOLDER)
print("\nDONE. Tell Claude it finished, so the charts can be redrawn with Timestral.")
