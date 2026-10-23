"""
ONE-CLICK LAUNCHER FOR THE ALL-DATASETS EXPERIMENT (press Run in VS Code on this file)

  1. Installs the Lag-Llama and TimesFM packages with uv (first time only)
  2. Runs both experiments at the same time:
       Lag-Llama on the CPU   ->  lag-llama/run_all_datasets.py
       TimesFM on the GPU     ->  timesfm/timesfm_all_datasets.py
  3. Keeps the Mac awake while they run (closing the lid will still pause it)

Progress is printed every minute. Full output goes to
  outputs/all_datasets/lag-llama/console.log
  outputs/all_datasets/timesfm/console.log
Safe to stop and press Run again: finished runs are skipped.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Lag-Llama uses a Mac-specific environment folder (.venv-mac), so uv never touches the
# old .venv inside lag-llama, which was built on Linux and doesn't work on a Mac.
ENVS = {"lag-llama": {**os.environ, "UV_PROJECT_ENVIRONMENT": ".venv-mac"},
        "timesfm": dict(os.environ)}

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs" / "all_datasets"
TOTAL_PER_MODEL = 73 * 5

uv = [shutil.which("uv")] if shutil.which("uv") else [sys.executable, "-m", "uv"]
if not shutil.which("uv"):
    subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=False)

# 1. Install packages
for folder in ("lag-llama", "timesfm"):
    print(f"Installing packages for {folder}...", flush=True)
    subprocess.run(uv + ["sync"], cwd=PROJECT / folder, check=True, env=ENVS[folder])

# 2. Start both experiments in parallel (caffeinate keeps the Mac from sleeping)
jobs = {}
for folder, script, name in [("lag-llama", "run_all_datasets.py", "lag-llama"),
                             ("timesfm", "timesfm_all_datasets.py", "timesfm")]:
    (OUT / name).mkdir(parents=True, exist_ok=True)
    console = open(OUT / name / "console.log", "a")
    jobs[name] = subprocess.Popen(["caffeinate", "-i"] + uv + ["run", "python", "-u", script],
                                  cwd=PROJECT / folder, stdout=console, stderr=subprocess.STDOUT, env=ENVS[folder])
    print(f"Started {name}", flush=True)


def finished(name):
    log = OUT / name / "run_log.csv"
    return max(0, sum(1 for _ in open(log)) - 1) if log.exists() else 0


# 3. Report progress until both are done
while any(p.poll() is None for p in jobs.values()):
    print(time.strftime("%H:%M"), " | ".join(f"{n}: {finished(n)}/{TOTAL_PER_MODEL}" for n in jobs), flush=True)
    time.sleep(60)

print("\nALL DONE:", " | ".join(f"{n}: {finished(n)}/{TOTAL_PER_MODEL} (exit {p.returncode})"
                                for n, p in jobs.items()))
