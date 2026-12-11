"""
ONE-CLICK LAUNCHER: LONGER FINE-TUNING (press Run in VS Code on this file)

Prof. Mani's request: much more training data and many more updates, tested over thousands of days.
  - train on the oldest 50% of each dataset (instead of 5-10%)
  - 400 and 1,000 training steps, LoRA and full fine-tuning (instead of 6-18 steps)
  - walk-forward test: every 20th window of the remaining data (~1,200-1,800 days per dataset)
  - 8 datasets (the longest in each asset class), Chronos-2 and TimesFM 2.5 in parallel
Settings live in experiments/longer_finetune.py (e.g. LF_ALL_DATASETS=1 for all 72 datasets,
LF_SPLITS=0.4,0.5,0.6 to check a start a little earlier / later). Add "toto" or "sundial" to
MODELS below to include them.

Expect several hours; it is safe to stop and press Run again (finished jobs are skipped).
Keeps the Mac awake while running (closing the lid still pauses it).
Full output: outputs/longer_finetune/<model>/console.log
"""

import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs" / "longer_finetune"
MODELS = {  # name: (folder, command after "uv run")
    "chronos": ("chronos", "--with peft==0.19.1 python -u chronos_longer.py"),
    "timesfm": ("timesfm", "python -u timesfm_longer.py"),
    # "toto": ("toto", "python -u toto_longer.py"),
    # "sundial": ("sundial", "python -u sundial_longer.py"),
}
JOBS_PER_MODEL = 8 * 5          # 8 datasets x (zero-shot + LoRA/full x 400/1,000 steps)

uv_path = shutil.which("uv")
if not uv_path:
    subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=False)
uv = shlex.quote(uv_path) if uv_path else f"{shlex.quote(sys.executable)} -m uv"

procs = {}
for name, (folder, cmd) in MODELS.items():
    print(f"Installing packages for {name}...", flush=True)
    subprocess.run(f"{uv} sync", shell=True, cwd=PROJECT / folder, check=True)
    (OUT / name).mkdir(parents=True, exist_ok=True)
    log = shlex.quote(str(OUT / name / "console.log"))
    procs[name] = subprocess.Popen(["caffeinate", "-i", "bash", "-c",
                                    f"cd {shlex.quote(str(PROJECT / folder))} && {uv} run {cmd} >> {log} 2>&1"])
    print(f"Started {name}", flush=True)


def finished(name):
    log = OUT / name / "run_log.csv"
    return max(0, sum(1 for _ in open(log)) - 1) if log.exists() else 0


while any(p.poll() is None for p in procs.values()):
    print(time.strftime("%H:%M"), " | ".join(f"{n}: {finished(n)}/{JOBS_PER_MODEL}" for n in procs), flush=True)
    time.sleep(60)

print("\nAll runs finished:", " | ".join(f"{n}: {finished(n)}/{JOBS_PER_MODEL}" for n in procs), flush=True)
print("Scoring...", flush=True)
subprocess.run(f"{uv} run python -u {shlex.quote(str(PROJECT / 'experiments' / 'score_longer_finetune.py'))}",
               shell=True, cwd=PROJECT / "timesfm")
print("\nDONE. Tell Claude it finished, so the results can be charted and added to the slides.")
