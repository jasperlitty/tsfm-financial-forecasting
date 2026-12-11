"""
ONE-CLICK LAUNCHER: MATCH STANDARD CHARTERED'S PIPELINE (press Run in VS Code on this file)

Runs zero-shot forecasts the way their sample code does (each 250-day window z-scored first):
  CPU stream:  Moirai 2.0 (their model), then Lag-Llama
  GPU stream:  TimesFM, Chronos, Toto, Sundial
New results go to "zero_shot_standardized" folders; earlier results are untouched.
At the end it re-scores everything with their MASE (experiments/score_all_datasets.py).

Keeps the Mac awake while running (closing the lid still pauses it). Safe to stop and press Run
again: finished datasets are skipped. Full output: outputs/all_datasets/<model>/console.log
"""

import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs" / "all_datasets"
N_DATASETS = 73
BASE_ENV = {**os.environ, "STANDARDIZE": "1", "ZERO_SHOT_ONLY": "1"}
MODELS = {  # name: (folder, command after "uv run", extra environment)
    "moirai": ("moirai", "python -u moirai_all_datasets.py", {}),
    "lag-llama": ("lag-llama", "python -u lag_llama_all_datasets.py", {"UV_PROJECT_ENVIRONMENT": ".venv-mac"}),
    "timesfm": ("timesfm", "python -u timesfm_all_datasets.py", {}),
    "chronos": ("chronos", "--with peft==0.19.1 python -u chronos_all_datasets.py", {}),
    "toto": ("toto", "python -u toto_all_datasets.py", {}),
    "sundial": ("sundial", "python -u sundial_all_datasets.py", {}),
}
STREAMS = [["moirai", "lag-llama"], ["timesfm", "chronos", "toto", "sundial"]]

uv_path = shutil.which("uv")
if not uv_path:
    subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=False)
uv = shlex.quote(uv_path) if uv_path else f"{shlex.quote(sys.executable)} -m uv"

for name, (folder, _, extra) in MODELS.items():
    print(f"Installing packages for {name}...", flush=True)
    subprocess.run(f"{uv} sync", shell=True, cwd=PROJECT / folder, check=True, env={**BASE_ENV, **extra})

procs = []
for stream in STREAMS:
    steps = []
    for name in stream:
        folder, cmd, extra = MODELS[name]
        (OUT / name).mkdir(parents=True, exist_ok=True)
        env = " ".join(f"{k}={shlex.quote(v)}" for k, v in extra.items())
        log = shlex.quote(str(OUT / name / "console.log"))
        steps.append(f"cd {shlex.quote(str(PROJECT / folder))} && {env} {uv} run {cmd} >> {log} 2>&1")
    procs.append(subprocess.Popen(["caffeinate", "-i", "bash", "-c", "; ".join(steps)], env=BASE_ENV))
    print("Started:", " -> ".join(stream), flush=True)


def done(name):
    folder = OUT / name / "zero_shot_standardized"
    return len(list(folder.glob("*/*.csv"))) if folder.exists() else 0


while any(p.poll() is None for p in procs):
    print(time.strftime("%H:%M"), " | ".join(f"{n}: {done(n)}/{N_DATASETS}" for n in MODELS), flush=True)
    time.sleep(60)

print("\nForecasts finished:", " | ".join(f"{n}: {done(n)}/{N_DATASETS}" for n in MODELS), flush=True)
print("Scoring with Standard Chartered's MASE...", flush=True)
subprocess.run(f"{uv} run python -u {shlex.quote(str(PROJECT / 'experiments' / 'score_all_datasets.py'))}",
               shell=True, cwd=PROJECT / "timesfm")
