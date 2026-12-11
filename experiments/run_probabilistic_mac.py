"""
ONE-CLICK LAUNCHER: PROBABILISTIC FORECASTS FOR CRPS (press Run in VS Code on this file)

From the last meeting: score the models on their RISK forecast (CRPS), not just the point forecast.
Every model outputs 9 quantiles (10%-90%) per forecast day, for:
  zero-shot and full fine-tune 5% (short training, same as before), on all 72 datasets.
  Timestral and Moirai: zero-shot only. Sundial and Lag-Llama: 100 samples per 20-day forecast.
Details: experiments/probabilistic.py.

Three queues run side by side (the 8 representative datasets run first in each model):
  A: Chronos -> Timestral -> Moirai -> Toto
  B: TimesFM -> Sundial
  C: Lag-Llama
It is safe to stop and press Run again (finished jobs are skipped).
Keeps the Mac awake while running (closing the lid still pauses it).
Full output: outputs/probabilistic/<model>/console.log
"""

import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs" / "probabilistic"
N = 72
MODELS = {  # name: (folder, command after "uv run", total jobs)
    "chronos": ("chronos", "--with peft==0.19.1 python -u chronos_probabilistic.py", 2 * N),
    "timestral": ("timestral", "python -u timestral_probabilistic.py", N),
    "moirai": ("moirai", "python -u moirai_probabilistic.py", N),
    "toto": ("toto", "python -u toto_probabilistic.py", 2 * N),
    "timesfm": ("timesfm", "python -u timesfm_probabilistic.py", 2 * N),
    "sundial": ("sundial", "python -u sundial_probabilistic.py", 2 * N),
    "lag-llama": ("lag-llama", "python -u lag_llama_probabilistic.py", 2 * N),
}
QUEUES = [["chronos", "timestral", "moirai", "toto"], ["timesfm", "sundial"], ["lag-llama"]]
ENV_PREFIX = {"lag-llama": "UV_PROJECT_ENVIRONMENT=.venv-mac "}   # Lag-Llama's Mac environment folder

uv_path = shutil.which("uv")
if not uv_path:
    subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=False)
uv = shlex.quote(uv_path) if uv_path else f"{shlex.quote(sys.executable)} -m uv"

procs = []
for queue in QUEUES:
    steps = []
    for name in queue:
        folder, cmd, _ = MODELS[name]
        (OUT / name).mkdir(parents=True, exist_ok=True)
        log = shlex.quote(str(OUT / name / "console.log"))
        env = ENV_PREFIX.get(name, "")
        steps.append(f"cd {shlex.quote(str(PROJECT / folder))} && {env}{uv} sync >> {log} 2>&1 && "
                     f"{env}{uv} run {cmd} >> {log} 2>&1")
    procs.append(subprocess.Popen(["caffeinate", "-i", "bash", "-c", "; ".join(steps)]))
    print("Started queue:", " -> ".join(queue), flush=True)


def finished(name):
    log = OUT / name / "run_log.csv"
    if not log.exists():
        return 0, 0
    lines = open(log).read().splitlines()[1:]
    return sum(",ok" in l for l in lines), sum(",failed" in l for l in lines)


def status():
    parts = []
    for name, (_, _, total) in MODELS.items():
        ok, bad = finished(name)
        parts.append(f"{name}: {ok}/{total}" + (f" ({bad} failed)" if bad else ""))
    return " | ".join(parts)


while any(p.poll() is None for p in procs):
    print(time.strftime("%H:%M"), status(), flush=True)
    time.sleep(60)

print("\nAll queues finished:", status(), flush=True)
print("Scoring...", flush=True)
subprocess.run(f"{uv} run python -u {shlex.quote(str(PROJECT / 'experiments' / 'score_probabilistic.py'))}",
               shell=True, cwd=PROJECT / "timesfm")
print("\nDONE. Tell Claude it finished, so the results can be charted and added to the slides.")
