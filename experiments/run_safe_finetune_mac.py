"""
ONE-CLICK LAUNCHER: SAFE FINE-TUNING (+ the fixed Lag-Llama re-run)  — press Run in VS Code

Runs two streams at the same time:
  stream 1: Lag-Llama safe fine-tuning                         (lag-llama/lag_llama_safe_finetune.py)
  stream 2: Chronos safe fine-tuning, then the fixed Lag-Llama
            all-datasets re-run                                (chronos/chronos_safe_finetune.py,
                                                                lag-llama/lag_llama_all_datasets.py)
Keeps the Mac awake (closing the lid still pauses it). Progress is printed every minute;
full output is in outputs/safe_finetune/<name>/console.log. Safe to stop and press Run again.
"""

import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
SAFE = PROJECT / "outputs" / "safe_finetune"
LAG_ENV = "UV_PROJECT_ENVIRONMENT=.venv-mac"     # the Mac environment made for Lag-Llama last time

JOBS = {  # name: (folder, command after "uv run", env prefix, log folder)
    "lag-llama safe": ("lag-llama", "python -u lag_llama_safe_finetune.py", LAG_ENV, SAFE / "lag-llama"),
    "chronos safe": ("chronos", "--with peft==0.19.1 python -u chronos_safe_finetune.py", "", SAFE / "chronos"),
    "lag-llama fixed re-run": ("lag-llama", "python -u lag_llama_all_datasets.py", LAG_ENV,
                               PROJECT / "outputs" / "all_datasets" / "lag-llama"),
}
STREAMS = [["lag-llama safe"], ["chronos safe", "lag-llama fixed re-run"]]

uv_path = shutil.which("uv")
if not uv_path:
    subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=False)
uv = shlex.quote(uv_path) if uv_path else f"{shlex.quote(sys.executable)} -m uv"

for folder, env in [("lag-llama", LAG_ENV), ("chronos", "")]:
    print(f"Checking packages for {folder}...", flush=True)
    subprocess.run(f"{env} {uv} sync", shell=True, cwd=PROJECT / folder, check=True)

procs = []
for stream in STREAMS:
    steps = []
    for name in stream:
        folder, cmd, env, log_dir = JOBS[name]
        log_dir.mkdir(parents=True, exist_ok=True)
        log = shlex.quote(str(log_dir / "console.log"))
        steps.append(f"cd {shlex.quote(str(PROJECT / folder))} && {env} {uv} run {cmd} >> {log} 2>&1")
    procs.append(subprocess.Popen(["caffeinate", "-i", "bash", "-c", "; ".join(steps)]))
    print("Started:", " -> ".join(stream), flush=True)


def count(path):
    return max(0, sum(1 for _ in open(path)) - 1) if path.exists() else 0


progress = {
    "lag-llama safe": (SAFE / "lag-llama" / "scores.csv", 73 * 13),
    "chronos safe": (SAFE / "chronos" / "scores.csv", 73 * 13),
    "lag-llama re-run": (PROJECT / "outputs" / "all_datasets" / "lag-llama" / "run_log.csv", 73 * 5),
}
while any(p.poll() is None for p in procs):
    print(time.strftime("%H:%M"), " | ".join(f"{n}: {count(f)}/{t}" for n, (f, t) in progress.items()), flush=True)
    time.sleep(60)
print("\nALL DONE:", " | ".join(f"{n}: {count(f)}/{t}" for n, (f, t) in progress.items()))
