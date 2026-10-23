"""
ONE-CLICK LAUNCHER: CHRONOS, TOTO AND SUNDIAL ON ALL 73 DATASETS (press Run in VS Code)

  1. Installs each model's packages with uv (first time only)
  2. Runs two streams at the same time, all on the Mac GPU:
       stream 1: Toto, then Sundial
       stream 2: Chronos
  3. Keeps the Mac awake while running (closing the lid still pauses it)

Progress is printed every minute; full output is in
outputs/all_datasets/<model>/console.log. Safe to stop and press Run again.
"""

import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "outputs" / "all_datasets"
TOTAL_PER_MODEL = 73 * 5
MODELS = {  # name: (folder, command after "uv run")
    "chronos": ("chronos", "--with peft==0.19.1 python -u chronos_all_datasets.py"),
    "toto": ("toto", "python -u toto_all_datasets.py"),
    "sundial": ("sundial", "python -u sundial_all_datasets.py"),
}
STREAMS = [["toto", "sundial"], ["chronos"]]

uv_path = shutil.which("uv")
if not uv_path:
    subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=False)
uv = shlex.quote(uv_path) if uv_path else f"{shlex.quote(sys.executable)} -m uv"

# 1. Install packages
for name, (folder, _) in MODELS.items():
    print(f"Installing packages for {name}...", flush=True)
    subprocess.run(f"{uv} sync", shell=True, cwd=PROJECT / folder, check=True)

# 2. Start the streams
procs = []
for stream in STREAMS:
    steps = []
    for name in stream:
        folder, cmd = MODELS[name]
        (OUT / name).mkdir(parents=True, exist_ok=True)
        log = shlex.quote(str(OUT / name / "console.log"))
        steps.append(f"cd {shlex.quote(str(PROJECT / folder))} && {uv} run {cmd} >> {log} 2>&1")
    procs.append(subprocess.Popen(["caffeinate", "-i", "bash", "-c", "; ".join(steps)]))
    print("Started:", " -> ".join(stream), flush=True)


def finished(name):
    log = OUT / name / "run_log.csv"
    if not log.exists():
        return "0"
    lines = open(log).read().splitlines()[1:]
    failed = sum("failed" in line for line in lines)
    return f"{len(lines) - failed}" + (f" ({failed} failed)" if failed else "")


# 3. Report progress
while any(p.poll() is None for p in procs):
    print(time.strftime("%H:%M"), " | ".join(f"{n}: {finished(n)}/{TOTAL_PER_MODEL}" for n in MODELS), flush=True)
    time.sleep(60)
print("\nALL DONE:", " | ".join(f"{n}: {finished(n)}/{TOTAL_PER_MODEL}" for n in MODELS))
