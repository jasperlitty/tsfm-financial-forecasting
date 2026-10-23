"""
One-click runner for timesfm_ethereum.py (press the Run button in VS Code on this file).

What it does:
  1. Installs uv (the Python package manager this project uses) with pip, if you don't have it
  2. Runs `uv sync` to install TimesFM's packages (torch, transformers, peft, ...)
  3. Runs timesfm_ethereum.py
     (the first run downloads the TimesFM model from HuggingFace, about 1 GB)

Everything printed is also saved to outputs/timesfm_ethereum/run_log.txt
"""

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = "timesfm_full_lr1e-5.py"   # which experiment to run (first run was timesfm_ethereum.py)
LOG = HERE.parent / "outputs" / "timesfm_ethereum" / f"run_log_{Path(SCRIPT).stem}.txt"
LOG.parent.mkdir(parents=True, exist_ok=True)
LOG.write_text("")


def run(cmd):
    """Run a command, show its output, and copy it into the log file. Returns the exit code."""
    with open(LOG, "a") as log:
        log.write(f"\n>>> {' '.join(cmd)}\n")
        log.flush()
        process = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return process.wait()


def must_run(cmd):
    if run(cmd) != 0:
        with open(LOG, "a") as log:
            log.write("\nFAILED\n")
        sys.exit(1)


# 1. Make sure uv exists
if shutil.which("uv"):
    uv = [shutil.which("uv")]
else:
    pip = [sys.executable, "-m", "pip", "install", "uv"]
    if run(pip) != 0 and run(pip + ["--user"]) != 0:
        must_run(pip + ["--user", "--break-system-packages"])
    uv = [sys.executable, "-m", "uv"]

# 2. Install the packages, 3. run the experiment
must_run(uv + ["sync"])
must_run(uv + ["run", "python", "-u", SCRIPT])

with open(LOG, "a") as log:
    log.write("\nALL DONE\n")
print("\nALL DONE")
