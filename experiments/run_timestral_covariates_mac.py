"""
ONE-CLICK LAUNCHER: TIMESTRAL WITH COVARIATES (press Run in VS Code on this file)
Runs timestral/timestral_covariates.py (zero-shot, 15 datasets x 3 versions, a few minutes).
Safe to run while the probabilistic run is going.
"""
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
uv = shutil.which("uv") or f"{shlex.quote(sys.executable)} -m uv"
subprocess.run(f"{uv} run python -u timestral_covariates.py", shell=True, cwd=PROJECT / "timestral")
print("\nDONE. Tell Claude it finished.")
