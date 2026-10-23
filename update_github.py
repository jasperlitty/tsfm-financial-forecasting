"""
ONE-CLICK GITHUB UPDATE (run before each meeting)

Saves everything that changed in this folder to GitHub, so the team always sees the latest code,
results and charts. Raw data and model weights are skipped (see .gitignore).

How to run: open this file in VS Code and click the Run (▶) button.
Needs the repo to be published to GitHub once first (VS Code: Source Control → Publish to GitHub).
"""

import subprocess
from datetime import date
from pathlib import Path

FOLDER = Path(__file__).resolve().parent


def git(*args):
    print("$ git", " ".join(args))
    result = subprocess.run(["git", *args], cwd=FOLDER, text=True, capture_output=True)
    print(result.stdout + result.stderr)
    return result


git("add", "-A")
if not git("status", "--porcelain").stdout.strip():
    print("Nothing new to upload. GitHub is already up to date.")
else:
    git("commit", "-m", f"Update for meeting {date.today():%Y-%m-%d}")
    pushed = git("push")
    print("DONE: GitHub is up to date." if pushed.returncode == 0 else
          "Push failed. In VS Code, open Source Control and click 'Sync Changes' (sign in to GitHub if asked).")
