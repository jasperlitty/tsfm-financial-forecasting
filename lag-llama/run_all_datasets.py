"""
LAG-LLAMA ON ALL 73 DATASETS

For each dataset in outputs/all_datasets/manifest.csv (made by experiments/prepare_all_datasets.py):
  - zero-shot   : Liu Yang's predict.py
  - LoRA        : Liu Yang's finetune.py,  trained on the first 5% and the first 10% of rows
  - full        : finetune_full.py,        trained on the first 5% and the first 10% of rows
All are tested on the same 60 test windows. Same settings as the crypto run:
3 epochs, batch 64, learning rate 1e-3, context 32, 20 samples, seed 42. Runs on the CPU.

Predictions:  outputs/all_datasets/lag-llama/<method>/<category>/<name>.csv
Timings:      outputs/all_datasets/lag-llama/run_log.csv
Already-finished runs are skipped, so it is safe to stop and restart.

Run from inside the lag-llama folder:
    uv run python run_all_datasets.py
"""

import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = PROJECT / "outputs" / "all_datasets" / "lag-llama"
WORK = OUT / "_work"            # temporary adapters/checkpoints, deleted after each run
LOG = OUT / "run_log.csv"
MANIFEST = PROJECT / "outputs" / "all_datasets" / "manifest.csv"

COMMON = ["--num-samples", "20"]
TRAIN = ["--max-epochs", "3", "--device", "cpu"]

# Run Liu Yang's scripts unchanged, but hide the Mac GPU so everything stays on the CPU.
CPU_WRAPPER = ("import sys, runpy, torch; torch.backends.mps.is_available = lambda: False; "
               "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")


def run_script(args):
    result = subprocess.run([sys.executable, "-c", CPU_WRAPPER, *map(str, args)],
                            cwd=HERE, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-2000:], result.stderr[-3000:], flush=True)
        raise RuntimeError(f"{args[0]} failed")


def log(row):
    df = pd.DataFrame([row])
    df.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)


manifest = pd.read_csv(MANIFEST)
OUT.mkdir(parents=True, exist_ok=True)
jobs = [("zero_shot", None)] + [(m, f) for f in ("5pct", "10pct") for m in ("lora", "full")]
total = len(manifest) * len(jobs)
done = 0

for _, d in manifest.iterrows():
    source = PROJECT / d.source_csv
    test = PROJECT / d.test_csv
    for method, frac in jobs:
        done += 1
        tag = method if frac is None else f"{method}_{frac}"
        final = OUT / tag / d.category / f"{d['name']}.csv"
        if final.exists():
            continue
        final.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(WORK, ignore_errors=True)
        WORK.mkdir(parents=True)
        start = time.time()
        try:
            if method == "zero_shot":
                run_script(["predict.py", "--input-csv", test, "--output-path", final, "--output-dir", WORK, *COMMON])
            else:
                script = "finetune.py" if method == "lora" else "finetune_full.py"
                train_rows = d[f"train_rows_{frac}"]
                run_script([script, "--train-csv", source, "--test-csv", test, "--limit-train", train_rows,
                            "--output-dir", WORK, "--run-name", "run", *TRAIN, *COMMON])
                produced = next(WORK.glob("*.csv"))       # the prediction file the script wrote
                shutil.move(str(produced), final)
            status = "ok"
        except Exception as e:                           # keep going; the failure is logged
            status = f"failed: {e}"
        seconds = round(time.time() - start, 1)
        log({"category": d.category, "name": d["name"], "method": tag, "seconds": seconds, "status": status})
        print(f"[{done}/{total}] {d.category}/{d['name']}  {tag}: {status} ({seconds}s)", flush=True)

shutil.rmtree(WORK, ignore_errors=True)
print("LAG-LLAMA ALL DONE", flush=True)
