import argparse
import os
from pathlib import Path
import subprocess
import sys


BASE_DIR = Path(__file__).resolve().parent

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except AttributeError:
    pass

MODELS = {
    "lag-llama": {
        "python": BASE_DIR / "lag-llama" / ".venv" / "bin" / "python",
        "predict_script": BASE_DIR / "lag-llama" / "predict.py",
        "finetune_script": BASE_DIR / "lag-llama" / "finetune.py",
    },
    "timesfm": {
        "python": BASE_DIR / "timesfm" / ".venv" / "bin" / "python",
        "predict_script": BASE_DIR / "timesfm" / "predict.py",
        "finetune_script": BASE_DIR / "timesfm" / "finetune.py",
    },
    "sundial": {
        "python": BASE_DIR / "sundial" / ".venv" / "bin" / "python",
        "predict_script": BASE_DIR / "sundial" / "predict.py",
        "finetune_script": BASE_DIR / "sundial" / "finetune.py",
    },
    "toto": {
        "python": BASE_DIR / "toto" / ".venv" / "bin" / "python",
        "predict_script": BASE_DIR / "toto" / "predict.py",
        "finetune_script": BASE_DIR / "toto" / "finetune.py",
    },
    "chronos": {
        "python": BASE_DIR / "chronos" / ".venv" / "bin" / "python",
        "predict_script": BASE_DIR / "chronos" / "predict.py",
        "finetune_script": BASE_DIR / "chronos" / "finetune.py",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run forecasting models through their own isolated environments."
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["predict", "finetune"],
        default="predict",
    )
    parser.add_argument("--model", default="lag-llama", choices=sorted(MODELS))
    args, model_args = parser.parse_known_args()
    if args.command == "predict" and "--input-csv" not in model_args:
        parser.error("predict requires --input-csv PATH")
    return args, model_args


def run_model_command(command: str, model_name: str, model_args: list[str]) -> int:
    model = MODELS[model_name]
    python_path = model["python"]
    script_path = model[f"{command}_script"]

    if not python_path.exists():
        raise FileNotFoundError(f"Python environment not found: {python_path}")
    if not script_path.exists():
        raise FileNotFoundError(f"{command} script not found: {script_path}")

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".cache" / "matplotlib"))
    env.setdefault("PYTHONPYCACHEPREFIX", str(BASE_DIR / ".cache" / "pycache"))
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [str(python_path), "-u", str(script_path), *model_args]
    print(f"Running model: {model_name}", flush=True)
    print("Executing command:", " ".join(cmd), flush=True)

    completed = subprocess.run(cmd, cwd=BASE_DIR, env=env)
    return completed.returncode


def main() -> None:
    args, model_args = parse_args()
    try:
        exit_code = run_model_command(args.command, args.model, model_args)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
    ##### predict example #####
    # python main.py predict --model lag-llama --input-csv "datasets/Crypto/Bitcoin Historical Data.csv"
    # python main.py predict --model timesfm --input-csv "datasets/Crypto/Bitcoin Historical Data.csv"


