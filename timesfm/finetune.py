import argparse
import json
from math import ceil
from pathlib import Path
import random
import time
from typing import Optional

import numpy as np
import pandas as pd

from predict import (
    DEFAULT_BATCH_SIZE,
    LOOKBACK,
    OUTPUT_DIR,
    PREDICTION_LENGTH,
    save_forecast_csv,
)


MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_ID = "google/timesfm-2.5-200m-transformers"
FEW_SHOT_OUTPUT_SUFFIX = "_timesfm_few-shot"


def require_runtime_dependencies() -> None:
    missing = []
    for module_name in ("torch", "pandas", "transformers", "peft"):
        try:
            __import__(module_name)
        except ImportError:
            missing.append(module_name)
    if missing:
        raise ImportError(
            "Missing TimesFM fine-tuning dependencies: "
            + ", ".join(missing)
            + ". Install them in timesfm/.venv, e.g. "
            + "`uv pip install pandas transformers accelerate peft`."
        )


def load_train_csv(
    train_csv: Path,
    lookback: int,
    horizon: int,
    limit_train: Optional[int],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = pd.read_csv(train_csv)
    if limit_train is not None:
        df = df.head(limit_train)

    x_cols = [f"X_{i}" for i in range(lookback)]
    y_cols = [f"Y_{i}" for i in range(horizon)]
    missing_cols = [col for col in x_cols + y_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV missing columns: {missing_cols[:5]}")

    contexts = df[x_cols].to_numpy(dtype=np.float32)
    targets = df[y_cols].to_numpy(dtype=np.float32)
    return df, contexts, targets


def load_test_csv(
    test_csv: Path,
    lookback: int,
    limit_test: Optional[int],
) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(test_csv)
    if limit_test is not None:
        df = df.head(limit_test)

    x_cols = [f"X_{i}" for i in range(lookback)]
    missing_cols = [col for col in x_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV missing input columns: {missing_cols[:5]}")

    contexts = df[x_cols].to_numpy(dtype=np.float32)
    return df, contexts


class CsvWindowDataset:
    def __init__(self, contexts: np.ndarray, targets: np.ndarray):
        import torch
        from torch.utils.data import Dataset

        class _Dataset(Dataset):
            def __len__(self_inner) -> int:
                return len(contexts)

            def __getitem__(self_inner, idx: int):
                return (
                    torch.tensor(contexts[idx], dtype=torch.float32),
                    torch.tensor(targets[idx], dtype=torch.float32),
                )

        self.dataset = _Dataset()


def create_adapter_dir(
    adapter_output_dir: Path,
    train_csv: Path,
    test_csv: Path,
    run_name: Optional[str],
) -> Path:
    if run_name is None:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        run_name = f"{train_csv.stem}__{test_csv.stem}__{timestamp}"
    return adapter_output_dir / run_name


def get_default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_device(device: str) -> str:
    import torch

    if device == "auto":
        return get_default_device()
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested --device cuda, but CUDA is not available.")
    if (
        device == "mps"
        and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    ):
        raise ValueError("Requested --device mps, but MPS is not available.")
    return device


def resolve_torch_dtype(dtype: str, device: str):
    import torch

    if dtype == "auto":
        dtype = "float16" if device == "cuda" else "float32"
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return dtype_map[dtype], dtype


def set_random_seed(seed: int, deterministic: bool) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True


def load_transformers_model(model_id: str, device: str, dtype: str):
    from transformers import TimesFm2_5ModelForPrediction

    torch_dtype, dtype_name = resolve_torch_dtype(dtype, device)
    print(f"TimesFM dtype: {dtype_name}")
    model = TimesFm2_5ModelForPrediction.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
    )
    return model.to(device)


def resolve_context_lengths(model, requested_context_len: int) -> tuple[int, int]:
    patch_len = getattr(model.config, "patch_length", 32)
    max_context_len = getattr(model.config, "context_length", requested_context_len)
    input_context_len = min(requested_context_len, max_context_len)
    forecast_context_len = int(ceil(input_context_len / patch_len) * patch_len)

    if forecast_context_len > max_context_len:
        forecast_context_len = (max_context_len // patch_len) * patch_len
        input_context_len = min(input_context_len, forecast_context_len)

    if forecast_context_len <= 0:
        raise ValueError(
            f"Invalid TimesFM context length: requested={requested_context_len}, "
            f"max_context={max_context_len}, patch_len={patch_len}"
        )

    return input_context_len, forecast_context_len


def attach_lora(model, lora_r: int, lora_alpha: int, lora_dropout: float):
    from peft import LoraConfig, get_peft_model

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules="all-linear",
        lora_dropout=lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def train_lora(args, contexts: np.ndarray, targets: np.ndarray, adapter_dir: Path):
    import torch
    from torch.utils.data import DataLoader

    device = args.resolved_device
    print(f"Using device: {device}")
    print(f"Loading TimesFM Transformers model: {args.model_id}")

    model = load_transformers_model(args.model_id, device, args.dtype)
    input_context_len, forecast_context_len = resolve_context_lengths(
        model,
        args.lookback,
    )
    if input_context_len != args.lookback:
        contexts = contexts[:, -input_context_len:]
        print(f"Model context_length is smaller, using last {input_context_len} input points")
    if forecast_context_len != input_context_len:
        print(
            "TimesFM patch alignment:",
            f"input_context_len={input_context_len},",
            f"forecast_context_len={forecast_context_len}",
        )

    model = attach_lora(
        model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    model.train()

    dataset = CsvWindowDataset(contexts, targets).dataset
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = max(1, args.max_epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    best_loss = None
    bad_epochs = 0
    completed_epochs = 0
    early_stopped = False

    for epoch in range(1, args.max_epochs + 1):
        epoch_loss = 0.0
        n_batches = 0
        for context, target in train_loader:
            context = context.to(device)
            target = target.to(device)
            context_list = [row for row in context]
            outputs = model(
                past_values=context_list,
                future_values=target,
                forecast_context_len=forecast_context_len,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        avg_loss = epoch_loss / max(1, n_batches)
        completed_epochs = epoch
        print(f"Epoch {epoch}/{args.max_epochs} train_loss={avg_loss:.6f}")

        if args.early_stopping_patience > 0:
            if best_loss is None or avg_loss < best_loss - args.early_stopping_min_delta:
                best_loss = avg_loss
                bad_epochs = 0
                print(f"train_loss improved to {avg_loss:.6f}")
            else:
                bad_epochs += 1
                print(
                    "train_loss did not improve:",
                    f"current={avg_loss:.6f}",
                    f"best={best_loss:.6f}",
                    f"bad_epochs={bad_epochs}/{args.early_stopping_patience}",
                )
                if bad_epochs >= args.early_stopping_patience:
                    print("Early stopping triggered by train_loss.")
                    early_stopped = True
                    break

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    return (
        model,
        input_context_len,
        forecast_context_len,
        completed_epochs,
        best_loss,
        early_stopped,
    )


def predict_with_model(
    model,
    contexts: np.ndarray,
    horizon: int,
    input_context_len: int,
    forecast_context_len: int,
    device: str,
) -> np.ndarray:
    import torch

    model.eval()
    predictions = []
    with torch.no_grad():
        for row in contexts:
            context = torch.tensor(
                row[-input_context_len:],
                dtype=torch.float32,
                device=device,
            )
            outputs = model(
                past_values=[context],
                forecast_context_len=forecast_context_len,
            )
            forecast = outputs.mean_predictions[0, :horizon].float().cpu().numpy()
            predictions.append(forecast)
    return np.asarray(predictions, dtype=np.float32)


def save_metadata(
    adapter_dir: Path,
    args,
    train_rows: int,
    completed_epochs: int,
    best_train_loss: Optional[float],
    input_context_len: int,
    forecast_context_len: int,
    early_stopped: bool,
) -> None:
    metadata = {
        "model_id": args.model_id,
        "train_csv": str(args.train_csv),
        "test_csv": str(args.test_csv),
        "lookback": args.lookback,
        "horizon": args.horizon,
        "input_context_len": input_context_len,
        "forecast_context_len": forecast_context_len,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "device": args.resolved_device,
        "dtype": args.resolved_dtype,
        "max_epochs": args.max_epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "scheduler": "CosineAnnealingLR",
        "gradient_clip_max_norm": 1.0,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_target_modules": "all-linear",
        "limit_train": args.limit_train,
        "limit_test": args.limit_test,
        "train_rows": train_rows,
        "completed_epochs": completed_epochs,
        "best_train_loss": best_train_loss,
        "early_stopped": early_stopped,
    }
    with open(adapter_dir / "training_metadata.json", "w") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument(
        "--dtype",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="float32",
    )
    parser.add_argument("--lookback", type=int, default=LOOKBACK)
    parser.add_argument("--horizon", type=int, default=PREDICTION_LENGTH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-test", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_runtime_dependencies()
    args.resolved_device = resolve_device(args.device)
    _, args.resolved_dtype = resolve_torch_dtype(args.dtype, args.resolved_device)
    set_random_seed(args.seed, args.deterministic)

    train_df, train_contexts, train_targets = load_train_csv(
        args.train_csv,
        args.lookback,
        args.horizon,
        args.limit_train,
    )
    test_df, test_contexts = load_test_csv(
        args.test_csv,
        args.lookback,
        args.limit_test,
    )
    adapter_dir = create_adapter_dir(
        args.output_dir / "timesfm-lora",
        args.train_csv,
        args.test_csv,
        args.run_name,
    )

    print(f"Training data: {args.train_csv} ({len(train_df)} rows)")
    print(f"Test data: {args.test_csv} ({len(test_df)} rows)")
    print(f"Adapter output directory: {adapter_dir}")
    print(f"Random seed: {args.seed}")

    (
        model,
        input_context_len,
        forecast_context_len,
        completed_epochs,
        best_train_loss,
        early_stopped,
    ) = train_lora(
        args,
        train_contexts,
        train_targets,
        adapter_dir,
    )
    save_metadata(
        adapter_dir,
        args,
        train_rows=len(train_df),
        completed_epochs=completed_epochs,
        best_train_loss=best_train_loss,
        input_context_len=input_context_len,
        forecast_context_len=forecast_context_len,
        early_stopped=early_stopped,
    )
    print(f"TimesFM LoRA adapter has been saved to: {adapter_dir}")

    predictions = predict_with_model(
        model,
        test_contexts,
        args.horizon,
        input_context_len,
        forecast_context_len,
        args.resolved_device,
    )
    output_csv = save_forecast_csv(
        df=test_df,
        predictions=predictions,
        input_csv=args.test_csv,
        output_dir=args.output_dir,
        output_path=None,
        horizon=args.horizon,
        suffix=FEW_SHOT_OUTPUT_SUFFIX,
    )
    print(f"TimesFM few-shot prediction results have been saved to: {output_csv}")


if __name__ == "__main__":
    main()
