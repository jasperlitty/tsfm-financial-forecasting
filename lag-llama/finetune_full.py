import argparse
import json
from math import ceil
from pathlib import Path
import random
import sys
import time
from typing import Optional, Union
import warnings

import numpy as np
import pandas as pd
import torch
from gluonts.dataset.common import ListDataset
from gluonts.dataset.field_names import FieldName
from gluonts.evaluation import make_evaluation_predictions
import lightning.pytorch as pl

from predict import (
    CKPT_PATH,
    DATA_FREQ,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_PROGRESS_EVERY,
    LOOKBACK,
    OUTPUT_DIR,
    PREDICTION_LENGTH,
    csv_to_lag_llama_dataset,
    save_predictions_to_csv,
)


MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parent
FEW_SHOT_OUTPUT_SUFFIX = "_lag-llama_full-finetune"
DEFAULT_LORA_TARGET_MODULES = ["q_proj", "kv_proj"]

warnings.filterwarnings(
    "ignore",
    message="Using a non-tuple sequence for multidimensional indexing is deprecated.*",
    category=UserWarning,
)

if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from lag_llama.gluon.estimator import LagLlamaEstimator


def get_default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return get_default_device()
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested --device cuda, but CUDA is not available.")
    if (
        device == "mps"
        and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    ):
        raise ValueError("Requested --device mps, but MPS is not available.")
    return torch.device(device)


def set_random_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    pl.seed_everything(seed, workers=True)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True


class TrainLossEarlyStopping(pl.Callback):
    def __init__(self, patience: int, min_delta: float) -> None:
        super().__init__()
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: Optional[float] = None
        self.bad_epochs = 0

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        metric = trainer.callback_metrics.get("train_loss")
        if metric is None:
            return

        current_loss = float(metric.detach().cpu().item())
        if self.best_loss is None or current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.bad_epochs = 0
            print(f"train_loss improved to {current_loss:.6f}")
            return

        self.bad_epochs += 1
        print(
            "train_loss did not improve:",
            f"current={current_loss:.6f}",
            f"best={self.best_loss:.6f}",
            f"bad_epochs={self.bad_epochs}/{self.patience}",
        )
        if self.bad_epochs >= self.patience:
            print("Early stopping triggered by train_loss.")
            trainer.should_stop = True


def import_peft():
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "PEFT is required for Lag-Llama LoRA fine-tuning. Install it in "
            "the lag-llama environment, e.g. `uv add peft safetensors`."
        ) from exc
    return LoraConfig, get_peft_model


def csv_to_training_dataset(
    csv_path: Path,
    lookback: int,
    horizon: int,
    freq: str = DATA_FREQ,
    limit: Optional[int] = None,
) -> tuple[ListDataset, pd.DataFrame]:
    df = pd.read_csv(csv_path)
    if limit is not None:
        df = df.head(limit)

    x_cols = [f"X_{i}" for i in range(lookback)]
    y_cols = [f"Y_{i}" for i in range(horizon)]
    missing_cols = [col for col in x_cols + y_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV missing columns: {missing_cols[:5]}")

    x_data = df[x_cols].to_numpy(dtype=np.float32)
    y_data = df[y_cols].to_numpy(dtype=np.float32)
    full_targets = np.concatenate([x_data, y_data], axis=1)

    start_time = pd.Period("2026-01-01", freq=freq)
    data = [
        {
            FieldName.START: start_time,
            FieldName.TARGET: row,
            FieldName.ITEM_ID: f"train_series_{idx}",
        }
        for idx, row in enumerate(full_targets)
    ]
    return ListDataset(data, freq=freq), df


def create_lag_llama_estimator(
    ckpt_path: Path,
    prediction_length: int,
    context_length: int,
    batch_size: int,
    num_samples: int,
    learning_rate: float,
    num_batches_per_epoch: int,
    device: Union[torch.device, str] = torch.device("cpu"),
    use_rope_scaling: bool = True,
) -> LagLlamaEstimator:
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    estimator_args = checkpoint["hyper_parameters"]["model_kwargs"]
    trained_context_length = estimator_args["context_length"]

    rope_scaling_arguments = {
        "type": "linear",
        "factor": max(1.0, (context_length + prediction_length) / trained_context_length),
    }

    return LagLlamaEstimator(
        ckpt_path=str(ckpt_path),
        prediction_length=prediction_length,
        context_length=context_length,
        input_size=estimator_args["input_size"],
        n_layer=estimator_args["n_layer"],
        n_embd_per_head=estimator_args["n_embd_per_head"],
        n_head=estimator_args["n_head"],
        scaling=estimator_args["scaling"],
        time_feat=estimator_args["time_feat"],
        rope_scaling=rope_scaling_arguments if use_rope_scaling else None,
        batch_size=batch_size,
        num_parallel_samples=num_samples,
        lr=learning_rate,
        num_batches_per_epoch=num_batches_per_epoch,
        device=torch.device(device),
        trainer_kwargs={"max_epochs": 1},
    )


def attach_lora(lightning_module, lora_r: int, lora_alpha: int, lora_dropout: float):
    LoraConfig, get_peft_model = import_peft()
    base_model = lightning_module.model
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=DEFAULT_LORA_TARGET_MODULES,
        lora_dropout=lora_dropout,
        bias="none",
    )
    peft_model = get_peft_model(base_model, lora_config)

    for attr_name in (
        "context_length",
        "distr_output",
        "num_parallel_samples",
        "reset_cache",
    ):
        if not hasattr(peft_model, attr_name) and hasattr(base_model, attr_name):
            setattr(peft_model, attr_name, getattr(base_model, attr_name))

    lightning_module.model = peft_model
    return lightning_module


def build_adapter_dir(
    adapter_output_dir: Path,
    train_csv: Path,
    test_csv: Path,
    run_name: Optional[str],
) -> Path:
    if run_name is None:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        run_name = f"{train_csv.stem}__{test_csv.stem}__{timestamp}"
    return adapter_output_dir / run_name


def save_training_metadata(
    adapter_dir: Path,
    args,
    train_rows: int,
    trainable_parameters: int,
    total_parameters: int,
    completed_epochs: int,
    best_train_loss: Optional[float],
    early_stopped: bool,
) -> None:
    metadata = {
        "train_csv": str(args.train_csv),
        "test_csv": str(args.test_csv),
        "checkpoint": str(args.checkpoint),
        "lookback": args.lookback,
        "context_length": args.context_length,
        "horizon": args.horizon,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "device": str(args.resolved_device),
        "dtype": args.dtype,
        "resolved_dtype": "model-default",
        "num_samples": args.num_samples,
        "batch_size": args.batch_size,
        "max_epochs": args.max_epochs,
        "learning_rate": args.learning_rate,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_target_modules": DEFAULT_LORA_TARGET_MODULES,
        "limit_train": args.limit_train,
        "limit_test": args.limit_test,
        "train_rows": train_rows,
        "completed_epochs": completed_epochs,
        "best_train_loss": best_train_loss,
        "early_stopped": early_stopped,
        "trainable_parameters": trainable_parameters,
        "total_parameters": total_parameters,
    }
    with open(adapter_dir / "training_metadata.json", "w") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)


def count_parameters(module) -> tuple[int, int]:
    total = sum(param.numel() for param in module.parameters())
    trainable = sum(param.numel() for param in module.parameters() if param.requires_grad)
    return trainable, total


def train_lora(args):
    train_ds, train_df = csv_to_training_dataset(
        args.train_csv,
        lookback=args.lookback,
        horizon=args.horizon,
        limit=args.limit_train,
    )
    num_batches_per_epoch = max(1, ceil(len(train_df) / args.batch_size))
    device = args.resolved_device
    print(f"Using device: {device}")
    estimator = create_lag_llama_estimator(
        ckpt_path=args.checkpoint,
        prediction_length=args.horizon,
        context_length=args.context_length,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        learning_rate=args.learning_rate,
        num_batches_per_epoch=num_batches_per_epoch,
        device=device,
    )

    lightning_module = estimator.create_lightning_module()
    lightning_module = attach_lora(
        lightning_module,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    trainable_parameters, total_parameters = count_parameters(lightning_module.model)
    print(
        "LoRA parameters:",
        f"trainable={trainable_parameters}",
        f"total={total_parameters}",
        f"ratio={trainable_parameters / total_parameters:.4%}",
    )

    transformation = estimator.create_transformation()
    transformed_train_ds = transformation.apply(train_ds, is_train=True)
    train_loader = estimator.create_training_data_loader(
        transformed_train_ds,
        lightning_module,
        shuffle_buffer_length=None,
    )

    callbacks = []
    early_stopping_callback = None
    if args.early_stopping_patience > 0:
        early_stopping_callback = TrainLossEarlyStopping(
            patience=args.early_stopping_patience,
            min_delta=args.early_stopping_min_delta,
        )
        callbacks.append(early_stopping_callback)

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if device.type == "cuda" else "mps" if device.type == "mps" else "cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        callbacks=callbacks,
        deterministic=args.deterministic,
    )
    trainer.fit(lightning_module, train_dataloaders=train_loader)
    completed_epochs = trainer.current_epoch
    best_train_loss = (
        early_stopping_callback.best_loss
        if early_stopping_callback is not None
        else None
    )
    early_stopped = bool(trainer.should_stop)

    adapter_dir = build_adapter_dir(
        args.output_dir / "lag-llama-lora",
        args.train_csv,
        args.test_csv,
        args.run_name,
    )
    adapter_dir.mkdir(parents=True, exist_ok=True)
    lightning_module.model.save_pretrained(adapter_dir)
    save_training_metadata(
        adapter_dir,
        args,
        train_rows=len(train_df),
        trainable_parameters=trainable_parameters,
        total_parameters=total_parameters,
        completed_epochs=completed_epochs,
        best_train_loss=best_train_loss,
        early_stopped=early_stopped,
    )
    print(f"LoRA adapter has been saved to: {adapter_dir}")
    return estimator, lightning_module, adapter_dir



def train_full(args):
    train_ds, train_df = csv_to_training_dataset(
        args.train_csv,
        lookback=args.lookback,
        horizon=args.horizon,
        limit=args.limit_train,
    )
    num_batches_per_epoch = max(1, ceil(len(train_df) / args.batch_size))
    device = args.resolved_device
    print(f"Using device: {device}")
    estimator = create_lag_llama_estimator(
        ckpt_path=args.checkpoint,
        prediction_length=args.horizon,
        context_length=args.context_length,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        learning_rate=args.learning_rate,
        num_batches_per_epoch=num_batches_per_epoch,
        device=device,
    )

    lightning_module = estimator.create_lightning_module()
    # Full fine-tuning: no LoRA wrapping, every parameter stays trainable.
    trainable_parameters, total_parameters = count_parameters(lightning_module.model)
    print(
        "Full fine-tune parameters:",
        f"trainable={trainable_parameters}",
        f"total={total_parameters}",
        f"ratio={trainable_parameters / total_parameters:.4%}",
    )

    transformation = estimator.create_transformation()
    transformed_train_ds = transformation.apply(train_ds, is_train=True)
    train_loader = estimator.create_training_data_loader(
        transformed_train_ds,
        lightning_module,
        shuffle_buffer_length=None,
    )

    callbacks = []
    early_stopping_callback = None
    if args.early_stopping_patience > 0:
        early_stopping_callback = TrainLossEarlyStopping(
            patience=args.early_stopping_patience,
            min_delta=args.early_stopping_min_delta,
        )
        callbacks.append(early_stopping_callback)

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if device.type == "cuda" else "mps" if device.type == "mps" else "cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        callbacks=callbacks,
        deterministic=args.deterministic,
    )
    trainer.fit(lightning_module, train_dataloaders=train_loader)

    adapter_dir = build_adapter_dir(
        args.output_dir / "lag-llama-full-finetune",
        args.train_csv,
        args.test_csv,
        args.run_name,
    )
    adapter_dir.mkdir(parents=True, exist_ok=True)
    torch.save(lightning_module.model.state_dict(), adapter_dir / "full_model.pt")
    print(f"Full fine-tuned model has been saved to: {adapter_dir}")
    return estimator, lightning_module, adapter_dir


def predict_with_trained_module(args, estimator, lightning_module) -> Path:
    test_ds, test_df = csv_to_lag_llama_dataset(
        args.test_csv,
        lookback=args.lookback,
        context_length=args.context_length,
        limit=args.limit_test,
    )
    transformation = estimator.create_transformation()
    predictor = estimator.create_predictor(transformation, lightning_module)
    forecast_it, _ = make_evaluation_predictions(
        dataset=test_ds,
        predictor=predictor,
        num_samples=args.num_samples,
    )

    forecasts = []
    for idx, forecast in enumerate(forecast_it, start=1):
        forecasts.append(forecast)
        if args.progress_every and (
            idx == 1 or idx % args.progress_every == 0 or idx == len(test_df)
        ):
            print(f"Completed few-shot prediction: {idx}/{len(test_df)}", flush=True)

    output_csv_path = save_predictions_to_csv(
        df=test_df,
        forecasts=forecasts,
        input_path=args.test_csv,
        output_dir=args.output_dir,
        output_suffix=FEW_SHOT_OUTPUT_SUFFIX,
        prediction_length=args.horizon,
    )
    print(f"few-shot prediction results have been saved to: {output_csv_path}")
    return output_csv_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=CKPT_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument(
        "--dtype",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="float32",
        help="Accepted for CLI consistency; Lag-Llama keeps the checkpoint/model default dtype.",
    )
    parser.add_argument("--lookback", type=int, default=LOOKBACK)
    parser.add_argument(
        "--context-length",
        type=int,
        default=DEFAULT_CONTEXT_LENGTH,
        help=(
            "Number of latest X columns used as Lag-Llama context. "
            "--lookback still controls how many X columns are expected in the CSV."
        ),
    )
    parser.add_argument("--horizon", type=int, default=PREDICTION_LENGTH)
    parser.add_argument("--num-samples", type=int, default=20)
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
    parser.add_argument("--progress-every", type=int, default=DEFAULT_PROGRESS_EVERY)
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.resolved_device = resolve_device(args.device)
    set_random_seed(args.seed, args.deterministic)
    print(f"Training data: {args.train_csv}")
    print(f"Test data: {args.test_csv}")
    print(f"Original checkpoint: {args.checkpoint}")
    print(f"lookback={args.lookback}, context_length={args.context_length}")
    print(f"random seed: {args.seed}")
    if args.dtype != "auto":
        print("Lag-Llama dtype follows checkpoint/model defaults; --dtype is recorded only.")

    start_time = time.time()
    estimator, lightning_module, _ = train_full(args)
    predict_with_trained_module(args, estimator, lightning_module)
    print(f"full fine-tuning completed, total time: {time.time() - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
