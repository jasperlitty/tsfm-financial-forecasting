import argparse
import gc
import shutil
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from common import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_NAME,
    FREQ,
    LOOKBACK,
    OUTPUT_DIR,
    PREDICTION_LENGTH,
    check_columns,
    clean_columns,
    output_columns,
    read_supervised_csv,
    save_forecast_csv,
    x_columns,
    y_columns,
)


MODEL_DIR = Path(__file__).resolve().parent
FINETUNE_MODEL_DIR = OUTPUT_DIR / "chronos_bolt_mini_finetuned_models"
OUTPUT_SUFFIX = "_chronos_few-shot"

DEFAULT_FINE_TUNE_STEPS = 20
DEFAULT_FINE_TUNE_BATCH_SIZE = 1
DEFAULT_FINE_TUNE_LR = 1e-5
DEFAULT_INFERENCE_BATCH_SIZE = 8
DEFAULT_TIME_LIMIT = 1800


def require_runtime_dependencies() -> None:
    missing = []
    for module_name in ("torch", "pandas", "autogluon.timeseries"):
        try:
            __import__(module_name)
        except ImportError:
            missing.append(module_name)
    if missing:
        raise ImportError(
            "Missing Chronos fine-tuning dependencies: "
            + ", ".join(missing)
            + ". Install `autogluon.timeseries`, `chronos-forecasting`, `torch`, "
            + "`pandas`, and `numpy`."
        )


def supervised_train_csv_to_tsdf(
    train_csv: Path,
    lookback: int,
    horizon: int,
    freq: str,
    limit_train: Optional[int],
):
    from autogluon.timeseries import TimeSeriesDataFrame

    train_df = clean_columns(pd.read_csv(train_csv))
    if limit_train is not None:
        train_df = train_df.head(limit_train)

    x_cols = x_columns(lookback)
    y_cols = y_columns(horizon)
    check_columns(train_df, x_cols + y_cols, train_csv.name)

    values = train_df[x_cols + y_cols].to_numpy(dtype=np.float32)
    if np.isnan(values).any() or np.isinf(values).any():
        raise ValueError(f"{train_csv.name} contains NaN or Inf.")

    timestamps = pd.date_range(
        start="2000-01-01",
        periods=lookback + horizon,
        freq=freq,
    )
    long_df = pd.DataFrame(
        {
            "item_id": np.repeat([f"train_{i}" for i in range(len(train_df))], len(timestamps)),
            "timestamp": np.tile(timestamps, len(train_df)),
            "target": values.reshape(-1),
        }
    )
    return TimeSeriesDataFrame.from_data_frame(
        long_df,
        id_column="item_id",
        timestamp_column="timestamp",
    )


def supervised_test_csv_to_tsdf(
    test_csv: Path,
    lookback: int,
    horizon: int,
    freq: str,
    limit_test: Optional[int],
):
    from autogluon.timeseries import TimeSeriesDataFrame

    test_df, contexts, _ = read_supervised_csv(
        test_csv,
        lookback=lookback,
        horizon=horizon,
        require_y=False,
        limit=limit_test,
    )
    timestamps = pd.date_range(start="2000-01-01", periods=lookback, freq=freq)
    long_df = pd.DataFrame(
        {
            "item_id": np.repeat([f"test_{i}" for i in range(len(test_df))], len(timestamps)),
            "timestamp": np.tile(timestamps, len(test_df)),
            "target": contexts.reshape(-1),
        }
    )
    test_tsdf = TimeSeriesDataFrame.from_data_frame(
        long_df,
        id_column="item_id",
        timestamp_column="timestamp",
    )
    return test_tsdf, test_df


def autogluon_predictions_to_array(predictions, n_rows: int, horizon: int) -> np.ndarray:
    pred_df = predictions.reset_index()
    if "mean" in pred_df.columns:
        point_col = "mean"
    elif "0.5" in pred_df.columns:
        point_col = "0.5"
    else:
        raise ValueError(
            "Could not find point forecast column. "
            f"Available columns: {pred_df.columns.tolist()}"
        )

    pred_df["row_id"] = (
        pred_df["item_id"].astype(str).str.replace("test_", "", regex=False).astype(int)
    )
    pred_df = pred_df.sort_values(["row_id", "timestamp"])
    pred_df["horizon"] = pred_df.groupby("row_id").cumcount()

    wide_pred = pred_df.pivot(index="row_id", columns="horizon", values=point_col)
    wide_pred = wide_pred.reindex(range(n_rows)).iloc[:, :horizon]
    predictions_array = wide_pred.to_numpy(dtype=np.float32)
    if predictions_array.shape != (n_rows, horizon):
        raise ValueError(
            f"Prediction shape {predictions_array.shape} does not match {(n_rows, horizon)}"
        )
    return predictions_array


def default_model_dir(train_csv: Path, test_csv: Path, model_name: str) -> Path:
    stem = f"{test_csv.stem}_{model_name}".replace("/", "_").replace(" ", "_")
    return FINETUNE_MODEL_DIR / stem


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--lookback", type=int, default=LOOKBACK)
    parser.add_argument("--horizon", type=int, default=PREDICTION_LENGTH)
    parser.add_argument("--freq", default=FREQ)
    parser.add_argument("--fine-tune-steps", type=int, default=DEFAULT_FINE_TUNE_STEPS)
    parser.add_argument("--fine-tune-batch-size", type=int, default=DEFAULT_FINE_TUNE_BATCH_SIZE)
    parser.add_argument("--fine-tune-lr", type=float, default=DEFAULT_FINE_TUNE_LR)
    parser.add_argument("--inference-batch-size", type=int, default=DEFAULT_INFERENCE_BATCH_SIZE)
    parser.add_argument("--time-limit", type=int, default=DEFAULT_TIME_LIMIT)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-test", type=int, default=None)
    parser.add_argument("--keep-existing-model-dir", action="store_true")
    parser.add_argument("--verbosity", type=int, default=3)
    return parser.parse_args()


def run_finetune(args) -> Path:
    import torch
    from autogluon.timeseries import TimeSeriesPredictor

    model_dir = args.model_dir or default_model_dir(args.train_csv, args.test_csv, args.model_name)
    if model_dir.exists() and not args.keep_existing_model_dir:
        print(f"removing existing model directory: {model_dir}", flush=True)
        shutil.rmtree(model_dir)

    print(f"preparing training data: {args.train_csv}", flush=True)
    data_start = time.perf_counter()
    train_tsdf = supervised_train_csv_to_tsdf(
        train_csv=args.train_csv,
        lookback=args.lookback,
        horizon=args.horizon,
        freq=args.freq,
        limit_train=args.limit_train,
    )
    print(f"preparing test data: {args.test_csv}", flush=True)
    test_tsdf, test_df = supervised_test_csv_to_tsdf(
        test_csv=args.test_csv,
        lookback=args.lookback,
        horizon=args.horizon,
        freq=args.freq,
        limit_test=args.limit_test,
    )
    print(f"data prep seconds: {time.perf_counter() - data_start:.2f}", flush=True)

    torch.set_grad_enabled(True)
    predictor = TimeSeriesPredictor(
        prediction_length=args.horizon,
        target="target",
        freq=args.freq,
        path=str(model_dir),
    )

    fit_start = time.perf_counter()
    predictor.fit(
        train_data=train_tsdf,
        hyperparameters={
            "Chronos": {
                "model_path": args.model_id,
                "device": "cpu",
                "fine_tune": True,
                "fine_tune_steps": args.fine_tune_steps,
                "fine_tune_batch_size": args.fine_tune_batch_size,
                "fine_tune_lr": args.fine_tune_lr,
                "context_length": args.lookback,
                "batch_size": args.inference_batch_size,
            }
        },
        enable_ensemble=False,
        time_limit=args.time_limit,
        verbosity=args.verbosity,
    )
    print(f"fine tune seconds: {time.perf_counter() - fit_start:.2f}", flush=True)

    pred_start = time.perf_counter()
    predictions = predictor.predict(test_tsdf)
    print(f"test forecast seconds: {time.perf_counter() - pred_start:.2f}", flush=True)
    y_pred = autogluon_predictions_to_array(
        predictions=predictions,
        n_rows=len(test_df),
        horizon=args.horizon,
    )

    output_csv = save_forecast_csv(
        df=test_df,
        predictions=y_pred,
        input_csv=args.test_csv,
        output_dir=args.output_dir,
        output_path=args.output_path,
        lookback=args.lookback,
        horizon=args.horizon,
        suffix=OUTPUT_SUFFIX,
    )

    del predictor
    gc.collect()
    return output_csv


def main() -> None:
    args = parse_args()
    require_runtime_dependencies()
    output_csv = run_finetune(args)
    print(f"Chronos few-shot fine-tuned predictions saved to: {output_csv}")


if __name__ == "__main__":
    main()

