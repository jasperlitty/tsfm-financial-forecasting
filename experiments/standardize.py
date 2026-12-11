"""
PER-WINDOW STANDARDIZATION (matches Standard Chartered's predict_standardized.py)

Each 250-day context window is z-scored on its own (like sklearn's StandardScaler fitted to that one
window: subtract its mean, divide by its population std). The model forecasts in standardized units,
and the forecast is turned back into returns with that window's mean and std.

Switch it on for any model runner with the environment variable STANDARDIZE=1. Results then go to
"<method>_standardized" folders, so the earlier (unstandardized) runs are kept.
"""

import os

import numpy as np

ENABLED = os.environ.get("STANDARDIZE", "0") == "1"
SUFFIX = "_standardized" if ENABLED else ""


def fit(contexts):
    """contexts (N, T) -> (standardized contexts, means (N,1), scales (N,1))."""
    contexts = np.asarray(contexts, dtype=np.float32)
    means = contexts.mean(axis=1, keepdims=True)
    scales = contexts.std(axis=1, keepdims=True)      # population std, like StandardScaler
    scales[scales == 0] = 1.0                           # StandardScaler leaves constant windows unscaled
    return ((contexts - means) / scales).astype(np.float32), means, scales


def apply(values, means, scales):
    """Standardize targets (e.g. training Y) with the statistics of their own context window."""
    return ((np.asarray(values, dtype=np.float32) - means) / scales).astype(np.float32)


def invert(predictions, means, scales):
    """Standardized forecasts (N, H) -> forecasts in return units."""
    return (np.asarray(predictions, dtype=np.float32) * scales + means).astype(np.float32)
