"""
TIMESTRAL WITH COVARIATES (other markets as extra inputs), zero-shot

Question: does Timestral forecast an asset better when it can also see related markets?
(Prof. Mani's suggestion: global inputs such as a market factor and a volatility gauge.)

Timestral's forecast() accepts "past covariates": extra series that are shown over the same
250 days of history (not the future). Three versions, same 60 test windows:
  no_cov      Timestral as before, the asset's own 250 days only
  peers       + the other markets in the same group, each as an extra input series
  factor_vol  + 2 summary inputs: the group's market factor (average of the standardized peer
              returns, like a first principal component) and a volatility gauge (its 20-day rolling std)

Which markets: our CSVs have no dates, so markets can only be lined up day by day when their
files have exactly the same number of rows (same trading calendar). Checked by correlation
(e.g. NASDAQ vs S&P500 = 0.95 on the same day, about 0 when shifted by one day). Groups used:
  G7 FX (7 pairs), Asian FX (KRW, SGD, THB, VND), USD_BRL + USD_CNH, USD_MXN + USD_ZAR,
  NASDAQ + S&P500, Hui Xian + Yuexiu (Hong Kong REITs)
A group is skipped if its members don't move together on the same day (|corr| < 0.2).

No look-ahead (Prof. Mani: "use trailing information on a walk-forward basis"), checked in code with
experiments/leakage_checks.py before anything is forecast:
  - past-only: covariates are the other markets' same 250 PAST days (X columns only, never Y), and
    assert_past_only() stops the run if a covariate array is longer than the history window
  - alignment: over each full series, same-day correlation must be well above the one-day-shifted
    correlation (a shifted market would leak tomorrow's move); plus the original test-window check
  - currency triangles: if the target and two inputs form a triangle (e.g. GBP_USD + GBP_JPY + USD_JPY),
    one input of the pair is dropped. None occur in our groups (all pairs are against the US dollar)
  Results of these checks: outputs/probabilistic/timestral_cov/leakage_log.csv

Output: outputs/probabilistic/timestral_cov/<version>/<category>/<name>.csv  (9 quantiles, as in probabilistic.py)
Run from inside the timestral folder:   uv run python timestral_covariates.py
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "experiments"))

import numpy as np
import pandas as pd

from leakage_checks import alignment, assert_past_only, drop_triangles, full_series, window_alignment
from probabilistic import HORIZON, OUT, X_COLS, interpolate_levels, save
from timestral_all_datasets import BATCH_SIZE, load_model

PROJECT = Path(__file__).resolve().parent.parent
MANIFEST = pd.read_csv(PROJECT / "outputs" / "all_datasets" / "manifest.csv")
GROUPS = {
    "G7 FX": ["AUD_USD", "EUR_USD", "GBP_USD", "NZD_USD", "USD_CAD", "USD_CHF", "USD_JPY"],
    "Asian FX": ["USD_KRW", "USD_SGD", "USD_THB", "USD_VND"],
    "BRL+CNH": ["USD_BRL", "USD_CNH"],
    "MXN+ZAR": ["USD_MXN", "USD_ZAR"],
    "US equities": ["NASDAQ", "S&P500"],
    "HK REITs": ["Hui Xian Real Estate", "Yuexiu Real Estate"],
}
VERSIONS = ["no_cov", "peers", "factor_vol"]


def row(short):
    m = MANIFEST[MANIFEST["name"].isin([f"{short} Historical Data", f"{short} Stock Price History"])]
    return m.iloc[0]


def test_x(d):
    """The 250 PAST days of each test window (X columns only; the Y columns are the future and are never read)."""
    return pd.read_csv(PROJECT / d.test_csv)[X_COLS].to_numpy("float32")


def zscore(a):
    s = a.std(axis=-1, keepdims=True)
    return (a - a.mean(axis=-1, keepdims=True)) / np.where(s > 0, s, 1)


def factor_vol(peers):
    """peers (B, C, T) -> (B, 2, T): market factor and its 20-day rolling volatility."""
    f = np.nanmean(zscore(peers), axis=1)                              # (B, T)
    vol = pd.DataFrame(f.T).rolling(20, min_periods=2).std().bfill().to_numpy().T
    return np.stack([f, vol], axis=1).astype(np.float32)


def forecast(model, x, cov=None):
    out = []
    for s in range(0, len(x), BATCH_SIZE):
        assert_past_only(x[s:s + BATCH_SIZE], None if cov is None else cov[s:s + BATCH_SIZE])
        kw = {} if cov is None else {"past_covariates": cov[s:s + BATCH_SIZE]}
        f = model.forecast(np.asarray(x[s:s + BATCH_SIZE]), prediction_length=HORIZON, **kw)
        q = f.quantiles.detach().cpu().numpy()[:, 0].transpose(0, 2, 1)          # (B, Q, H)
        out.append(interpolate_levels(q, f.quantile_levels))
    return np.concatenate(out)


if __name__ == "__main__":
    model = load_model()
    print("Timestral supports covariates:", model.supports_covariates, flush=True)
    if not model.supports_covariates:
        raise SystemExit("This Timestral checkpoint does not accept covariates.")
    log, leak_log = [], []
    (OUT / "timestral_cov").mkdir(parents=True, exist_ok=True)
    for group, members in GROUPS.items():
        ds = {s: row(s) for s in members}
        if len({int(d.total_rows) for d in ds.values()}) != 1:
            print(f"skip {group}: different row counts", flush=True)
            continue
        xs = {s: test_x(d) for s, d in ds.items()}
        aligned, table = alignment({s: full_series(d.source_csv) for s, d in ds.items()})
        same_day = window_alignment(xs)
        shifted = table[["b_one_day_ahead", "b_one_day_behind"]].abs().max(axis=1).mean()
        print(f"{group}: same-day |corr| full series {table.same_day.abs().mean():.2f} (shifted one day {shifted:.2f}), "
              f"test windows {same_day:.2f}", flush=True)
        leak_log.append({"group": group, "same_day_full": table.same_day.abs().mean(), "shifted_one_day": shifted,
                         "same_day_test_windows": same_day, "used": aligned and same_day >= 0.2})
        if not aligned or same_day < 0.2:
            print(f"skip {group}: not aligned", flush=True)
            continue
        for s, d in ds.items():
            inputs = drop_triangles(d["name"], [ds[p]["name"] for p in members if p != s])
            peers = np.stack([xs[p] for p in members if p != s and ds[p]["name"] in inputs], axis=1)   # (B, C, 250)
            covs = {"no_cov": None, "peers": peers, "factor_vol": factor_vol(peers)}
            for v in VERSIONS:
                path = OUT / "timestral_cov" / v / d.category / f"{d['name']}.csv"
                if path.exists():
                    continue
                try:
                    save(forecast(model, xs[s], covs[v]), path)
                    status = "ok"
                except Exception as e:
                    status = f"failed: {type(e).__name__}: {str(e)[:200]}"
                log.append({"group": group, "name": d["name"], "version": v, "status": status})
                print(f"  {s:22s} {v:10s} {status}", flush=True)
    pd.DataFrame(log).to_csv(OUT / "timestral_cov" / "run_log.csv", mode="a", index=False,
                             header=not (OUT / "timestral_cov" / "run_log.csv").exists())
    pd.DataFrame(leak_log).to_csv(OUT / "timestral_cov" / "leakage_log.csv", index=False)
    print("TIMESTRAL COVARIATES DONE", flush=True)
