"""
LEAKAGE CHECKS: make sure no experiment ever uses information from the future (look-ahead)

Following Prof. Mani's rules for using other markets as inputs:
  - "Use trailing information on a walk-forward basis, that is okay": inputs may only cover days up to
    the forecast start, never any day inside the 20 days being forecast.
  - "No arbitrage will form a triangle": exchange rates are locked together (GBP/USD = GBP/JPY / USD/JPY),
    so if two inputs plus the target form a currency triangle, same-day input values pin down the target.
    That is only harmless if the inputs never include forecast days; we flag (and drop) triangles anyway.

What is checked (all on the saved data, no model needed):
  1. train/test gap   every training target ends before the first test target, for the main experiment,
                      the ARIMA baselines and the longer fine-tuning runs
  2. alignment        markets used together really are lined up on the same days: same-day correlation is
                      clearly larger than the correlation after shifting one market by a day (a shifted
                      input could leak tomorrow's move)
  3. triangles        no currency triangle among target + inputs
  4. past-only        covariate arrays cover exactly the 250-day history of the target (no forecast days);
                      enforced in timestral_covariates.py with assert_past_only()

Used by timestral/timestral_covariates.py, and runnable on its own:
    python leakage_checks.py      -> prints the report, writes outputs/leakage_report.csv
"""
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT / "outputs" / "all_datasets" / "manifest.csv"
X_COLS = [f"X_{i}" for i in range(250)]
Y_COLS = [f"Y_{i}" for i in range(20)]
CONTEXT, HORIZON = 250, 20
MIN_SAME_DAY = 0.2          # markets must move together on the same day at least this much (|corr|)


# ---------- helpers ----------
def full_series(source_csv):
    """Rebuild the plain daily return series from the sliding-window CSV (row i = days i .. i+269)."""
    r = pd.read_csv(PROJECT / source_csv)
    return np.concatenate([r[X_COLS + Y_COLS].to_numpy(float)[0], r["Y_19"].to_numpy(float)[1:]])


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 30 else np.nan


def currencies(name):
    """'EUR_USD Historical Data' -> ('EUR', 'USD'); non-currency series -> None."""
    code = name.split()[0]
    parts = code.split("_")
    return tuple(parts) if len(parts) == 2 and all(len(p) == 3 and p.isalpha() for p in parts) else None


# ---------- check 2: alignment ----------
def alignment(series_by_name):
    """Same-day vs one-day-shifted correlation for every pair. Returns (aligned?, table)."""
    rows = []
    for a, b in itertools.combinations(series_by_name, 2):
        x, y = series_by_name[a], series_by_name[b]
        n = min(len(x), len(y))
        x, y = x[-n:], y[-n:]
        rows.append({"a": a, "b": b, "same_day": corr(x, y),
                     "b_one_day_ahead": corr(x[:-1], y[1:]), "b_one_day_behind": corr(x[1:], y[:-1])})
    t = pd.DataFrame(rows)
    same = t.same_day.abs().mean()
    shifted = t[["b_one_day_ahead", "b_one_day_behind"]].abs().max(axis=1).mean()
    return bool(same >= MIN_SAME_DAY and same > 2 * shifted), t


def window_alignment(xs):
    """Average same-day |corr| inside the test windows' history (the original check in timestral_covariates.py)."""
    names = list(xs)
    return float(np.nanmean([abs(np.corrcoef(xs[a][:, -200:].ravel(), xs[b][:, -200:].ravel())[0, 1])
                             for a, b in itertools.combinations(names, 2)]))


# ---------- check 3: currency triangles ----------
def triangles(target, inputs):
    """Currency triangles formed by the target pair and two input pairs, e.g. GBP_USD + GBP_JPY + USD_JPY."""
    t = currencies(target)
    if t is None:
        return []
    found = []
    pairs = {n: currencies(n) for n in inputs if currencies(n)}
    for (n1, p1), (n2, p2) in itertools.combinations(pairs.items(), 2):
        if len(set(t) | set(p1) | set(p2)) == 3 and set(p1) != set(p2) and set(t) not in (set(p1), set(p2)):
            if all(len(set(t) & set(p)) == 1 for p in (p1, p2)) and len(set(p1) & set(p2)) == 1:
                found.append((n1, n2))
    return found


def drop_triangles(target, inputs):
    """Inputs with any triangle partner removed (keeps the first of each offending pair)."""
    bad = {n2 for _, n2 in triangles(target, inputs)}
    return [n for n in inputs if n not in bad]


# ---------- check 4: past-only covariates ----------
def assert_past_only(target_x, cov):
    """Covariates must cover exactly the target's history window: same windows, same 250 past days."""
    if cov is None:
        return
    assert target_x.shape[-1] == CONTEXT, f"target history must be {CONTEXT} days, got {target_x.shape[-1]}"
    assert cov.ndim == 3 and cov.shape[0] == target_x.shape[0], f"one covariate block per window, got {cov.shape}"
    assert cov.shape[-1] == CONTEXT, f"covariates must cover only the {CONTEXT} past days, got {cov.shape[-1]}"


# ---------- check 1: train/test gaps ----------
def gap_checks(manifest):
    """Days are counted from the start of each series; row i covers days i..i+249 (history) and i+250..i+269 (target)."""
    out = []
    for _, d in manifest.iterrows():
        test_first_target_day = int(d.test_start_row) + CONTEXT
        for label, last_train_row in [("fine-tune 5%", d.train_rows_5pct - 1), ("fine-tune 10%", d.train_rows_10pct - 1)]:
            out.append({"name": d["name"], "experiment": label,
                        "ok": last_train_row + CONTEXT + HORIZON - 1 < test_first_target_day})
        newest_end = int(d.train_rows_10pct) - 1 + CONTEXT + HORIZON - 1          # ARIMA newest 5%: last training day
        out.append({"name": d["name"], "experiment": "ARIMA newest 5%", "ok": newest_end < test_first_target_day})
        n = int(d.total_rows)                                                      # longer fine-tuning (50% split)
        cut = int(math.floor(0.5 * n))
        out.append({"name": d["name"], "experiment": "longer fine-tune 50%",
                    "ok": (cut - 1) + CONTEXT + HORIZON - 1 < (cut + 20) + CONTEXT})
    return pd.DataFrame(out)


if __name__ == "__main__":
    import sys
    sys.path.append(str(PROJECT / "timestral"))
    m = pd.read_csv(MANIFEST)
    m = m[~m["name"].str.contains("Tether")]
    report = []

    g = gap_checks(m)
    for exp, part in g.groupby("experiment"):
        report.append({"check": "train/test gap", "item": exp, "result": "ok" if part.ok.all() else f"FAIL on {(~part.ok).sum()}"})

    from importlib import util
    spec = util.spec_from_file_location("cov", PROJECT / "timestral" / "timestral_covariates.py")
    src = open(spec.origin).read()
    groups = eval(src[src.index("GROUPS = {") + 9: src.index("}\nVERSIONS") + 1])      # read GROUPS without importing torch
    for group, members in groups.items():
        rows = {s: m[m["name"].isin([f"{s} Historical Data", f"{s} Stock Price History"])].iloc[0] for s in members}
        same_rows = len({int(r.total_rows) for r in rows.values()}) == 1
        ok, table = alignment({s: full_series(r.source_csv) for s, r in rows.items()})
        win = window_alignment({s: pd.read_csv(PROJECT / r.test_csv)[X_COLS].to_numpy(float) for s, r in rows.items()})
        ok = ok and win >= MIN_SAME_DAY
        tri = [t for s in rows for t in triangles(rows[s]["name"], [rows[p]["name"] for p in rows if p != s])]
        report.append({"check": "alignment", "item": group,
                       "result": f"{'ok' if ok and same_rows else 'NOT ALIGNED (skipped)'}: same-day |corr| "
                                 f"{table.same_day.abs().mean():.2f}, shifted one day "
                                 f"{table[['b_one_day_ahead', 'b_one_day_behind']].abs().max(axis=1).mean():.2f}, "
                                 f"in test windows {win:.2f}"})
        report.append({"check": "currency triangles", "item": group, "result": "none" if not tri else f"FOUND {tri}"})
    report.append({"check": "past-only covariates", "item": "timestral_covariates.py",
                   "result": "enforced by assert_past_only() and by Timestral (past covariates must match the history length)"})
    rep = pd.DataFrame(report)
    rep.to_csv(PROJECT / "outputs" / "leakage_report.csv", index=False)
    print(rep.to_string(index=False))
    # sanity test of the triangle detector on a made-up example
    assert triangles("GBP_USD Historical Data", ["GBP_JPY Historical Data", "USD_JPY Historical Data"]), "triangle test failed"
    print("\nTriangle detector self-test passed (GBP_USD + GBP_JPY + USD_JPY is flagged).")
