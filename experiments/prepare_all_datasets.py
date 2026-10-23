"""
PREPARE THE ALL-DATASETS EXPERIMENT

For every CSV in datasets/ (73 files, 8 asset classes):
  - train rows  = the first 5% or first 10% of the file (oldest windows)
  - test rows   = 60 windows, starting 20 rows after the 10% cut
                  (the 20-row gap means no training target overlaps a test target)
The same test windows are used for every model, method and training size.

Writes:
  outputs/all_datasets/test_slices/<category>/<name>.csv   (the 60 test windows)
  outputs/all_datasets/manifest.csv                       (one row per dataset)

Run:
    python prepare_all_datasets.py
"""

import math
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "datasets"
OUT = PROJECT / "outputs" / "all_datasets"
SLICES = OUT / "test_slices"

FRACTIONS = [0.05, 0.10]
GAP = 20          # = forecast length, so train and test targets never overlap
TEST_ROWS = 60

rows = []
for csv in sorted(DATA.glob("*/*.csv")):
    df = pd.read_csv(csv)
    n = len(df)
    train_n = {f: math.ceil(f * n) for f in FRACTIONS}
    test_start = train_n[max(FRACTIONS)] + GAP
    test = df.iloc[test_start:test_start + TEST_ROWS]

    out = SLICES / csv.parent.name / csv.name
    out.parent.mkdir(parents=True, exist_ok=True)
    test.to_csv(out, index=False)

    rows.append({
        "category": csv.parent.name,
        "name": csv.stem,
        "source_csv": str(csv.relative_to(PROJECT)),
        "test_csv": str(out.relative_to(PROJECT)),
        "total_rows": n,
        "train_rows_5pct": train_n[0.05],
        "train_rows_10pct": train_n[0.10],
        "test_start_row": test_start,
        "test_rows": len(test),
    })

manifest = pd.DataFrame(rows)
manifest.to_csv(OUT / "manifest.csv", index=False)
print(manifest.groupby("category").size().to_string())
print(f"\n{len(manifest)} datasets. Train rows (5%): {manifest.train_rows_5pct.min()}-{manifest.train_rows_5pct.max()}, "
      f"(10%): {manifest.train_rows_10pct.min()}-{manifest.train_rows_10pct.max()}")
print(f"Saved: {OUT / 'manifest.csv'}")
