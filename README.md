# Fine-tuning time-series foundation models for financial forecasting

**Jasper Lin** · Carnegie Mellon University, School of Computer Science · Advisor: Prof. Ganesh Mani ·
Collaborator: Joyjit Chattoraj (Standard Chartered) · In collaboration with Standard Chartered and A*STAR

**📄 [Research write-up](https://jasperlitty.github.io/tsfm-financial-forecasting/research_writeup.html)** ·
**🖼️ [Poster (PDF)](docs/poster.pdf)**

Does fine-tuning a pre-trained time-series foundation model (TSFM) on financial data make it forecast better
than using it as-is (zero-shot)? This repo benchmarks seven TSFMs on 72 daily financial return series
(8 asset classes), for both point forecasts and risk (probabilistic) forecasts.

Models: Chronos-2 (`autogluon/chronos-2-small`), TimesFM 2.5 (`google/timesfm-2.5-200m-transformers`),
Toto (`Datadog/Toto-2.0-313m`), Moirai 2.0 (`Salesforce/moirai-2.0-R-small`), Sundial (`thuml/sundial-base-128m`),
Lag-Llama, and Mistral's Timestral (`mistralai/Timestral-209M`).
Baselines: predict 0%, naive (repeat last day), averages of the last 5 / 20 days, ARIMA;
for risk forecasts, the past-year spread and recent volatility.

## Main findings

| Finding | Evidence |
|---|---|
| No model beats predicting a 0% return | Best: Chronos-2 0.678, Timestral 0.679 vs 0% at 0.675 (MASE, naive = 1); every model significantly worse (p < 0.02) |
| Fine-tuning doesn't help point forecasts | Short runs barely move most models; long runs (50% of data, 400–1,000 steps) are worse by 1–28% |
| Small, real edge on risk forecasts | CRPS (past-year spread = 1): Chronos-2 0.988 (better on 45/72, p < 0.005), Timestral 0.989 |
| Fine-tuning mostly resizes forecast ranges | Helps TimesFM's over-wide ranges (1.001 → 0.993), slightly hurts Chronos-2 (0.988 → 0.992) |
| Related markets help Timestral, zero-shot | Lower error on 11/15 series (point, p = 0.022) and 10/15 (risk, p = 0.018), mostly G7 currencies |
| Regimes matter for calibration (early look) | Sundial holds only 52% of returns in volatile, trending markets; Chronos-2 / Timestral stay at 79–88% |

All tests are walk-forward; `experiments/leakage_checks.py` checks train/test gaps, day alignment of markets used
together, currency triangles and past-only covariates (report: `outputs/leakage_report.csv`).
`experiments/verify_poster_claims.py` re-checks every number on the poster and write-up.

This project used Anthropic's Claude (Claude Opus 5.5) as an AI assistant for writing and debugging code, checking
analyses, making figures and the poster, and editing the write-up (Anthropic, 2026, https://www.anthropic.com/claude).

![Poster](docs/images/poster_preview.png)

## Data and setup

- 73 datasets in 8 asset classes (Crypto 6, Equities 6, ETF 5, MSCI 19, EM 14, G7 8, REIT 5, Rates 10); Tether is skipped (data errors), leaving 72.
  The raw CSVs are **not included** in this repo.
- Each row has 270 columns: `X_0`–`X_249` (250 days of daily log returns) and `Y_0`–`Y_19` (the next 20 days).
  Rows are sliding windows, shifted 1 day apart, oldest first.
- Split per dataset (`experiments/prepare_all_datasets.py` → `outputs/all_datasets/manifest.csv`):
  - **Train:** the oldest 5% or 10% of rows.
  - **Gap:** 20 rows after the 10% cut.
  - **Test:** the next 60 rows. The test rows are the same for every method.
- Methods per model: zero-shot, LoRA 5% / 10%, full fine-tune 5% / 10%.
  Settings: 3 epochs, batch 64, seed 42, LoRA lr 1e-3, full lr 1e-5.
- Metrics (`experiments/score_all_datasets.py`):
  - **RMSE**
  - **MASE** (Standard Chartered's definition): for each of the 20 forecast days, model MAE ÷ MAE of the naive
    "repeat the last day" forecast, averaged over the 20 days, so naive = 1.0. The earlier definition
    (MAE ÷ MAE of predicting 0%) is kept as the `mase_vs_zero` column.
  - **CRPS** from 9 quantiles (`experiments/score_probabilistic.py`), relative to the past-year spread (= 1),
    plus 80%-range coverage and a downside (10% quantile) skill score.
  - **MASE (BForTFin style)**, column `mase_bfortfin_style` in `all_results.csv`: per window, MAE ÷ the
    mean |x_t − x_(t−1)| of its 250-day history, averaged over windows. It is only for comparing with the
    BForTFin / TailDART paper. Naive is not 1 here (0.568 on average).

## Repo layout

| Path | What it is |
|---|---|
| `docs/` | Research write-up (GitHub Pages site), poster PDF and figures |
| `experiments/prepare_all_datasets.py` | Builds the manifest and test slices |
| `experiments/all_datasets_runner.py` | Shared train/predict loop used by the model runners |
| `<model>/<model>_all_datasets.py` | Runs the 5 methods on all 73 datasets for that model |
| `lag-llama/lag_llama_all_datasets.py` | Lag-Llama runner with the prediction fix (see below) |
| `experiments/arima_baseline.py` | ARIMA(p,0,q) baseline, order chosen by AIC on the training days |
| `experiments/score_all_datasets.py` | Scores everything with Standard Chartered's MASE → `outputs/all_datasets/all_results.csv` |
| `experiments/standardize.py` | Per-window z-scoring (`STANDARDIZE=1`), as in Standard Chartered's code |
| `moirai/moirai_all_datasets.py` | Moirai 2.0 zero-shot, matching Standard Chartered's sample code |
| `timestral/timestral_all_datasets.py` | Timestral-209M (Mistral) zero-shot, plain and standardized |
| `timestral/timestral_covariates.py` | Timestral zero-shot with other markets as past-only inputs (covariates), 15 aligned series |
| `experiments/leakage_checks.py` | Look-ahead checks: train/test gaps, same-day alignment of markets used together, currency triangles, past-only covariates → `outputs/leakage_report.csv` |
| `experiments/run_timestral_mac.py` | One-click launcher for the Timestral runs + scoring |
| `experiments/longer_finetune.py` | Longer fine-tuning: 50% training data, 400 / 1,000 updates, walk-forward test |
| `experiments/run_longer_finetune_mac.py` | One-click launcher for longer fine-tuning (Chronos + TimesFM) |
| `experiments/score_longer_finetune.py`, `arima_longer.py` | Scoring and ARIMA baseline for the longer experiment |
| `experiments/run_sc_match_mac.py` | One-click launcher: standardized zero-shot for all models + Moirai |
| `experiments/make_all_datasets_charts.py` | Main charts → `outputs/figures/all_*.png` |
| `experiments/make_per_dataset_chart.py` | One dot per dataset → `outputs/figures/per_dataset_mase.png` |
| `experiments/stationarity_tests.py` | ADF + KPSS tests → `outputs/stationarity/`, `outputs/figures/stationarity.png` |
| `experiments/safe_finetune.py`, `*_safe_finetune.py` | "Safe fine-tuning" (validation-based choice, falls back to zero-shot) |
| `<model>/predict.py`, `<model>/finetune.py` | Team helper scripts the runners import |
| `outputs/all_datasets/<model>/<method>/<category>/<name>.csv` | Predictions (60 rows × `Y_0`–`Y_19`) |

Model weights are not included. `lag-llama.ckpt` comes from the Lag-Llama Hugging Face repo, and the
other models download from Hugging Face on first run. Each model folder has its own `uv` environment
(`pyproject.toml` / `uv.lock`).

Pipeline order:

1. `prepare_all_datasets.py`
2. The model runners and `arima_baseline.py`
3. `score_all_datasets.py`
4. `make_all_datasets_charts.py`

## Which outputs are current

- **Current (naive = 1 MASE):**
  - `outputs/figures/`: `all_overall_mase.png`, `all_by_asset_class.png`, `all_win_rates.png`,
    `all_training_time.png`, `per_dataset_mase.png`, `metric_equations.png`, `data_split.png`, `stationarity.png`
  - `outputs/all_datasets/all_results.csv`, `outputs/all_datasets/arima/`, `outputs/stationarity/`
- **Outdated. Don't compare these with the current files:**
  - `outputs/figures/outdated/`, which holds the old crypto-only charts (old MASE, Lag-Llama
    prediction bug) and the safe fine-tuning charts (drawn from an unfinished run: 17 / 8 datasets, old MASE)
  - `outputs/rmse_mase_results.csv`, `outputs/timesfm_ethereum/`, `outputs/safe_finetune/*/scores.csv`
    (old MASE). The safe fine-tuning predictions weren't saved, so they need a re-run to re-score.
  - Scripts marked `OUTDATED` at the top: `make_charts.py`, `score_rmse_mase.py`, `score_safe_finetune.py`

## Known issues

Found in a review of the charts. Status: **fixed** = done, **open** = needs a re-run or a decision.

1. **Fixed — outdated charts mixed in with current ones.** They used an older MASE (naive ≈ 0.6) and the
   old Lag-Llama predictions. They're now in `outputs/figures/outdated/` (see the list above).
2. **Open — Lag-Llama and Sundial forecasts are dominated by sampling noise.** The three result charts
   now carry a note about this. The fix (fixed seed and more samples) needs a re-run. Both take the median of random
   samples: 20 for Lag-Llama, 100 for Sundial, with no fixed seed at prediction time. Chronos, TimesFM
   and Toto output a median directly.
   - Sundial's zero-shot and fine-tuned forecasts differ by ~70% on average, yet all five methods score
     the same (MASE ≈ 1.010).
   - Lag-Llama's forecasts are ~3× larger in size than the other models' (median |pred| / |actual| 0.33
     vs 0.10–0.15). That is consistent with the noise in a 20-sample median, and likely explains much
     of its worse score (1.07).
3. **Fixed (chart) / open (training) — the "not worse than zero-shot" chart counted tiny differences.**
   - The old chart reported "62% not worse" for Toto full fine-tuning, but the median MASE change was
     only 0.00007.
   - `all_win_rates.png` now splits every dataset into better / about the same / worse, and treats any
     difference under 1% as "about the same". Toto full and all Sundial fine-tunes now show 100% "about
     the same".
   - Still open: full fine-tuning runs only 6–18 steps at lr 1e-5, so it barely changes the model.
     Fixing that means longer training and a re-run.
4. **Open (diagram fixed) — the test set is small and early.** The 60 overlapping windows cover only 79 unique days per
   dataset, and only about the first 20–30% of each file is used. Differences such as 1.004 vs 1.005 are
   within noise. `data_split.png` now shows that the 5% runs have 146 unused rows before the test, not a
   20-row gap. A bigger test set needs a re-run.
5. **Partly fixed — MASE wasn't comparable with BForTFin / TailDART.**
   - `all_results.csv` now also has `mase_bfortfin_style`.
   - It still isn't a perfect match: the paper forecasts 1 step ahead, while these forecasts are 20 days.
6. **Flagged (data left unchanged) — data glitches inside training rows:**
   - MSCI Brazil: a −165% day followed by a +168% day.
   - XRP: −100% and +94% days in the first months.
   - Tether: two infinite values near the end (not used).
7. **Fixed — Lag-Llama prediction bug in the original team scripts** (`lag-llama/predict.py`, `finetune.py`).
   GluonTS evaluation drops the last `prediction_length` points, so with a 32-day context the model
   "forecast" days it had already seen. `lag_llama_all_datasets.py` fixes this by predicting directly
   from all 250 days. Earlier Lag-Llama results are invalid.

Not a bug: Lag-Llama LoRA 5% and 10% both round to 1.122 (1.1216 vs 1.1220; the per-dataset values differ).
