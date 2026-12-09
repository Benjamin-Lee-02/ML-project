# §5.3 — Forecasting intraday volatility with XGBoost

**The pooled model with ticker identity and ticker-specific features had the lowest log-volatility RMSE at all three horizons.** It also improved on the previous implementation on the same validation rows. These are **March–June 2021 walk-forward validation results**. July is reserved for the final test and is not read by the experiment.

## §5.1 Historical-volatility baseline

From the repository root, run `python models/train_historical_baseline.py` with NumPy, pandas, and PyArrow installed. The script uses historical realized volatility from `features/price_volatility/l2.parquet` to forecast the next window at the same horizon. It scores `log(historical RV + 1e-8)` against `targets/forward_log_l2.parquet`, using the same March–June validation rows as the XGBoost comparison. Calendar data is used for the time-of-day reports.

The [standalone results](results/historical_baseline/) include `summary.csv`, `fold_asset_scores.csv`, `coverage.csv`, and `slices.csv` with the same columns as the corresponding XGBoost reports. Running the baseline requires no model fitting.

## §5.2 Ridge regression

**Ridge with ticker identity and ticker-relative features had lower RMSE than the matching XGBoost pipeline at 15 and 30 minutes, and slightly higher RMSE at 5 minutes.** These are March–June 2021 walk-forward validation results on the **same 423,739 / 370,628 / 318,662 rows** as the historical baseline and XGBoost (`coverage.csv` is identical across all three). July was not read.

| Minutes ahead | Historical | Ridge per asset | Ridge pooled | Ridge ticker-aware | Ridge ticker-aware, no quotes | XGBoost ticker-aware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.7545 | 0.5704 | 0.5775 | **0.5693** | 0.5725 | 0.5666 |
| 15 | 0.3404 | 0.2825 | 0.2908 | **0.2793** | 0.2862 | 0.2802 |
| 30 | 0.2904 | 0.2435 | 0.2448 | **0.2349** | 0.2407 | 0.2417 |

RMSE in log-volatility units; lower is better. Metric definitions are the same as for XGBoost (see below).

- **Versus history:** ticker-aware ridge reduced squared error by **43.1%, 32.7% and 34.6%** at 5, 15 and 30 minutes (28.1%, 32.1%, 34.6% after removing zero historical forecasts). Spearman rank correlation was 0.773 / 0.870 / 0.894.
- **Versus XGBoost:** by month, ridge had lower total squared error in **4 of 4** months at 30 minutes, 2 of 4 at 15 minutes and 0 of 4 at 5 minutes. Ridge also had lower QLIKE at 5 and 30 minutes (0.437 vs 0.534; 0.129 vs 0.134). The linear model benefits from logged inputs and from absolute returns; the tree model uses raw levels and a fixed, small tuning grid. This is a comparison of the two pipelines as built, not of the model classes in general.
- **Pooling:** a plain pooled ridge was worse than separate per-asset fits at every horizon. Adding ticker intercepts and ticker z-scores made the pooled model best. For a linear model, one shared intercept and slope set cannot absorb assets' different volatility levels.
- **Quotes:** removing spread, spread change and bid/ask volume imbalance raised ticker-aware ridge RMSE by **0.6%, 2.5% and 2.5%**.
- **Where it was harder:** at 5 minutes RMSE was 0.443 in the first hour and 0.696 in the last. At 30 minutes the squared-error reduction versus history was **52.0% in high market volatility** and 22.7% in low volatility. These are descriptive, not significance tests.
- **What drives it:** in the pooled 30-minute model, the largest standardized coefficients are log historical RV, log tick count, minutes since open, and log spread ([`coefficients.csv`](results/ridge/coefficients.csv)).

### How ridge is fitted

Run `python models/train_ridge.py` from the repository root (about 50 s and 1.8 GiB peak on an 8 GB Mac). It needs only NumPy, pandas and PyArrow, not XGBoost. Tests: `python -m unittest discover -s models -p 'test_train_ridge.py' -v`.

1. **Same inputs, folds and cohort as XGBoost.** Same feature files, horizon-matched windows, completed-minute peer features, frozen time-of-day volume profile, H-minute embargo, outer months and inner split (last five training sessions).
2. **Fixed row-wise transforms** (fit nothing, so cannot leak): `log(x + 1e-8)` for historical RV at all three windows, rolling range, spread and peer RV; `log1p` for volume and ticks; signed **and** absolute values of own and peer returns, spread change and volume imbalance; a zero-history flag; two time-of-day harmonics, minutes since open, a first-15-minutes flag, and weekday dummies.
3. **Fold-local preprocessing** (training rows only, refit for every inner and outer split): clip each column at its training 0.1% and 99.9% quantiles, impute training medians plus a missing-value flag, and standardize. The ticker-aware pipelines add ticker intercepts and per-ticker z-scores of log RV, range, volume, ticks and spread. The no-quote pipeline drops all quote columns **and** the spread z-score.
4. **Penalty.** Closed-form ridge on standardized features with an unpenalized intercept, minimizing `mean((y − Xb)²) + α‖b‖²`. α is chosen from `10^-8 … 10^2` by inner validation MSE, taking the **largest** α within 0.1% of the best, then refit on the full outer fold. Pooled fits chose α between 1e-5 and 1e-2: with 10⁵–10⁶ rows and about 60 columns, the curve is flat there and ridge is close to OLS. Per-asset fits ranged up to 100. Inner folds with fewer than 100 training or 20 validation rows use α = 1e-3 (none of the pooled fits). Every choice is in [`alphas.csv`](results/ridge/alphas.csv).

Reports in [`results/ridge/`](results/ridge/): `summary.csv`, `fold_asset_scores.csv`, `coverage.csv`, and `slices.csv` have the same columns as the XGBoost reports. `alphas.csv` replaces `rounds.csv`, and `coefficients.csv` lists every refit's standardized coefficients and intercept. The tests check the closed form against least squares, that preprocessing uses training rows only, that changing held-out labels or later observations leaves earlier forecasts and α choices unchanged, and that the reports reconcile and use the same cohort as the baseline and XGBoost.

## Results

RMSE is in log-volatility units (lower is better). Each asset-minute gets one vote. The last column is the audited model's reduction in **squared error** versus forecasting the preceding window's realized volatility, not a percentage change in volatility.

| Minutes ahead | Scored rows | Historical RMSE | Previous ticker-aware RMSE | Audited ticker-aware RMSE | Squared error reduction vs. historical |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 423,739 | 0.7545 | 0.5791 | **0.5666** | 43.6% |
| 15 | 370,628 | 0.3404 | 0.2889 | **0.2802** | 32.2% |
| 30 | 318,662 | 0.2904 | 0.2475 | **0.2417** | 30.7% |

- **What pooling bought:** Separate per-asset models scored 0.5765 / 0.2891 / 0.2540 RMSE; a plain pooled model scored 0.5690 / 0.2825 / 0.2446. The ticker-aware model beat separate models in all 12 month–horizon comparisons and the plain pool in 11 of 12. This does not distinguish the benefit of ticker identity from that of normalization.
- **What quotes bought:** Removing spread, spread change, and bid/ask volume imbalance from the ticker-aware model increased RMSE at every horizon. With quotes, RMSE was **0.13%, 0.83%, and 1.69% lower**, respectively. The 5-minute difference is small; the no-quote variant actually had better 5-minute QLIKE. Both variants used the same rows and tuning procedure.
- **What the headline hides:** Just **458** rows with zero historical volatility accounted for **23.4%** of the 5-minute baseline's squared error. Keeping only positive historical forecasts reduces the audited model's 5-minute advantage from **43.6% to 28.9%**, but does not eliminate it. At 15 minutes the corresponding gain is 31.6%; at 30 minutes no zero historical forecasts were scored.
- **Where it was harder:** At 5 minutes the ticker-aware model's RMSE was 0.434 in the first trading hour and 0.692 in the last. At 30 minutes it reduced squared error versus history by **48.5% in high market volatility** but only **17.7% in low volatility**. These are descriptive differences on eligible rows, not significance tests.

## Audit: what held up and what changed

| Review finding | Action |
| --- | --- |
| The original train/validation split was chronological, the baseline and trees were scored on the same rows, and the published MAE/RMSE reconciled to the per-asset error sums. | Kept the split and cohort. Recomputed forward targets and historical volatility from prepared trade opens for all 17 assets in January–June. Missing-value masks matched at all horizons; the maximum absolute log-target discrepancy was below `3e-11`. |
| Same-minute peer features assume all tickers' opening trades are already observable. Minute bars cannot establish that ordering. | Use the most recent **completed** minute's leave-self-out peer means and reset at session boundaries. The target asset's own current opening trade is assumed observed. No upstream features were modified. |
| The stored time-of-day volume score is causal, but its reference updates during validation. The previous 40-tree budget was also untested. | Use the stored past-days-only score in training; freeze the volume reference for each held-out period. Select tree count on an earlier, purged part of training, then refit. |
| Previously the model only saw the matching historical RV window, and the ticker-aware pipeline replaced even raw calendar and volatility levels with normalized values. | Supply historical RV at 5, 15, and 30 minutes together. Keep raw features and append ticker-relative versions of selected features. The before/after improvement is for this bundle, not proof any one change caused it. |
| Dropping missing baselines and tickers without training history made the comparison fair but obscured its coverage. | Report target, baseline, training, and scored counts for **every** ticker and fold, including zeros. For example, 4,694 otherwise eligible COIN rows at 5 minutes in April had no earlier COIN training rows. |

Of the validation rows with an observable forward target, **93.8%, 90.0%, and 85.0%** were scored at 5, 15, and 30 minutes. Longer windows need more consecutive observations. The results do **not** measure cold-start performance or forecasts at the opening bell where the historical baseline is unavailable.

## How to reproduce the experiment

From the repository root (tested on Linux with Python 3.13):

```sh
python3.13 -m venv models/.venv
models/.venv/bin/python -m pip install -r models/requirements.txt
models/.venv/bin/python models/train_xgboost.py
models/.venv/bin/python -m unittest discover -s models -v
```

The CPU run takes about a minute and used about 1.3 GiB peak memory on the audit machine. It writes the five XGBoost CSV reports to `models/results/xgboost/`. The tests exercise forecast timing, threshold fitting, sparse/constant features, paired scoring, raw-price window calculations, and reconciliation of the published reports. A perturbation test changes held-out labels and a later observation and checks that earlier forecasts and round selections do not change.

### Training and validation

1. **Inputs and target.** Read only January–June rows from `targets/forward_log_l2.parquet` and `features/`. Predict `log(forward RV + 1e-8)` separately at each horizon. Predictors include past trade returns, realized volatility, rolling range, volume, tick count, quote measures, peer returns and volatility, and calendar effects. Match ticker and timestamp keys before flattening panels. Missing optional predictors stay missing; XGBoost learns how to route them.
2. **Outer folds.** Train on January–February and validate on March, then expand the training set one month at a time through June validation. A training timestamp **plus H minutes** must be strictly earlier than the held-out period. Require a finite target and matching historical RV, plus prior ticker training history for validation. Increasingly illiquid observations are excluded at longer horizons. See [coverage](results/xgboost/coverage.csv).
3. **Inner selection.** Within each outer training fold, hold out its last five trading sessions with the same horizon gap. Select 40, 80, or 160 boosting rounds by inner mean squared log error, preferring the shorter budget on ties. Refit on the full outer training fold. For an inner fit with fewer than 100 training or 20 validation rows, use the fixed 40-round budget (9 per-asset fits here). All variants use XGBoost squared-error regression, depth 4, learning rate 0.08, CPU histogram splits, 64 bins, 4 threads, and seed 42.
4. **Fold-local transformations.** Held-out time-of-day volume uses the training mean and sample deviation for that ticker and minute, with at least 10 observed days and a nonzero deviation. The ticker-aware pipeline also adds a categorical ticker and training-only z-scores for historical RV, range, volume, ticks, and spread. Undefined scales stay missing. Profiles and normalizations are fitted again for each inner and outer split. The no-quote comparison removes the quote columns **and** the spread z-score.

### Reports and metric definitions

| File | What to read it for |
| --- | --- |
| [`results/xgboost/summary.csv`](results/xgboost/summary.csv) | Horizon-level paired comparison of historical, separate, pooled, ticker-aware, and ticker-aware without quotes. |
| [`results/xgboost/fold_asset_scores.csv`](results/xgboost/fold_asset_scores.csv) | Scores, sample counts, and error sums by month, horizon, ticker, and model. |
| [`results/xgboost/coverage.csv`](results/xgboost/coverage.csv) | Training rows, observable targets, targets with a baseline, and rows actually scored. |
| [`results/xgboost/slices.csv`](results/xgboost/slices.csv) | First, middle, and last parts of the trading session, plus low, middle, and high market volatility. Regimes use the previous completed minute's equal-weight mean historical RV of available assets. Cutoffs are training-minute terciles. An unavailable market measure is reported as `unknown`. |
| [`results/xgboost/rounds.csv`](results/xgboost/rounds.csv) | Inner sample sizes and selected boosting budget for every refit. |

[Scoring code](scoring.py) computes MAE (mean absolute log error), RMSE (root mean squared log error), and relative R² (`1 − model SSE / historical SSE`). `r2_positive_past` recomputes that ratio after removing zero historical RV. **Spearman** is the correlation of forecast and observed ranks on the rows being reported; constant ranks are undefined. Aggregate scores are computed on pooled predictions, **not** by averaging fold RMSEs or correlations.

**QLIKE** is the mean of `r − log(r) − 1`, where `r` is realized variance divided by forecast variance; lower is better. Undo the log transform, floor both RVs at `1e-8`, then square. The floor keeps zeros finite but a zero forecast followed by a nonzero realization still incurs a very large loss. Interpret QLIKE alongside MAE/RMSE; this model is trained for log error, not variance loss.

**Limits:** The before/after comparison reuses development months, and adjacent target windows overlap. These are not independent trials or a final estimate of generalization. No July evaluation, leave-one-asset-out test, classification, or ridge/lasso run was added to this §5.3 audit.
