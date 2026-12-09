# Intraday Forward Volatility Targets

## Data Structure

Prediction targets are organized into two Parquet files:

| Parquet | Description |
|---|---|
| forward_l2.parquet | Future realized volatility |
| forward_log_l2.parquet | Log-transformed future realized volatility |

Each file contains:

- 17 tickers
- 60,450 timestamps
- 51 columns (3 horizons × 17 tickers)
- Forecast horizons: 5, 15, and 30 minutes
- Regular trading hours (09:30–15:59 ET)
- Same datetime index as all predictor Parquets

Columns use a two-level MultiIndex:

- Level 0: horizon (5, 15, 30)
- Level 1: ticker

## 1. Forward Realized Volatility

Future realized volatility is defined as the L2 norm
of the subsequent H one-minute log returns.

$$RV_{t,H}^{forward} =
\sqrt{\sum_{j=1}^{H}r_{t+j,1}^{2}}$$

where the individual one-minute log return is:

$$r_{t,1} = \ln\left(\frac{P_t}{P_{t-1}}\right)$$

Trade opening prices are used.

### Relationship to Historical Volatility

Historical realized volatility is defined as:

$$RV_{t,H}^{historical} =
\sqrt{\sum_{j=0}^{H-1}r_{t-j,1}^{2}}$$

Consequently:

$$RV_{t,H}^{forward} = RV_{t+H,H}^{historical}$$

Forward volatility can therefore be constructed by
shifting historical L2 norms backward by H minutes.

Implementation:

```python
forward_l2 = pd.concat({
    h: l2[h].groupby(l2.index.date).shift(-h)
    for h in [5, 15, 30]
}, axis=1)
```

The groupby function separates individual trading days.

The shift(-h) function assigns the historical L2 norm
observed H minutes later to the current timestamp.

This relies on the existing complete one-minute
timestamp grid within each observed trading session.

### Example

Suppose the current prediction time is 10:00 AM.

| Horizon | Historical Predictor Window | Forward Target Window |
|---|---|---|
| 5 | 09:55 to 10:00 | 10:00 to 10:05 |
| 15 | 09:45 to 10:00 | 10:00 to 10:15 |
| 30 | 09:30 to 10:00 | 10:00 to 10:30 |

For a 5-minute forecast:

$$RV_{10:00,5}^{forward} =
\sqrt{
r_{10:01}^{2}+
r_{10:02}^{2}+
r_{10:03}^{2}+
r_{10:04}^{2}+
r_{10:05}^{2}
}$$

The future realized volatility is stored at 10:00,
the time at which the prediction is made.

## 2. Log-Transformed Forward Volatility

The primary regression target specified in the
assignment is:

$$y_{t,H} = \ln(RV_{t,H}^{forward}+\epsilon)$$

where:

$$\epsilon = 10^{-8}$$

Epsilon prevents taking the logarithm of zero.

Implementation:

```python
epsilon = 1e-8
forward_log_l2 = np.log(forward_l2 + epsilon)
```

The logarithmic transformation compresses large
volatility observations and may reduce the skewness
of the target distribution.

For example:

| Forward L2 | Approximate Log L2 |
|---:|---:|
| 0.001 | -6.908 |
| 0.005 | -5.298 |
| 0.010 | -4.605 |
| 0.050 | -2.996 |

Negative log-volatility values are normal and do not
indicate negative realized volatility.

## 3. Target Selection

| Application | Target |
|---|---|
| Historical volatility baseline | forward_l2 or forward_log_l2 |
| Ridge regression | forward_log_l2 |
| Lasso regression | forward_log_l2 |
| XGBoost regression | forward_log_l2 |
| High-volatility classification | Labels derived from forward_l2 |

All regression models should use the same target scale
when comparing performance.

Neither Parquet contains model-generated predictions.

Both files contain observed future realized volatility,
which represents the ground truth for model training
and evaluation.

## 4. Missing Observations and Trading Sessions

- All H consecutive future one-minute returns must exist.
- Missing returns invalidate the corresponding target.
- Forward targets never cross trading sessions.
- Overnight returns are excluded.
- No forward filling or imputation is performed.
- Target windows are overlapping.

The final H minutes of each trading session do not
have valid targets for horizon H.

| Horizon | Last Possible Valid Prediction Time |
|---|---|
| 5 | 15:54 |
| 15 | 15:44 |
| 30 | 15:29 |

These times follow the opening-price convention and
the existing timestamp grid ending at 15:59.

Actual target availability also depends on the
availability of the required trade prices.

## 5. Loading Data

From the targets folder:

```python
import pandas as pd
import numpy as np

forward_l2 = pd.read_parquet("forward_l2.parquet")

forward_log_l2 = pd.read_parquet(
    "forward_log_l2.parquet"
)
```

From the repository root:

```python
forward_l2 = pd.read_parquet(
    "targets/forward_l2.parquet"
)

forward_log_l2 = pd.read_parquet(
    "targets/forward_log_l2.parquet"
)
```

## 6. Accessing Data

### All Tickers for a Specific Forecast Horizon

```python
forward_log_l2[15]
```

### Specific Horizon and Ticker

```python
forward_log_l2[30]["TSLA"]
```

### All Forecast Horizons for a Specific Ticker

```python
forward_log_l2.xs("ABR", axis=1, level="ticker")
```

### Specific Prediction Timestamp

```python
forward_log_l2[15]["TSLA"].loc["2021-06-01 10:00"]
```

### Count Available Targets

```python
forward_log_l2.count().unstack(level="horizon")
```

### Convert Log Volatility Back to Realized Volatility

```python
epsilon = 1e-8

rv = np.exp(forward_log_l2) - epsilon
```

For model predictions on the logarithmic scale:

```python
predicted_rv = np.maximum(
    np.exp(y_pred) - epsilon,
    0
)
```

## 7. Example Model Input Construction

Example using historical returns and historical L2
norms to predict TSLA's future 15-minute volatility.

Run from the repository root.

```python
log_returns = pd.read_parquet(
    "features/price_volatility/log_returns.parquet"
)

l2 = pd.read_parquet(
    "features/price_volatility/l2.parquet"
)

ticker = "TSLA"
h = 15

X = pd.concat({
    "returns": log_returns.xs(
        ticker, axis=1, level="ticker"
    ),
    "l2": l2.xs(
        ticker, axis=1, level="ticker"
    )
}, axis=1)

X.columns = [
    f"{feature}_{horizon}"
    for feature, horizon in X.columns
]

y = forward_log_l2[h][ticker]

# Align predictors and target
dataset = X.join(y.rename("target"))

# Example complete-case dataset
dataset = dataset.dropna()

X = dataset.drop(columns="target")
y = dataset["target"]
```

Additional predictor categories can be joined using
the same timestamp index.

The complete-case example is optional. Missing feature
handling should be standardized across models.

## 8. Historical Volatility Baseline

The baseline assumes future realized volatility will
equal historical realized volatility over the same horizon.

$$\widehat{RV}_{t,H}^{forward}
= RV_{t,H}^{historical}$$

On the logarithmic scale:

$$\hat{y}_{t,H} =
\ln(RV_{t,H}^{historical}+\epsilon)$$

Implementation:

```python
ticker = "TSLA"
h = 15

y_pred = np.log(l2[h][ticker] + 1e-8)

y_true = forward_log_l2[h][ticker]

comparison = pd.concat({
    "predicted": y_pred,
    "actual": y_true
}, axis=1).dropna()
```

The baseline and other models should be evaluated
using identical test observations.

## 9. High-Volatility Classification

The secondary classification problem identifies whether
future realized volatility exceeds its historical
90th-percentile threshold.

$$
c_{t,H}^{(i)} =
\begin{cases}
1 & RV_{t,H}^{(i)} \geq Q_{0.90,H}^{(i)}\\
0 & RV_{t,H}^{(i)} < Q_{0.90,H}^{(i)}
\end{cases}
$$

Class definitions:

- 0: Normal volatility
- 1: High volatility

The threshold should be calculated separately for
each ticker and forecast horizon using training data only.

Example:

```python
ticker = "TSLA"
h = 15

rv = forward_l2[h][ticker]

train_rv = rv.loc[train_index].dropna()

threshold = train_rv.quantile(0.90)

classification_target = (
    (rv >= threshold)
    .astype(float)
    .where(rv.notna())
)
```

Here, train_index must contain the valid training
timestamps for the current validation fold, after
excluding targets that extend into the validation period.

Missing targets remain NaN rather than being
incorrectly assigned to class 0.

Classification labels are not stored permanently
because the historical threshold must be recalculated
for each training fold.

## 10. Validation and Look-Ahead Bias

- Forward targets must never be included as predictors.
- Training and validation sets must be separated chronologically.
- Do not randomly split individual observations.
- Purge training observations whose forward targets
  overlap validation or test periods.
- Maintain a gap of at least H minutes between
  training and validation observations.
- Fit scaling, imputation, feature selection, and
  classification thresholds using training data only.
- Compare models using identical test observations.

## Implementation Choices

- Epsilon is set to 1e-8.
- Trade opening prices are used.
- Classification thresholds are asset-specific.
- Complete future return windows are required.
- Classification labels are generated within each fold.
- Files use lossless Zstandard compression.