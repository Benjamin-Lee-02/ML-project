# Intraday Calendar and Cross-Asset Features

## Data Structure

Calendar and cross-asset features are organized into three Parquet files:

| Parquet | Description | Dimensions |
|---|---|---|
| calendar.parquet | Calendar and time-of-day predictors | 60,450 × 5 |
| cross_asset_returns.parquet | Average historical returns of other assets | 60,450 × 68 |
| cross_asset_l2.parquet | Average historical realized volatility of other assets | 60,450 × 68 |

All files share the same datetime index as the original market data.

Cross-asset Parquets contain:

- 17 tickers
- Horizons: 1, 5, 15, and 30 minutes
- Regular trading hours (09:30–15:59 ET)
- Two-level column MultiIndex:
    - Level 0: horizon
    - Level 1: ticker

Calendar features use a single column level because
calendar information is identical across all assets.

---

## 1. Calendar Features

Calendar features capture systematic patterns in trading
activity, liquidity, and volatility throughout the trading
day and week.

### Minutes Since Market Open

$$m_t = 60h_t + k_t - 570$$

where:

- $h_t$ is the hour of the timestamp.
- $k_t$ is the minute of the timestamp.
- 570 represents 09:30 in minutes after midnight.

| Time | minutes_since_open |
|---|---:|
| 09:30 | 0 |
| 10:00 | 30 |
| 12:00 | 150 |
| 15:30 | 360 |
| 15:59 | 389 |

Implementation:

```python
calendar["minutes_since_open"] = (
    calendar.index.hour * 60
    + calendar.index.minute
    - 570
)
```

### Day of Week

Represents the trading day as an integer.

| Day | day_of_week |
|---|---:|
| Monday | 0 |
| Tuesday | 1 |
| Wednesday | 2 |
| Thursday | 3 |
| Friday | 4 |

Implementation:

```python
calendar["day_of_week"] = calendar.index.dayofweek
```

For linear regression models, consider one-hot encoding
this variable rather than treating weekdays as an ordinal
numerical variable.

### Normalized Time

Maps minutes since market open onto an approximately
unit-length trading session.

$$u_t = \frac{m_t}{390}$$

where 390 is the number of minutes in a regular trading session.

Implementation:

```python
calendar["time_normalized"] = (
    calendar["minutes_since_open"] / 390
)
```

The observed values range from 0 to 389/390.

### Cyclical Time Encoding

Sine and cosine transformations represent time of day
using periodic functions.

$$TimeSin_t = \sin(2\pi u_t)$$

$$TimeCos_t = \cos(2\pi u_t)$$

Implementation:

```python
calendar["time_sin"] = np.sin(
    2 * np.pi * calendar["time_normalized"]
)

calendar["time_cos"] = np.cos(
    2 * np.pi * calendar["time_normalized"]
)
```

Approximate values:

| Time | Normalized Time | Sine | Cosine |
|---|---:|---:|---:|
| 09:30 | 0.00 | 0.00 | 1.00 |
| 11:07 | 0.25 | 1.00 | 0.01 |
| 12:45 | 0.50 | 0.00 | -1.00 |
| 14:22 | 0.75 | -1.00 | -0.01 |
| 15:59 | 1.00 | -0.02 | 1.00 |

These transformations allow linear models to capture
nonlinear time-of-day patterns.

In particular, the cosine transformation has a U-shaped
profile throughout the trading session, which may help
capture elevated volatility near market opening and closing.

The sine transformation allows the model to distinguish
between morning and afternoon activity.

### Calendar Feature Summary

| Column | Description |
|---|---|
| minutes_since_open | Minutes elapsed since 09:30 |
| day_of_week | Integer representation of weekday |
| time_normalized | Elapsed fraction of trading session |
| time_sin | Sine transformation of normalized time |
| time_cos | Cosine transformation of normalized time |

All calendar features are deterministic and known in advance.
No historical estimation or future market information is used.

---

## 2. Cross-Asset Historical Returns

### Objective

Measure broader market movements without including the
asset whose volatility is being predicted.

For asset i, the cross-asset return is the equally weighted
average historical return of the other available assets
at the same timestamp and horizon.

If every asset is available:

$$
\bar{r}_{t,H}^{(-i)}
=
\frac{1}{N-1}
\sum_{\substack{j=1 \\ j\neq i}}^{N}
r_{t,H}^{(j)}
$$

where:

- N = 17 assets.
- i is the target asset.
- j is a peer asset.
- H is the historical return horizon.
- $r_{t,H}^{(j)}$ is the historical log return of asset j.

Historical log returns are obtained from
`log_returns.parquet` and are calculated as:

$$
r_{t,H}^{(j)}
=
\ln\left(
\frac{P_t^{(j)}}{P_{t-H}^{(j)}}
\right)
$$

Trade opening prices are used.

### Handling Missing Observations

Because observation periods and trading activity vary
across assets, not all 16 peer returns are always available.

Define an availability indicator:

$$
I_{t,H}^{(j)}
=
\begin{cases}
1 & \text{if the return is available}\\
0 & \text{otherwise}
\end{cases}
$$

The cross-asset return is calculated using only available peers:

$$
\bar{r}_{t,H}^{(-i)}
=
\frac{
\sum_{j\neq i,\ I_{t,H}^{(j)}=1} r_{t,H}^{(j)}
}{
\sum_{j\neq i} I_{t,H}^{(j)}
}
$$

If no peer observations are available, the result is NaN.

### Example

Suppose the following returns are observed at a timestamp:

| Ticker | Historical Return | Cross-Asset Return |
|---|---:|---:|
| ABR | 0.01 | 0.015 |
| TSLA | 0.03 | 0.005 |
| NVDA | 0.00 | 0.020 |
| TGP | NaN | 0.01333 |

For TSLA:

$$
\bar{r}^{(-TSLA)}
=
\frac{0.01+0.00}{2}
=
0.005
$$

TSLA is excluded from its own cross-asset predictor.
TGP is excluded because its return is missing.

A missing observation for the target asset does not prevent
the calculation of its cross-asset feature if peers exist.

---

## 3. Cross-Asset Realized Volatility

Cross-asset realized volatility measures the average
historical volatility of the other available assets.

Individual historical realized volatility is obtained
from `l2.parquet`:

$$
RV_{t,H}^{(j)}
=
\sqrt{
\sum_{k=0}^{H-1}
\left(r_{t-k,1}^{(j)}\right)^2
}
$$

The cross-asset realized volatility is:

$$
\overline{RV}_{t,H}^{(-i)}
=
\frac{
\sum_{j\neq i,\ I_{t,H}^{(j)}=1}
RV_{t,H}^{(j)}
}{
\sum_{j\neq i} I_{t,H}^{(j)}
}
$$

Here, the availability indicator refers to the availability
of realized volatility rather than log returns.

### Example

| Ticker | Historical L2 | Cross-Asset L2 |
|---|---:|---:|
| ABR | 0.010 | 0.030 |
| TSLA | 0.040 | 0.015 |
| NVDA | 0.020 | 0.025 |
| TGP | NaN | 0.02333 |

For TSLA:

$$
\overline{RV}^{(-TSLA)}
=
\frac{0.010+0.020}{2}
=
0.015
$$

Higher cross-asset realized volatility indicates greater
average historical price variability among the available
peer assets.

### Important Distinction

The average realized volatility of individual assets
is not the same as the realized volatility of an
equally weighted portfolio.

In general:

$$
\frac{1}{N}\sum_{j=1}^{N}RV^{(j)}
\neq
\sqrt{
\sum_{k=0}^{H-1}
\left(
\frac{1}{N}\sum_{j=1}^{N}r_{t-k,1}^{(j)}
\right)^2
}
$$

The implemented feature measures average individual asset
volatility, not portfolio volatility or diversification effects.

Realized volatility is not annualized or log-transformed.

---

## 4. Cross-Asset Average Function

The same vectorized function is used to calculate
cross-asset returns and cross-asset realized volatility.

```python
def cross_asset_average(df):

    total = df.sum(axis=1)
    count = df.notna().sum(axis=1)

    peer_sum = df.fillna(0).rsub(total, axis=0)

    peer_count = (
        df.notna().astype(int)
        .rsub(count, axis=0)
    )

    return peer_sum / peer_count.replace(0, np.nan)
```

### Step 1: Calculate Total Across Assets

```python
total = df.sum(axis=1)
```

For each timestamp, sum all available asset observations.

$$T_t = \sum_{j:I_t^{(j)}=1} X_t^{(j)}$$

Pandas excludes NaN values from summation by default.

### Step 2: Count Available Assets

```python
count = df.notna().sum(axis=1)
```

Count the number of nonmissing observations at each timestamp.

$$C_t = \sum_{j=1}^{N} I_t^{(j)}$$

The `notna()` function returns True for available observations
and False for missing observations.

Summing Boolean values counts the available observations.

### Step 3: Exclude the Target Asset

```python
peer_sum = df.fillna(0).rsub(total, axis=0)
```

The `rsub()` function performs reverse subtraction.

For each asset:

$$T_t^{(-i)} = T_t - \widetilde{X}_t^{(i)}$$

where:

$$
\widetilde{X}_t^{(i)}
=
\begin{cases}
X_t^{(i)} & \text{if available}\\
0 & \text{otherwise}
\end{cases}
$$

The use of `fillna(0)` is an intermediate computational step.
It does not impute missing returns or volatility observations.

The missing asset is subsequently excluded from the denominator.

### Step 4: Calculate Number of Available Peers

```python
peer_count = (
    df.notna().astype(int)
    .rsub(count, axis=0)
)
```

For each target asset:

$$C_t^{(-i)} = C_t-I_t^{(i)}$$

If the target asset is available, subtract one from the
total available asset count.

If the target asset is missing, do not subtract one,
because it was never included in the original count.

### Step 5: Calculate the Peer Average

```python
return peer_sum / peer_count.replace(0, np.nan)
```

$$
\bar{X}_t^{(-i)}
=
\frac{T_t^{(-i)}}{C_t^{(-i)}}
$$

A zero peer count is replaced with NaN to prevent
division by zero.

### Computational Advantage

A naive implementation would calculate the average
separately for every target asset.

The implemented method calculates the total and count once
per timestamp, then subtracts each asset's contribution.

For T timestamps and N assets:

- Naive repeated peer averaging: O(TN²)
- Vectorized total-minus-own-observation method: O(TN)

This calculation is performed independently for each horizon.

---

## 5. Parquet Construction

```python
horizons = [1, 5, 15, 30]

cross_asset_returns = pd.concat({
    h: cross_asset_average(log_returns[h])
    for h in horizons
}, axis=1)

cross_asset_l2 = pd.concat({
    h: cross_asset_average(l2[h])
    for h in horizons
}, axis=1)

cross_asset_returns.columns.names = ["horizon", "ticker"]
cross_asset_l2.columns.names = ["horizon", "ticker"]
```

The `pd.concat()` function combines the horizon-specific
DataFrames along the column axis.

Dictionary keys become the first column level, while
the original ticker names become the second column level.

All files use lossless Zstandard compression.

---

## 6. Loading Data

```python
import pandas as pd
import numpy as np

calendar = pd.read_parquet("calendar.parquet")

cross_asset_returns = pd.read_parquet(
    "cross_asset_returns.parquet"
)

cross_asset_l2 = pd.read_parquet(
    "cross_asset_l2.parquet"
)
```

## 7. Accessing Data

### Calendar Features

```python
calendar["minutes_since_open"]
calendar["day_of_week"]
calendar["time_normalized"]
calendar["time_sin"]
calendar["time_cos"]
```

### All Tickers for a Specific Horizon

```python
cross_asset_returns[15]
cross_asset_l2[30]
```

### Specific Horizon and Ticker

```python
cross_asset_returns[15]["TSLA"]
cross_asset_l2[30]["ABR"]
```

The first example returns the average historical
15-minute return of available assets excluding TSLA.

The second returns the average historical 30-minute
realized volatility of available assets excluding ABR.

### All Horizons for a Specific Ticker

```python
cross_asset_returns.xs("TSLA", axis=1, level="ticker")
cross_asset_l2.xs("TSLA", axis=1, level="ticker")
```

### Specific Date Range

```python
calendar.loc["2021-06-01":"2021-06-30"]

cross_asset_returns.loc["2021-06-01":"2021-06-30"]
```

### Count Valid Observations

```python
cross_asset_returns.count().unstack(level="horizon")

cross_asset_l2.count().unstack(level="horizon")
```

### Non-Overlapping Windows

```python
h = 30
offset = 0

minutes = calendar["minutes_since_open"]

sample = cross_asset_returns[h][minutes % h == offset]
```

### Verify Cross-Asset Calculations

```python
log_returns = pd.read_parquet(
    "../price_volatility/log_returns.parquet"
)

np.allclose(
    cross_asset_returns[15]["TSLA"],
    log_returns[15].drop(columns="TSLA").mean(axis=1),
    equal_nan=True
)
```

Expected result: True.

---

## 8. Modeling Considerations and Limitations

### Data Availability

The number and composition of peer assets may vary
across timestamps and horizons.

All available peers receive equal weight. No minimum
peer count is imposed beyond requiring at least one
available peer.

Consequently, a cross-asset feature calculated using
one available peer is treated the same as a feature
calculated using all 16 available peers.

Researchers may wish to impose a minimum peer count
or include peer availability as an additional predictor.

### Feature Redundancy

Minutes since open and normalized time are perfectly
linearly dependent:

$$time\_normalized = \frac{minutes\_since\_open}{390}$$

Consider including only one of these features in
linear regression models.

The sine and cosine transformations provide nonlinear
representations of the same time-of-day information.

### Leave-One-Asset-Out Validation

The stored cross-asset features exclude each target
asset from its own peer average.

However, they do not automatically exclude an asset
that has been held out of the entire training dataset.

For a strict leave-one-asset-out experiment, recalculate
cross-asset predictors using only the permitted peer universe.

### Look-Ahead Bias

Cross-asset features use historical returns and historical
realized volatility at the same timestamp.

No future returns, future volatility, or full-sample
estimated statistics are used.

However, trade opening prices represent the first observed
transaction within each minute. Exact synchronization of
transactions across assets cannot be established from
minute-level OHLC data.

### Implementation Choices

The following are implementation choices rather than
explicit assignment requirements:

- Sine and cosine time-of-day encoding.
- Equal weighting of available peer assets.
- Exclusion of missing peers rather than imputation.
- No minimum peer count beyond one.
- Historical horizons of 1, 5, 15, and 30 minutes.
- Use of trade opening prices.
- Vectorized cross-asset averaging.

All datasets contain predictors only.
No forward prediction targets are included.