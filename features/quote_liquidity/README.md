# Intraday Quote and Liquidity Features

## Data Structure

Quote and liquidity features are organized into seven Parquet files:

| Parquet | Description | Columns |
|---|---|---:|
| midpoint.parquet | Bid-ask midpoint price | 17 |
| relative_spread.parquet | Rolling average relative spread | 68 |
| spread_change.parquet | Change in relative spread | 68 |
| spread_std.parquet | Rolling spread standard deviation | 51 |
| midpoint_returns.parquet | Historical midpoint log returns | 68 |
| volume_imbalance.parquet | Bid-ask volume imbalance | 68 |
| tick_imbalance.parquet | Bid-ask tick count imbalance | 68 |

All files contain:

- 17 tickers
- 60,450 timestamps
- Regular trading hours (09:30–15:59 ET)
- Identical datetime indexes across all files

Except for midpoint.parquet, columns use a two-level MultiIndex:

- Level 0: horizon (1, 5, 15, 30)
- Level 1: ticker

Exceptions:

- midpoint.parquet uses a single column level containing tickers.
- spread_std.parquet contains horizons 5, 15, and 30 only.

## Feature Definitions

### Midpoint

The average of the most recent completed bid and ask closing prices.

$$M_t = \frac{A_{t-1}+B_{t-1}}{2}$$

### Relative Spread

Measures the bid-ask spread relative to the midpoint price.

$$S_t = \frac{A_{t-1}-B_{t-1}}{M_t}$$

For longer horizons, the rolling average relative spread is:

$$\bar{S}_{t,H} = \frac{1}{H}\sum_{j=0}^{H-1}S_{t-j}$$

Horizon 1 represents the most recent completed minute's spread.

### Spread Change

Measures the change in relative spread over H minutes.

$$\Delta S_{t,H} = S_t-S_{t-H}$$

- Positive values indicate widening spreads.
- Negative values indicate narrowing spreads.

### Spread Standard Deviation

Measures variability in relative spreads over the preceding
H observations using sample standard deviation.

$$\sigma_{t,H} =
\sqrt{\frac{1}{H-1}\sum_{j=0}^{H-1}
(S_{t-j}-\bar{S}_{t,H})^2}$$

Horizon 1 is excluded because sample standard deviation
requires at least two observations.

### Midpoint Returns

Historical log returns calculated using midpoint prices.

$$r^M_{t,H} = \ln\left(\frac{M_t}{M_{t-H}}\right)$$

Only valid endpoint prices are required.

### Volume and Tick Imbalances

Measures the difference between bid and ask activity
relative to their combined activity.

$$I_{t,H} = \frac{B_{t,H}-A_{t,H}}{B_{t,H}+A_{t,H}}$$

where B and A are rolling totals over the preceding
H completed minutes.

- +1 indicates exclusively bid-side activity.
- 0 indicates balanced activity.
- -1 indicates exclusively ask-side activity.
- Zero denominators result in NaN.

The imbalance formula is applied separately to quote
volume and quote tick counts.

## Methodology

- Raw inputs are obtained from bid.parquet and ask.parquet.
- Only completed historical bars are used.
- Quote information is shifted by one minute to prevent
  look-ahead bias when predicting using current opening prices.
- Crossed quotes and nonpositive quote prices are excluded
  from midpoint and spread calculations.
- Rolling statistics and imbalances require complete windows.
- Spread changes and midpoint returns require valid endpoints.
- Calculations never cross trading sessions.
- Missing observations are preserved as NaN.
- No forward filling or imputation is performed.
- Rolling windows are overlapping.
- Files use lossless Zstandard compression.

## Loading Data

```python
import pandas as pd
import numpy as np

midpoint = pd.read_parquet("midpoint.parquet")
relative_spread = pd.read_parquet("relative_spread.parquet")
spread_change = pd.read_parquet("spread_change.parquet")
spread_std = pd.read_parquet("spread_std.parquet")
midpoint_returns = pd.read_parquet("midpoint_returns.parquet")
volume_imbalance = pd.read_parquet("volume_imbalance.parquet")
tick_imbalance = pd.read_parquet("tick_imbalance.parquet")
```

## Accessing Data

### Midpoint price for a specific ticker

```python
midpoint["TSLA"]
```

### All tickers for a specific horizon

```python
relative_spread[15]
```

### Specific horizon and ticker

```python
relative_spread[30]["TSLA"]
spread_change[15]["ABR"]
spread_std[5]["NVDA"]
midpoint_returns[30]["AMZN"]
volume_imbalance[15]["TSLA"]
tick_imbalance[5]["ABR"]
```

### All horizons for a specific ticker

```python
relative_spread.xs("ABR", axis=1, level="ticker")
```

### Specific date range

```python
relative_spread.loc["2021-06-01":"2021-06-30"]
```

### Count valid observations by ticker and horizon

```python
relative_spread.count().unstack(level="horizon")
```

### Non-overlapping windows

```python
h = 30
offset = 0

minutes = (
    relative_spread.index.hour * 60
    + relative_spread.index.minute
    - 570
)

sample = relative_spread[h][minutes % h == offset]
```

## Modeling Notes

- All datasets contain backward-looking predictors only.
- Relative spreads and normalized imbalances allow
  comparison across assets with different price and activity levels.
- Wider spreads generally indicate higher transaction costs.
- Quote activity imbalances do not necessarily represent
  executed buying or selling pressure.
- Bid and ask closing prices may originate from different
  moments within the same minute.
- Missing quote observations may reduce feature availability,
  particularly for longer rolling windows.

The selected horizons, normalized imbalance formula,
spread statistics, and use of completed quote closing
prices are implementation choices.