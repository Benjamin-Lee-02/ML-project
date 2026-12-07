# Intraday Log Returns

## Data Structure

`log_returns.parquet` contains historical log returns calculated
using trade opening prices.

- 17 tickers
- 60,450 timestamps
- 68 columns (4 horizons × 17 tickers)
- Return horizons: 1, 5, 15, and 30 minutes
- Regular trading hours (09:30–15:59 ET)
- Same datetime index as the original market data

Columns use a two-level MultiIndex:
- Level 0: horizon (1, 5, 15, 30)
- Level 1: ticker

## Methodology

Log returns are calculated as:

$$r_{t,H} = \ln\left(\frac{P_t}{P_{t-H}}\right)$$

where P is the trade opening price and H is the return horizon.

- Returns are calculated independently within each trading day.
- Overnight returns are excluded.
- Missing starting or ending prices result in NaN.
- Missing intermediate prices do not invalidate a multi-minute return.
- No forward filling or imputation is performed.
- Returns are calculated using overlapping windows.

## Loading Data

```python
import pandas as pd
import numpy as np

log_returns = pd.read_parquet("log_returns.parquet")
```

## Accessing Data

### All tickers for a specific horizon

```python
log_returns[15]
```

### Specific horizon and ticker

```python
log_returns[15]["TSLA"]
```

### All horizons for a specific ticker

```python
log_returns.xs("TSLA", axis=1, level="ticker")
```

### Specific date range

```python
log_returns.loc["2021-06-01":"2021-06-30"]
```

### Non-overlapping returns

Select a return horizon and starting offset in minutes
relative to 09:30.

```python
h = 30
offset = 0

minutes = (
    log_returns.index.hour * 60
    + log_returns.index.minute
    - 570
)

sample = log_returns[h][minutes % h == offset]
```

### Count available returns by sampling offset

```python
h = 30

counts = log_returns[h].notna().sum(axis=1)
results = counts.groupby(minutes % h).sum()

results
```

## Notes

This dataset contains historical returns, not forward targets
or realized volatility. Missing observations are preserved as NaN.

# Intraday Realized Volatility (L2 Norm)

## Data Structure

`l2.parquet` contains historical realized volatility calculated
as the L2 norm of one-minute log returns.

- 17 tickers
- 60,450 timestamps
- 68 columns (4 horizons × 17 tickers)
- Horizons: 1, 5, 15, and 30 minutes
- Regular trading hours (09:30–15:59 ET)
- Same datetime index as `log_returns.parquet`

Columns use a two-level MultiIndex:
- Level 0: horizon (1, 5, 15, 30)
- Level 1: ticker

## Methodology

Realized volatility is calculated as:

$$RV_{t,H} = \sqrt{\sum_{j=0}^{H-1}r_{t-j,1}^{2}}$$

where H is the window length and r is the one-minute
log return calculated using trade opening prices.

For a one-minute horizon:

$$RV_{t,1} = |r_{t,1}|$$

- Volatility is calculated independently within each trading day.
- Windows crossing trading sessions are excluded.
- All H consecutive one-minute returns must be available.
- Missing returns within a window result in NaN.
- No forward filling or imputation is performed.
- Windows are overlapping.
- Volatility is not annualized or log-transformed.

## Loading Data

```python
import pandas as pd
import numpy as np

l2 = pd.read_parquet("l2.parquet")
```

## Accessing Data

### All tickers for a specific horizon

```python
l2[15]
```

### Specific horizon and ticker

```python
l2[30]["TSLA"]
```

### All horizons for a specific ticker

```python
l2.xs("ABR", axis=1, level="ticker")
```

### Specific date range

```python
l2.loc["2021-06-01":"2021-06-30"]
```

### Count valid observations by ticker and horizon

```python
l2.count().unstack(level="horizon")
```

### Non-overlapping volatility windows

```python
h = 30
offset = 0

minutes = (
    l2.index.hour * 60
    + l2.index.minute
    - 570
)

sample = l2[h][minutes % h == offset]
```

## Notes

This dataset contains backward-looking realized volatility
for predictor construction, not forward prediction targets.

Unlike multi-minute log returns, realized volatility requires
all intermediate one-minute returns to exist. Consequently,
assets with sparse trading activity may have substantially
fewer valid observations at longer horizons.


# Intraday High-Low Features

## Data Structure

High-low features are organized into three Parquet files:

- `rolling_range.parquet`
- `distance_from_high.parquet`
- `distance_from_low.parquet`

Each file contains:

- 17 tickers
- 60,450 timestamps
- 68 columns (4 horizons × 17 tickers)
- Horizons: 1, 5, 15, and 30 minutes
- Regular trading hours (09:30–15:59 ET)
- Identical datetime indexes across all files

Columns use a two-level MultiIndex:

- Level 0: horizon (1, 5, 15, 30)
- Level 1: ticker

## Feature Definitions

Let U be the rolling maximum high, L be the rolling
minimum low, and P be the current trade opening price.

| Feature | Calculation |
|---|---|
| rolling_range | (U - L) / P |
| distance_from_high | (U - P) / P |
| distance_from_low | (P - L) / P |

All three features are normalized by the current opening
price to allow comparison across assets.

## Methodology

- High and low prices are obtained from `trade.parquet`.
- Only completed bars preceding the current minute are used.
- Current-minute highs and lows are excluded to prevent look-ahead bias.
- Rolling windows never cross trading sessions.
- Complete rolling windows are required for each extremum.
- Missing observations are preserved as NaN.
- No forward filling or imputation is performed.
- Windows are overlapping.
- Negative distances indicate price breakouts beyond
  historical highs or lows.
- Files use lossless Zstandard compression.

## Loading Data

```python
import pandas as pd
import numpy as np

rolling_range = pd.read_parquet("rolling_range.parquet")
distance_from_high = pd.read_parquet("distance_from_high.parquet")
distance_from_low = pd.read_parquet("distance_from_low.parquet")
```

## Accessing Data

### All tickers for a specific horizon

```python
rolling_range[15]
```

### Specific horizon and ticker

```python
rolling_range[30]["TSLA"]
distance_from_high[15]["ABR"]
distance_from_low[5]["NVDA"]
```

### All horizons for a specific ticker

```python
rolling_range.xs("ABR", axis=1, level="ticker")
```

### Specific date range

```python
rolling_range.loc["2021-06-01":"2021-06-30"]
```

### Count valid observations by ticker and horizon

```python
rolling_range.count().unstack(level="horizon")
```

### Non-overlapping windows

```python
h = 30
offset = 0

minutes = (
    rolling_range.index.hour * 60
    + rolling_range.index.minute
    - 570
)

sample = rolling_range[h][minutes % h == offset]
```

## Interpretation

A rolling range of 0.025 indicates that the difference
between the highest and lowest trade prices over the
preceding window is 2.5% of the current opening price.

A negative distance_from_high indicates that the current
opening price exceeds the recent rolling high.

A negative distance_from_low indicates that the current
opening price falls below the recent rolling low.

## Modeling Notes

These datasets contain backward-looking predictors only.

The following relationship holds when all three features
are available:

rolling_range = distance_from_high + distance_from_low

The three features are therefore perfectly linearly dependent.
Consider excluding one when constructing linear regression models.

The selected horizons and price normalization are
implementation choices made for consistency across assets.


## Volatility Ratio

`volatility_ratio.parquet` contains short-to-long-window
volatility ratios calculated using historical L2 norms.

### Data Structure

- 17 tickers
- 60,450 timestamps
- 102 columns (6 window combinations × 17 tickers)
- Same datetime index as the other Parquet files

Columns use a two-level MultiIndex:

- Level 0: ratio
- Level 1: ticker

### Methodology

The volatility ratio is calculated as:

$$VR_{t,S,L} =
\frac{RV_{t,S}/\sqrt{S}}{RV_{t,L}/\sqrt{L}}$$

where S is the short window and L is the long window.

Realized volatility is divided by the square root of
the window length to make different horizons comparable.

| Ratio | Short Window | Long Window |
|---|---:|---:|
| 1_5 | 1 | 5 |
| 1_15 | 1 | 15 |
| 1_30 | 1 | 30 |
| 5_15 | 5 | 15 |
| 5_30 | 5 | 30 |
| 15_30 | 15 | 30 |

- Calculated using `l2.parquet`.
- Only historical information is used.
- Missing observations are preserved as NaN.
- Zero denominators result in NaN.
- Windows never cross trading sessions.
- No forward filling or imputation is performed.

### Loading Data

```python
volatility_ratio = pd.read_parquet("volatility_ratio.parquet")
```

### Accessing Data

All tickers for a specific ratio:

```python
volatility_ratio["5_30"]
```

Specific ratio and ticker:

```python
volatility_ratio["5_30"]["TSLA"]
```

All ratios for a specific ticker:

```python
volatility_ratio.xs("ABR", axis=1, level="ticker")
```

Count valid observations:

```python
volatility_ratio.count().unstack(level="ratio")
```

### Interpretation

- Ratio > 1: Higher recent volatility per minute.
- Ratio = 1: Equal volatility per minute.
- Ratio < 1: Lower recent volatility per minute.

These features measure changes in volatility intensity
across different historical window lengths.

Window combinations and normalization are implementation
choices made for consistency across assets.